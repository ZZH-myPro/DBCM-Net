from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    num_classes: int = 2
    acc_seq_len: int = 1800
    loc_seq_len: int = 260
    modality: str = "both"
    ensemble: str = "combined"
    cross_dim: int = 128
    cross_heads: int = 4
    cross_ff: int = 256
    encoder_dim: int = 64
    acc_layers: int = 3
    loc_layers: int = 2
    acc_heads: int = 4
    loc_heads: int = 2
    acc_ff: int = 256
    loc_ff: int = 126
    dropout: float = 0.2
    fusion_dim: int = 230
    head_feature_dim: int = 6


class PredictionHead(nn.Module):
    def __init__(self, in_features, cfg):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(in_features, cfg.head_feature_dim), nn.ELU())
        self.classifier = nn.Linear(cfg.head_feature_dim, cfg.num_classes)

    def forward(self, x):
        features = self.features(x)
        return self.classifier(features), features


class DepthwiseSeparableConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size,
                      padding=kernel_size // 2, groups=in_channels, bias=False),
            nn.Conv1d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels), nn.ELU())

    def forward(self, x):
        return self.net(x)


class ECA1D(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size,
                              padding=kernel_size // 2, bias=False)

    def forward(self, x):
        weights = self.conv(x.mean(-1).unsqueeze(1)).sigmoid()
        return x * weights.transpose(1, 2)


class FeatureFusion1D(nn.Module):
    def __init__(self, channels, out_channels=96):
        super().__init__()
        self.branch_gate = nn.Conv1d(1, 1, 3, padding=1, bias=False)
        self.reduce = nn.Sequential(nn.Conv1d(3 * channels, out_channels, 1, bias=False),
                                    nn.BatchNorm1d(out_channels), nn.ReLU())
        self.eca = ECA1D()
        self.sepconv = DepthwiseSeparableConv1D(out_channels, out_channels, 5)

    def forward(self, branches):
        g = torch.stack([b.mean(-1) for b in branches], dim=-1)
        batch, channels, _ = g.shape
        w = self.branch_gate(g.reshape(batch * channels, 1, 3))
        w = w.sigmoid().reshape(batch, channels, 3)
        branches = [b * (1 + w[:, :, i:i + 1]) for i, b in enumerate(branches)]
        return self.sepconv(self.eca(self.reduce(torch.cat(branches, dim=1))))


def masked_mean(tokens, valid):
    w = valid.to(tokens.dtype).unsqueeze(-1)
    return (tokens * w).sum(1) / w.sum(1).clamp_min(1)


class ModalityEncoder(nn.Module):
    def __init__(self, kind, cfg):
        super().__init__()
        acc = kind == "acc"
        in_channels = 3 if acc else 2
        first_kernels = (15, 13, 11) if acc else (7, 5, 3)
        self.first = nn.ModuleList([
            DepthwiseSeparableConv1D(in_channels, 32, k) for k in first_kernels])
        self.second = nn.ModuleList([
            DepthwiseSeparableConv1D(32, 48, k) for k in (9, 7, 5)]) if acc else None
        self.fusion = FeatureFusion1D(48 if acc else 32)
        self.residual = nn.Sequential(nn.Conv1d(in_channels, 96, 1, bias=False),
                                      nn.BatchNorm1d(96), nn.ELU(),
                                      nn.Conv1d(96, 96, 3, padding=1, bias=False),
                                      nn.BatchNorm1d(96))
        self.down = nn.Sequential(nn.Conv1d(96, cfg.encoder_dim, 5 if acc else 3,
                                            stride=2, padding=2 if acc else 1, bias=False),
                                  nn.BatchNorm1d(cfg.encoder_dim), nn.ReLU())
        seq_len = cfg.acc_seq_len if acc else cfg.loc_seq_len
        self.position = nn.Parameter(torch.empty(1, (seq_len + 1) // 2, cfg.encoder_dim))
        nn.init.normal_(self.position, std=0.02)
        encoder = nn.TransformerEncoderLayer(
            d_model=cfg.encoder_dim, nhead=cfg.acc_heads if acc else cfg.loc_heads,
            dim_feedforward=cfg.acc_ff if acc else cfg.loc_ff,
            dropout=cfg.dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(
            encoder, cfg.acc_layers if acc else cfg.loc_layers,
            enable_nested_tensor=False)
        self.feature_dim = 256 if acc else 128
        self.head = nn.Sequential(nn.Conv1d(cfg.encoder_dim, self.feature_dim, 3,
                                           padding=1, bias=False),
                                  nn.BatchNorm1d(self.feature_dim), nn.ELU(), nn.Dropout(cfg.dropout))
        self.classifier = PredictionHead(self.feature_dim, cfg)

    def forward(self, x, valid):
        branches = [conv(x) for conv in self.first]
        if self.second is not None:
            branches = [conv(b) for conv, b in zip(self.second, branches)]
        x = self.fusion(branches) + self.residual(x)
        x = x.masked_fill(~valid.unsqueeze(1), 0)
        tokens = self.down(x).transpose(1, 2)
        token_valid = F.interpolate(valid.float().unsqueeze(1), size=tokens.size(1),
                                    mode="nearest").squeeze(1).bool()
        if tokens.size(1) > self.position.size(1):
            raise ValueError("Input exceeds the configured positional-encoding length")
        tokens = tokens + self.position[:, :tokens.size(1)]
        tokens = self.encoder(tokens, src_key_padding_mask=~token_valid)
        tokens = self.head(tokens.transpose(1, 2)).transpose(1, 2)
        tokens = tokens.masked_fill(~token_valid.unsqueeze(-1), 0)
        feature = masked_mean(tokens, token_valid)
        logits, head_features = self.classifier(feature)
        return logits, feature, tokens, token_valid, head_features


class CrossAttentionBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm_q = nn.LayerNorm(cfg.cross_dim)
        self.norm_kv = nn.LayerNorm(cfg.cross_dim)
        self.attn = nn.MultiheadAttention(cfg.cross_dim, cfg.cross_heads,
                                         dropout=cfg.dropout, batch_first=True)
        self.norm_out = nn.LayerNorm(cfg.cross_dim)
        self.ff = nn.Sequential(nn.Linear(cfg.cross_dim, cfg.cross_ff), nn.GELU(),
                                nn.Dropout(cfg.dropout), nn.Linear(cfg.cross_ff, cfg.cross_dim))
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, query, key_value, key_valid):
        q = self.norm_q(query)
        kv = self.norm_kv(key_value)
        attended, _ = self.attn(q, kv, kv, key_padding_mask=~key_valid,
                                need_weights=False)
        out = query + self.dropout(attended)
        return out + self.dropout(self.ff(self.norm_out(out)))


class DualBranchEnsembleNet(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = cfg = config or ModelConfig()
        if cfg.num_classes != 2 or min(cfg.acc_seq_len, cfg.loc_seq_len) < 1:
            raise ValueError("This implementation requires two classes and positive sequence lengths")
        if cfg.head_feature_dim != 6:
            raise ValueError("The confirmed staged design uses six latent features per head")
        if cfg.modality not in ("both", "acc", "loc"):
            raise ValueError("modality must be both, acc or loc")
        if cfg.ensemble not in ("mean", "meta", "combined"):
            raise ValueError("ensemble must be mean, meta or combined")
        self.acc_branch = ModalityEncoder("acc", cfg) if cfg.modality != "loc" else None
        self.loc_branch = ModalityEncoder("loc", cfg) if cfg.modality != "acc" else None
        if cfg.modality == "both":
            self.acc_proj = nn.Linear(256, cfg.cross_dim)
            self.loc_proj = nn.Linear(128, cfg.cross_dim)
            self.acc_from_loc = CrossAttentionBlock(cfg)
            self.loc_from_acc = CrossAttentionBlock(cfg)
            self.joint_map = nn.Sequential(nn.Linear(2 * cfg.cross_dim, cfg.fusion_dim), nn.ELU())
            self.fuse_proj = nn.Sequential(
                nn.Linear(256 + 128 + cfg.fusion_dim, cfg.fusion_dim),
                nn.ELU(), nn.Dropout(cfg.dropout))
            self.fused_classifier = PredictionHead(cfg.fusion_dim, cfg)
        self.num_prediction_heads = 3 if cfg.modality == "both" else 1
        self.meta_input_dim = self.num_prediction_heads * cfg.head_feature_dim
        self.head_names = ["ACC3D", "Fused", "COO2D"] if cfg.modality == "both" else [cfg.modality]

    def forward(self, acc, loc, acc_valid=None, loc_valid=None):
        if acc_valid is None:
            acc_valid = torch.ones(acc.shape[0], acc.shape[-1], dtype=torch.bool, device=acc.device)
        if loc_valid is None:
            loc_valid = torch.ones(loc.shape[0], loc.shape[-1], dtype=torch.bool, device=loc.device)
        heads, features = [], []
        a = self.acc_branch(acc, acc_valid) if self.acc_branch is not None else None
        b = self.loc_branch(loc, loc_valid) if self.loc_branch is not None else None
        if a is not None:
            heads.append(a[0])
            features.append(a[4])
        if b is not None:
            heads.append(b[0])
            features.append(b[4])
        if a is not None and b is not None:
            at, bt = self.acc_proj(a[2]), self.loc_proj(b[2])
            ax = self.acc_from_loc(at, bt, b[3])
            bx = self.loc_from_acc(bt, at, a[3])
            joint = self.joint_map(torch.cat([masked_mean(ax, a[3]), masked_mean(bx, b[3])], dim=1))
            fused_feature = self.fuse_proj(torch.cat([a[1], b[1], joint], dim=1))
            joint_logits, joint_features = self.fused_classifier(fused_feature)
            heads.insert(1, joint_logits)
            features.insert(1, joint_features)
        head_probabilities = torch.stack(heads, dim=1).softmax(dim=-1)
        return {"head_logits": heads, "head_features": torch.stack(features, dim=1),
                "meta_features": torch.cat(features, dim=1),
                "head_probabilities": head_probabilities,
                "mean_probabilities": head_probabilities.mean(dim=1)}


def head_classification_loss(output, labels, label_smoothing=0.0):
    return torch.stack([F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
                        for logits in output["head_logits"]]).mean()


DBCMNet = DualBranchEnsembleNet
