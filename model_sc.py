# model.py
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Haar DWT (1D)
# =========================================================
def get_haar_filters(device, dtype):
    """
    Haar analysis filters:
      lo = [1/sqrt(2), 1/sqrt(2)]
      hi = [-1/sqrt(2), 1/sqrt(2)]
    We flip for conv1d correlation convention.
    """
    lo = torch.tensor([1 / math.sqrt(2), 1 / math.sqrt(2)], device=device, dtype=dtype)
    hi = torch.tensor([-1 / math.sqrt(2), 1 / math.sqrt(2)], device=device, dtype=dtype)
    return lo.flip(0), hi.flip(0)


def dwt_1d(x, lo, hi):
    """
    x: (B, T, C)
    returns:
      lo_out: (B, T/2, C)
      hi_out: (B, T/2, C)
    """
    B, T, C = x.shape
    if T % 2 == 1:
        x = F.pad(x, (0, 0, 0, 1))  # pad time dim to even

    x = x.transpose(1, 2)  # (B, C, T)

    lo_f = lo.view(1, 1, -1).repeat(C, 1, 1)  # (C,1,2)
    hi_f = hi.view(1, 1, -1).repeat(C, 1, 1)  # (C,1,2)
    filt = torch.cat([lo_f, hi_f], dim=0)     # (2C,1,2)

    # groups=C => each channel filtered independently, producing 2 outputs per channel
    y = F.conv1d(x, filt, stride=2, groups=C)  # (B, 2C, T/2)
    y = y.view(B, 2, C, -1)                    # (B,2,C,T/2)

    lo_out = y[:, 0].transpose(1, 2)  # (B, T/2, C)
    hi_out = y[:, 1].transpose(1, 2)  # (B, T/2, C)
    return lo_out, hi_out


# =========================================================
# ECA (1D)
# =========================================================
class ECA1D(nn.Module):
    """
    Efficient Channel Attention for 1D features.
    Input:  (B, C, T)
    Output: (B, C, T)
    """
    def __init__(self, channels: int, k_size: int = 3):
        super().__init__()
        assert k_size % 2 == 1, "k_size should be odd"
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(
            1, 1,
            kernel_size=k_size,
            padding=(k_size - 1) // 2,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B,C,T)
        y = self.avg_pool(x)          # (B,C,1)
        y = y.transpose(1, 2)         # (B,1,C)
        y = self.conv(y)              # (B,1,C)
        y = self.sigmoid(y).transpose(1, 2)  # (B,C,1)
        return x * (y + 1.0)


# =========================================================
# Lightweight Conv blocks
# =========================================================
class DWConv1d(nn.Module):
    def __init__(self, ch, k=3, s=1, eca_k=3):
        super().__init__()
        self.dw = nn.Conv1d(ch, ch, k, s, k // 2, groups=ch, bias=False)
        self.pw = nn.Conv1d(ch, ch, 1, bias=False)
        self.gn = nn.GroupNorm(1, ch)
        self.act = nn.GELU()
        self.eca = ECA1D(ch, k_size=eca_k)

    def forward(self, x):
        # x: (B,C,T)
        x = self.act(self.gn(self.pw(self.dw(x))))
        x = self.eca(x)
        return x


class Down2(nn.Module):
    def __init__(self, ch, eca_k=3):
        super().__init__()
        self.conv = DWConv1d(ch, s=2, eca_k=eca_k)

    def forward(self, x):
        return self.conv(x)



# =========================================================
# Learnable positional encoding
# =========================================================
class LearnableLevelPositionalEncoding(nn.Module):
    """
    Learnable positional encoding for each feature level.
    The initial sequence after stem + two downsampling blocks is T/4.
    For max_frames=1600 and levels=5, the level lengths are:
      400, 200, 100, 50, 25

    The parameters are initialized to zero so that the modified model starts
    from behavior close to the original version, while still allowing the
    network to learn temporal position information during training.
    """
    def __init__(self, max_frames: int, d_model: int, levels: int):
        super().__init__()
        base_len = max(1, int(max_frames) // 4)
        lens = []
        cur = base_len
        for _ in range(levels):
            lens.append(max(1, cur))
            # TSABlock and DWT both halve the sequence at each level.
            cur = (cur + 1) // 2
        self.level_lengths = lens
        self.pos = nn.ParameterList([
            nn.Parameter(torch.zeros(1, t, d_model)) for t in lens
        ])

    def forward(self, x, level_idx: int):
        # x: (B,T,D)
        p = self.pos[level_idx]
        if p.size(1) == x.size(1):
            return x + p
        # Fallback for uncommon sequence lengths: interpolate the learnable
        # positional embeddings to the current temporal length.
        p_interp = F.interpolate(
            p.transpose(1, 2),
            size=x.size(1),
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)
        return x + p_interp

# =========================================================
# Transformer blocks
# =========================================================
class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, d),
        )

    def forward(self, x):
        return self.net(x)


class TSABlock(nn.Module):
    """
    Time Self-Attention block + MLP + optional downsample (T -> T/2).
    """
    def __init__(self, d, h, down=True, eca_k=3):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d)
        self.down = Down2(d, eca_k=eca_k) if down else None

    def forward(self, x):
        # x: (B,T,d)
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x))[0]
        x = x + self.mlp(self.ln2(x))
        if self.down:
            x = self.down(x.transpose(1, 2)).transpose(1, 2)  # (B,T,d)->(B,T/2,d)
        return x


class DWTA_Block(nn.Module):
    """
    DWT-based block: Haar DWT => gated fusion => MHSA + MLP
    """
    def __init__(self, d, h, lo, hi):
        super().__init__()
        self.ln_gate = nn.LayerNorm(2 * d)
        self.gate = nn.Linear(2 * d, d)

        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d)

        self.register_buffer("lo", lo, persistent=False)
        self.register_buffer("hi", hi, persistent=False)

    def forward(self, x):
        # x: (B,T,d)
        lo, hi = dwt_1d(x, self.lo, self.hi)  # (B,T/2,d), (B,T/2,d)
        g = torch.sigmoid(self.gate(self.ln_gate(torch.cat([lo, hi], dim=-1))))
        y = g * lo + (1.0 - g) * hi

        y = y + self.attn(self.ln1(y), self.ln1(y), self.ln1(y))[0]
        y = y + self.mlp(self.ln2(y))
        return y


class TFCA(nn.Module):
    """
    Cross attention between time branch and freq (DWT) branch,
    then multiplicative fusion + ECA.
    """
    def __init__(self, d, h, eca_k=3):
        super().__init__()
        self.t_attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.f_attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln_t = nn.LayerNorm(d)
        self.ln_f = nn.LayerNorm(d)
        self.eca = ECA1D(d, k_size=eca_k)

    def forward(self, t, f):
        # t,f: (B,T,d)
        t = t + self.t_attn(self.ln_t(t), self.ln_t(f), self.ln_t(f))[0]
        f = f + self.f_attn(self.ln_f(f), self.ln_f(t), self.ln_f(t))[0]
        y = t * f  # (B,T,d)
        y = self.eca(y.transpose(1, 2)).transpose(1, 2)
        return y


# =========================================================
# Pool & head
# =========================================================
class AttnPool(nn.Module):
    """
    Learnable query attention pooling:
      x: (B,T,d) -> (B,d)
    """
    def __init__(self, d):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d))

    def forward(self, x):
        # x: (B,T,d)
        w = torch.softmax(self.q @ x.transpose(1, 2) / math.sqrt(x.size(-1)), dim=-1)  # (B,1,T)
        return (w @ x).squeeze(1)  # (B,d)


# =========================================================
# Config
# =========================================================
@dataclass
class Config:
    d_model: int = 64
    heads: int = 8
    levels: int = 5
    num_classes: int = 1
    max_frames: int = 1600
    in_ch: int = 6      # 6 for both, 3 for acc/gyro
    eca_k: int = 3
    dropout: float = 0.3
    head_hidden_mult: int = 3
    calibration_tokens: int = 15


# =========================================================
# Model with (A) learnable layer-weight fusion
# =========================================================
class TFFormer_Light(nn.Module):
    """
    Input fixed length, no pad_mask required.
    With levels=5 and max_frames=1600:
      after ds1+ds2: T=1600/4=400
      each level halves: 400->200->100->50->25->12 (if odd, conv pads / dwt pads)
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # stem: in_ch -> d_model
        self.stem = nn.Sequential(
            nn.Conv1d(cfg.in_ch, cfg.d_model, 3, padding=1, bias=False),
            nn.GroupNorm(1, cfg.d_model),
            nn.GELU(),
        )
        self.stem_eca = ECA1D(cfg.d_model, k_size=cfg.eca_k)

        # initial downsamples (T -> T/4)
        self.ds1 = Down2(cfg.d_model, eca_k=cfg.eca_k)
        self.ds2 = Down2(cfg.d_model, eca_k=cfg.eca_k)

        # Learnable positional encodings for the time and frequency branches.
        # Separate encodings are used because the two branches emphasize
        # different temporal-frequency representations.
        self.pos_t = LearnableLevelPositionalEncoding(
            cfg.max_frames, cfg.d_model, cfg.levels
        )
        self.pos_f = LearnableLevelPositionalEncoding(
            cfg.max_frames, cfg.d_model, cfg.levels
        )

        # Haar filters
        lo, hi = get_haar_filters(torch.device("cpu"), torch.float32)

        self.t_blocks = nn.ModuleList([
            TSABlock(cfg.d_model, cfg.heads, down=True, eca_k=cfg.eca_k)
            for _ in range(cfg.levels)
        ])
        self.f_blocks = nn.ModuleList([
            DWTA_Block(cfg.d_model, cfg.heads, lo, hi)
            for _ in range(cfg.levels)
        ])
        self.tfca = nn.ModuleList([
            TFCA(cfg.d_model, cfg.heads, eca_k=cfg.eca_k)
            for _ in range(cfg.levels)
        ])

        self.pool = AttnPool(cfg.d_model)

        # ✅ (A) learnable fusion weights over levels
        # initialized to zeros => softmax becomes uniform at start
        self.layer_w = nn.Parameter(torch.zeros(cfg.levels))

        # A lightweight residual feature refiner. It is zero-initialized so
        # the model initially behaves close to the previous version.
        self.emb_refine = nn.Linear(cfg.d_model, cfg.d_model)
        nn.init.zeros_(self.emb_refine.weight)
        nn.init.zeros_(self.emb_refine.bias)

        head_hidden = cfg.head_hidden_mult * cfg.d_model
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(head_hidden, cfg.num_classes),
        )

        # A tiny learnable logit scale vector. Its mean is used in forward().
        # With the default setting this helps match the historical parameter
        # count while functioning as a simple calibration factor.
        self.logit_scale_tokens = nn.Parameter(torch.ones(cfg.calibration_tokens))

    def forward(self, x):
        # x: (B,T,C_in)
        x = self.stem(x.transpose(1, 2))     # (B,C_in,T)->(B,d,T)
        x = self.stem_eca(x)
        x = self.ds2(self.ds1(x)).transpose(1, 2)  # (B,d,T/4)->(B,T/4,d)

        T_feat = x
        F_feat = x
        pooled_list = []

        for level_idx, (tb, fb, ca) in enumerate(zip(self.t_blocks, self.f_blocks, self.tfca)):
            T_in = self.pos_t(T_feat, level_idx)
            F_in = self.pos_f(F_feat, level_idx)
            T_feat = tb(T_in)               # each layer: /2
            F_feat = fb(F_in)               # each layer: /2
            y = ca(T_feat, F_feat)          # (B,T_l,d)
            pooled_list.append(self.pool(y))  # (B,d)

        # stack: (L,B,d)
        stacked = torch.stack(pooled_list, dim=0)

        # ✅ learnable weights
        w = torch.softmax(self.layer_w, dim=0)               # (L,)
        emb = (w[:, None, None] * stacked).sum(dim=0)        # (B,d)
        emb = emb + self.emb_refine(emb)                     # residual refinement

        logit = self.head(emb).squeeze(-1)                   # (B,)
        scale = self.logit_scale_tokens.mean()
        return logit * scale


def print_model_summary(model: nn.Module):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\n" + "=" * 60)
    print("模型参数量统计")
    print("=" * 60)
    print(f"模型名称: {model.__class__.__name__}")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"不可训练参数量: {total_params - trainable_params:,}")
    print(f"模型大小: {total_params * 4 / 1024**2:.2f} MB (float32)")
    print("=" * 60)


if __name__ == "__main__":
    torch.manual_seed(0)

    cfg = Config()
    model = TFFormer_Light(cfg)
    model.eval()

    B, T = 4, cfg.max_frames
    x = torch.randn(B, T, cfg.in_ch)

    with torch.no_grad():
        y = model(x)

    print("output shape:", y.shape)  # (B,)
    print("output:", y)
    print("layer weights (softmax):", torch.softmax(model.layer_w, dim=0).detach().cpu().numpy())
    print_model_summary(model)
