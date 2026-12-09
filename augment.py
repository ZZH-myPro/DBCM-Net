from dataclasses import dataclass
from math import cos, floor, isfinite, pi, sin
import torch


@dataclass
class AugmentConfig:
    p_time: float = 0.5
    scale_low: float = 0.8
    scale_high: float = 1.2
    p_rotation: float = 0.5
    p_shift: float = 0.3
    shift_max: float = 0.3
    shift_fraction_low: float = 0.1
    shift_fraction_high: float = 0.3


def time_scale(x, alpha):
    if not isfinite(alpha) or alpha <= 0 or x.ndim != 2 or len(x) < 1:
        raise ValueError("Expected a nonempty (T,C) sequence and alpha > 0")
    if alpha == 1 or len(x) == 1:
        return x.clone()
    length = floor((len(x) - 1) * alpha) + 1 if alpha < 1 else len(x)
    q = torch.arange(length, device=x.device, dtype=x.dtype) / alpha
    lo = q.floor().long()
    hi = (lo + 1).clamp(max=len(x) - 1)
    w = (q - lo).unsqueeze(1)
    return x[lo] * (1 - w) + x[hi] * w


def random_rotation(device=None, dtype=torch.float32):
    yaw = torch.empty(()).uniform_(-pi, pi).item()
    tilt = pi / 18
    pitch, roll = torch.empty(2).uniform_(-tilt, tilt).tolist()
    cz, sz = cos(yaw), sin(yaw)
    cy, sy = cos(pitch), sin(pitch)
    cx, sx = cos(roll), sin(roll)
    return torch.tensor([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ], device=device, dtype=dtype)


def local_shift(loc, start, end, delta):
    if not 0 <= start < end <= len(loc):
        raise ValueError("Invalid local-shift segment")
    out = loc.clone()
    out[start:end] += delta
    return out


class DualBranchAug:
    def __init__(self, config=None):
        self.config = config or AugmentConfig()
        c = self.config
        if not (0 < c.scale_low <= c.scale_high):
            raise ValueError("Invalid time-scaling range")
        if not (0 < c.shift_fraction_low <= c.shift_fraction_high <= 1):
            raise ValueError("Invalid local-shift fractions")
        if any(not 0 <= p <= 1 for p in (c.p_time, c.p_rotation, c.p_shift)):
            raise ValueError("Augmentation probabilities must be in [0,1]")

    def __call__(self, acc, loc):
        acc, loc = acc.clone(), loc.clone()
        c = self.config
        if torch.rand(()).item() < c.p_time:
            alpha = torch.empty(()).uniform_(c.scale_low, c.scale_high).item()
            acc, loc = time_scale(acc, alpha), time_scale(loc, alpha)
        if torch.rand(()).item() < c.p_rotation:
            if acc.shape[1] != 3:
                raise ValueError("The manuscript specifies three-axis acceleration")
            acc = acc @ random_rotation(acc.device, acc.dtype).T
        if torch.rand(()).item() < c.p_shift:
            fraction = torch.empty(()).uniform_(
                c.shift_fraction_low, c.shift_fraction_high).item()
            length = max(1, min(len(loc), round(len(loc) * fraction)))
            start = torch.randint(0, len(loc) - length + 1, ()).item()
            delta = torch.empty(2, device=loc.device, dtype=loc.dtype).uniform_(
                -c.shift_max, c.shift_max)
            scale = loc.std(dim=0, unbiased=False)
            scale = torch.where(scale < 1e-6, 1.0, scale)
            loc = local_shift(loc, start, start + length, delta * scale)
        return acc, loc
