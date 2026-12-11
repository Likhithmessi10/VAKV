"""Group-wise asymmetric INT4 quantization used by the VAKV cold tier.

Each tensor is split into groups of ``group_size`` consecutive values along the
last dimension. Every group stores an fp16 scale and an fp16 minimum, and the
4-bit codes of two values are packed into one uint8.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Int4Tensor:
    packed: torch.Tensor  # uint8, [..., D // 2]
    scale: torch.Tensor   # fp16,  [..., D // group_size]
    minv: torch.Tensor    # fp16,  [..., D // group_size]
    shape: tuple
    dtype: torch.dtype
    group_size: int

    def nbytes(self) -> int:
        return (
            self.packed.numel() * self.packed.element_size()
            + self.scale.numel() * self.scale.element_size()
            + self.minv.numel() * self.minv.element_size()
        )


def quantize_int4(x: torch.Tensor, group_size: int = 32) -> Int4Tensor:
    shape, dtype = tuple(x.shape), x.dtype
    d = shape[-1]
    if d % group_size != 0 or group_size % 2 != 0:
        raise ValueError(f"last dim {d} must be divisible by group_size {group_size}")
    g = x.float().reshape(*shape[:-1], d // group_size, group_size)
    minv = g.amin(dim=-1, keepdim=True)
    maxv = g.amax(dim=-1, keepdim=True)
    scale = ((maxv - minv) / 15.0).clamp_min(1e-8)
    q = torch.round((g - minv) / scale).clamp_(0, 15).to(torch.uint8)
    q = q.reshape(*shape[:-1], d)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()
    return Int4Tensor(
        packed=packed,
        scale=scale.squeeze(-1).to(torch.float16).contiguous(),
        minv=minv.squeeze(-1).to(torch.float16).contiguous(),
        shape=shape,
        dtype=dtype,
        group_size=group_size,
    )


def dequantize_int4(t: Int4Tensor, device: torch.device | str | None = None) -> torch.Tensor:
    packed = t.packed if device is None else t.packed.to(device, non_blocking=True)
    scale = t.scale if device is None else t.scale.to(device, non_blocking=True)
    minv = t.minv if device is None else t.minv.to(device, non_blocking=True)
    lo = packed & 0x0F
    hi = packed >> 4
    q = torch.stack((lo, hi), dim=-1).reshape(*t.shape)
    d = t.shape[-1]
    g = q.reshape(*t.shape[:-1], d // t.group_size, t.group_size).float()
    x = g * scale.float().unsqueeze(-1) + minv.float().unsqueeze(-1)
    return x.reshape(t.shape).to(t.dtype)
