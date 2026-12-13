"""Niantic SPZ v2 export (gzip; 24-bit positions, 8-bit alpha / colour / log-scale / rotation, 8-bit SH up to
degree 3), in the .splat's Gaussian subset and order so objects.bin indexes it too. World axes are written as
they are (ARKit / ARCore world: x right, y up, z back = SPZ's RUB). The .splat keeps only the base colour
(3.2 dB lower PSNR on the I0 office scene); SH degree 3 in SPZ is within 0.03 dB of the .ply."""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

from recon3d.recon.export_splat import splat_order

SPZ_MAGIC = 0x5053474E


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def export_spz(splats, out: Path, sh_degree: int = 3, fractional_bits: int = 12) -> int:
    """splats: a recon3d Splats (means, scales, quats, opacities, sh0, shN tensors). Returns the Gaussian count."""
    o = splat_order(splats)
    n = len(o)

    def np_(t):
        return t.detach().cpu().numpy()

    means = np_(splats.means)[o].astype(np.float64)
    scales = np_(splats.scales)[o]
    q = np_(splats.quats)[o].astype(np.float64)
    op = np_(splats.opacities).reshape(-1)[o]
    sh0 = np_(splats.sh0).reshape(-1, 3)[o]
    k = (sh_degree + 1) ** 2 - 1
    shn = np_(splats.shN)[o][:, :k, :]
    if shn.shape[1] < k:
        raise ValueError(f"scene has SH degree < {sh_degree}")

    fixed = np.round(means * (1 << fractional_bits)).astype(np.int64)
    if n and np.abs(fixed).max() >= (1 << 23):
        raise ValueError("positions out of SPZ's 24-bit range")
    fixed &= 0xFFFFFF
    pos = np.stack([fixed & 0xFF, (fixed >> 8) & 0xFF, (fixed >> 16) & 0xFF], -1).astype(np.uint8).reshape(n, 9)
    alpha = _u8(1.0 / (1.0 + np.exp(-op)) * 255.0)
    color = _u8(sh0 * (0.15 * 255.0) + 0.5 * 255.0)
    scale = _u8((scales + 10.0) * 16.0)
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)  # wxyz
    qn[qn[:, 0] < 0] *= -1
    rot = _u8((qn[:, 1:4] + 1.0) * 127.5)
    sh = _u8(shn.reshape(n, -1) * 128.0 + 128.0)
    header = struct.pack("<IIIBBBB", SPZ_MAGIC, 2, n, sh_degree, fractional_bits, 0, 0)
    tmp = Path(out).with_suffix(".spz.part")
    with gzip.open(tmp, "wb", compresslevel=6) as f:
        for part in (header, pos.tobytes(), alpha.tobytes(), color.tobytes(), scale.tobytes(), rot.tobytes(), sh.tobytes()):
            f.write(part)
    tmp.replace(out)
    return n
