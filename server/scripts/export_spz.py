"""Export a trained scene.ply as Niantic SPZ v2 (gzip; 24-bit positions, 8-bit alpha / colour / log-scale /
rotation, 8-bit SH up to degree 3) in the .splat's Gaussian subset and order, so objects.bin still indexes it.
World axes are written as they are (ARKit / ARCore world: x right, y up, z back = SPZ's RUB).
Usage: export_spz.py <scene.ply> <out.spz> [sh_degree=3] [fractional_bits=12]"""
import gzip
import struct
import sys
from pathlib import Path

import numpy as np
import torch

from recon3d.recon.export_splat import load_ply, splat_order

ply, out = Path(sys.argv[1]), Path(sys.argv[2])
deg = int(sys.argv[3]) if len(sys.argv) > 3 else 3
fb = int(sys.argv[4]) if len(sys.argv) > 4 else 12
s = load_ply(ply, "cpu")
o = splat_order(s)
n = len(o)
means = s.means.numpy()[o].astype(np.float64)
scales = s.scales.numpy()[o]
q = s.quats.numpy()[o].astype(np.float64)
op = s.opacities.numpy().reshape(-1)[o]
sh0 = s.sh0.numpy().reshape(-1, 3)[o]
K = (deg + 1) ** 2 - 1
shN = s.shN.numpy()[o][:, :K, :]


def u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


fixed = np.round(means * (1 << fb)).astype(np.int64)
assert np.abs(fixed).max() < (1 << 23), "positions out of 24-bit range"
fixed &= 0xFFFFFF
pos = np.stack([fixed & 0xFF, (fixed >> 8) & 0xFF, (fixed >> 16) & 0xFF], -1).astype(np.uint8).reshape(n, 9)
alpha = u8(1.0 / (1.0 + np.exp(-op)) * 255.0)
color = u8(sh0 * (0.15 * 255.0) + 0.5 * 255.0)
scale = u8((scales + 10.0) * 16.0)
qn = q / np.linalg.norm(q, axis=1, keepdims=True)  # wxyz
qn[qn[:, 0] < 0] *= -1
rot = u8((qn[:, 1:4] + 1.0) * 127.5)
sh = u8(shN.reshape(n, -1) * 128.0 + 128.0)
header = struct.pack("<IIIBBBB", 0x5053474E, 2, n, deg, fb, 0, 0)
body = b"".join([header, pos.tobytes(), alpha.tobytes(), color.tobytes(), scale.tobytes(), rot.tobytes(), sh.tobytes()])
with gzip.open(out, "wb", compresslevel=6) as f:
    f.write(body)
print(f"{n} gaussians, SH degree {deg}, raw {len(body) / 1e6:.1f} MB, gzip {out.stat().st_size / 1e6:.1f} MB")
