"""Export a trained scene.ply as SPZ v2 (recon3d/recon/export_spz.py), in the .splat's Gaussian order.
Usage: export_spz.py <scene.ply> <out.spz> [sh_degree=3] [fractional_bits=12]"""
import sys
from pathlib import Path

from recon3d.recon.export_spz import export_spz
from recon3d.recon.export_splat import load_ply

ply, out = Path(sys.argv[1]), Path(sys.argv[2])
deg = int(sys.argv[3]) if len(sys.argv) > 3 else 3
fb = int(sys.argv[4]) if len(sys.argv) > 4 else 12
n = export_spz(load_ply(ply, "cpu"), out, deg, fb)
print(f"{n} gaussians, SH degree {deg}, gzip {out.stat().st_size / 1e6:.1f} MB")
