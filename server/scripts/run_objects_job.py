"""Run object recognition (step 1, the v3.1 pipeline) on a trained scene directory.
Usage: python scripts/run_objects_job.py <scene_dir with capture.zip + scene.ply [+ poses_cv.npy]> [--profile server]
Env R3D_SAM3_CKPT overrides the SAM 3 checkpoint path (e.g. when running from a git worktree)."""
import argparse
import dataclasses
import os
import time
from pathlib import Path

from recon3d.config import PROFILES
from recon3d.objects.pipeline import run_objects

ap = argparse.ArgumentParser()
ap.add_argument("scene_dir", type=Path)
ap.add_argument("--profile", default="server", choices=sorted(PROFILES))
a = ap.parse_args()
prof = PROFILES[a.profile]
if os.environ.get("R3D_SAM3_CKPT"):
    prof = dataclasses.replace(prof, objects_sam3_checkpoint=os.environ["R3D_SAM3_CKPT"])
t0 = time.monotonic()
n = run_objects(a.scene_dir, prof, lambda p, m=None: None)
print(f"objects: {n} records in {time.monotonic() - t0:.0f} s")
