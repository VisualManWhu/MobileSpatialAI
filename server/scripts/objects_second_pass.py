"""CLI for two-step object recognition, step 2 (recon3d/objects/second_pass.py) (spec: I0 two-step segmentation, 2026-12-12).

Step 1 (the v3.1 pipeline's objects/) is locked. Its Gaussians are turned into a 2 cm voxel occupancy
(voxel -> object / structure id). Step 2 trains nothing: on `--frames` evenly spaced frames SAM 3 is run
with the vocabulary concepts and with class-agnostic prompts ("small object", ...). Every mask is shrunk
by one label cell, pixels at depth jumps of the rendered depth and pixels whose rendered depth disagrees
with the LiDAR depth by more than 5 cm are dropped, and the rest is back-projected with the scene's
rendered expected depth into voxels:
  * mostly on one step-1 object -> an extra view / concept vote for it (a vote for another class is a
    *conflict*, recorded, the label is not changed);
  * mostly on step-1 structure or occupied -> ignored;
  * mostly on free voxels -> an observation of a new candidate.
Observations are merged across frames by voxel overlap. A candidate is accepted when it was seen in at
least 3 frames, its size is plausible, and the VLM confirms it: one of its voted vocabulary classes, or,
with no concept votes, an open-vocabulary name. Each candidate also counts the frames where it was in
view, unoccluded, and not segmented (negative evidence). New objects take the still unassigned Gaussians
within 3 cm of their voxels.

Rule sets (`--rules`), each found on user-reviewed scenes:
  v4   none of the rules below (the plain method);
  v43  step-1 screen rules R1 / R2, lamp height, same-label duplicates, structure claiming, then robust boxes
       and same-object merging (12-05 office: 82.2% of 107 objects right);
  v44  (default) v43 plus the composite fixes: flat plants removed, plant pieces merged, sofa-group VLM check
       (1811 scene: 84.9% of 73; b95 scene: 96.1% of 76).
Tried and dropped (kept in git history): a confusable-label VLM re-check (v41), dropping new objects without
Gaussians of their own, and splitting over-sized candidates per concept for an L-shaped sofa.

Usage (Recon3D venv; the job dir holds capture.zip, scene.ply, scene.splat, objects/ and, for precise
scenes, poses_cv.npy):
  python scripts/objects_second_pass.py <job_dir> <out_dir> [--frames 600] [--rules v44] [--cache obs.pkl]
  python scripts/objects_second_pass.py <job_dir> <out_dir> --post-only     # composite fixes on job_dir/objects
"""
from __future__ import annotations

import argparse
from pathlib import Path

from recon3d.config import PROFILES
from recon3d.objects.second_pass import RULES, run_second_pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--agnostic", nargs="*", default=["small object"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--rules", choices=RULES, default="v44", help="rule set, see above")
    ap.add_argument("--profile", default="server", choices=sorted(PROFILES))
    ap.add_argument("--cache", type=Path, help="pickle of the masks / observations stage: written after a full run, read "
                                               "instead of running SAM 3 again when it exists (for tuning the later stages)")
    ap.add_argument("--post-only", action="store_true",
                    help="skip SAM 3 / candidates: copy job_dir/objects to out_dir/objects and run only the v44 "
                         "composite fixes (plants, sofa groups) on it")
    a = ap.parse_args()
    prof = PROFILES[a.profile]
    # A git worktree of the repo has no checkpoints/: use the main checkout's (RECON3D_SAM3_CKPT overrides).
    ck = str(prof.objects_sam3_checkpoint).replace("/Recon3D-iphone-lidar/", "/Recon3D/")
    run_second_pass(a.job_dir, a.out_dir, prof, rules=a.rules, n_frames=a.frames, agnostic=tuple(a.agnostic),
                    threshold=a.threshold, cache=a.cache, post_only=a.post_only, sam3_checkpoint=ck,
                    say=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
