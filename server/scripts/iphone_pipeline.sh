#!/usr/bin/env bash
# iPhone LiDAR (Stray Scanner) capture -> reconstruction -> objects, the I0 final configuration.
# Usage: bash server/scripts/iphone_pipeline.sh <stray recording folder or .zip> <work dir> [room id]
#   1. convert to a capture package (depth_kind lidar, 1536x1152, median intrinsics, video offset auto)
#   2. train, precise mode, server profile; LiDAR captures get config.LIDAR_OVERRIDES automatically
#   3. object recognition step 1 (v3.1)
#   4. step 2: 600 frames, concepts + "small object", rules v44 (observation cache kept for --cache reruns)
#   5. SPZ export with SH degree 3 (for the web viewer's ?sh=)
# Needs ffmpeg on PATH (or a stand-in), the server venv, and the vision sidecar environment. From a git worktree
# set RECON3D_SAM3_CKPT to the main checkout's SAM 3 checkpoint. See docs/iphone-lidar.md.
set -euo pipefail
SRC=$1; WORK=$2; ROOM=${3:-iphone}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-$HOME/.venvs/recon3d/bin/python}
export PYTHONPATH="$HERE"
mkdir -p "$WORK"
log() { echo "[$(date +%H:%M:%S)] $*"; }
t0=$(date +%s)
log "1/5 convert"
"$PY" "$HERE/scripts/stray_to_capture.py" "$SRC" "$WORK/capture.zip" --room-id "$ROOM" | tee "$WORK/convert.json"
log "2/5 train (precise, server)"
"$PY" "$HERE/scripts/eval_scene.py" "$WORK" --profile server --mode precise --train --tag final > "$WORK/train.log" 2>&1
S="$WORK/retrain-final"
grep -E "PSNR|floater|训练用时" "$WORK/train.log" || true
log "3/5 objects step 1"
"$PY" "$HERE/scripts/run_objects_job.py" "$S" > "$WORK/objects1.log" 2>&1
tail -n 1 "$WORK/objects1.log"
log "4/5 objects step 2 (v44)"
"$PY" "$HERE/scripts/objects_second_pass.py" "$S" "$WORK/objects_v44" --frames 600 --rules v44 --cache "$WORK/pass2_cache.pkl" > "$WORK/objects2.log" 2>&1
grep -E "accepted|wrote|box fixes" "$WORK/objects2.log" || true
log "5/5 SPZ export"
"$PY" "$HERE/scripts/export_spz.py" "$S/scene.ply" "$S/scene_sh3.spz" 3
log "done in $(( ($(date +%s) - t0) / 60 )) min: scene $S, objects $WORK/objects_v44/objects"
