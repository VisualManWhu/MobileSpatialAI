"""Real models on one image (needs a GPU, the local sam3.pt and the Qwen3-VL weights).

Run on the workstation:
  RECON3D_TEST_IMAGE=/path/frame.jpg uv run pytest -q tests/test_models_gpu.py -s
The image should be an indoor photo with at least one door, chair or table.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO = Path(__file__).resolve().parents[3]
CKPT = Path(os.environ.get("RECON3D_SAM3_CKPT", REPO / "checkpoints" / "sam3" / "3c879f3" / "sam3.pt"))
IMAGE = os.environ.get("RECON3D_TEST_IMAGE")
VLM = os.environ.get("RECON3D_TEST_VLM", "Qwen/Qwen3-VL-8B-Instruct")


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.mark.skipif(not _cuda(), reason="needs CUDA")
@pytest.mark.skipif(not CKPT.is_file(), reason=f"no SAM 3 checkpoint at {CKPT}")
@pytest.mark.skipif(not IMAGE, reason="set RECON3D_TEST_IMAGE to an indoor photo")
def test_sidecar_end_to_end_on_one_image(tmp_path):
    """Drives the real sidecar through its stdio protocol, as the server will."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "recon3d_vision"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
    )

    def call(req: dict) -> dict:
        t0 = time.monotonic()
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        resp = json.loads(line)
        print(f"\n{req['op']}: {time.monotonic() - t0:.1f}s -> {json.dumps(resp, ensure_ascii=False)[:300]}")
        return resp

    try:
        r = call({"op": "load", "sam3_checkpoint": str(CKPT), "vlm": VLM, "vlm_4bit": False})
        assert r["ok"], r
        out = tmp_path / "m.npz"
        r = call({"op": "masks", "image": IMAGE, "concepts": ["door", "chair", "table", "window", "potted plant"], "threshold": 0.5, "out": str(out)})
        assert r["ok"], r
        assert len(r["masks"]) >= 1
        with np.load(out) as z:
            labels, (h, w) = z["labels"], z["size"]
        assert labels.shape == (h // 4, w // 4)
        for m in r["masks"]:
            x0, y0, x1, y1 = m["box"]
            assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
            assert (labels == m["id"]).any()
        r2 = call({"op": "masks", "image": IMAGE, "concepts": ["door", "chair", "table", "window", "potted plant"], "threshold": 0.5, "out": str(out)})
        assert r2["ok"]  # second call on a warm model: timing printed above is the steady-state cost
        r = call({"op": "ask", "images": [IMAGE], "prompt": "这张室内照片里最显眼的物体是下列哪一个：门、椅子、桌子？只回答其中一个名称；都不是或看不清就回答「不确定」。"})
        assert r["ok"], r
        assert r["answer"] in {"门", "椅子", "桌子", "不确定"}, r["answer"]
        assert call({"op": "quit"})["ok"]
    finally:
        proc.stdin.close()
        assert proc.wait(timeout=60) == 0
