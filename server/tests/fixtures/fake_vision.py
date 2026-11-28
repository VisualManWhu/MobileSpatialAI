"""A stand-in for the recon3d-vision sidecar: speaks the JSON-lines protocol with synthetic results.

Used by the objects tests so no model (and no second Python environment) is needed. Options:
  --die-after N     exit(1) after answering N requests, printing a traceback-like line to stderr
  --missing-ckpt    `load` fails with kind "checkpoint"
  --hang            read requests but never answer them
  --answer TEXT     what `ask` returns (default 椅子)
  --masks-per-image N   number of rectangular masks per image (default 2; ids 1..N)
`masks` writes <out>.npz with "labels" uint8 [h/4, w/4] and "size" [h, w]; mask 1 is the concept
listed first with score 0.9, mask 2 the second concept with 0.8 (plus 0.6 for a third concept when given).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--die-after", type=int, default=0)
    ap.add_argument("--missing-ckpt", action="store_true")
    ap.add_argument("--hang", action="store_true")
    ap.add_argument("--answer", default="椅子")
    ap.add_argument("--masks-per-image", type=int, default=2)
    a = ap.parse_args()
    answered = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if a.hang:
            time.sleep(3600)
        req = json.loads(line)
        op = req.get("op")
        if a.die_after and answered >= a.die_after:
            print("Traceback (most recent call last):\n  boom: fake sidecar died", file=sys.stderr, flush=True)
            return 1
        if op == "load":
            if a.missing_ckpt:
                resp = {"ok": False, "kind": "checkpoint", "error": f"CheckpointMissing: {req.get('sam3_checkpoint')}"}
            else:
                resp = {"ok": True, "free_gb": 40.0}
        elif op == "masks":
            from PIL import Image

            w, h = Image.open(req["image"]).size
            lh, lw = h // 4, w // 4
            labels = np.zeros((lh, lw), np.uint8)
            infos = []
            concepts = list(req["concepts"])
            for i in range(a.masks_per_image):
                mid = i + 1
                x0, y0 = int(lw * (0.1 + 0.4 * i)), int(lh * 0.2)
                x1, y1 = x0 + lw // 4, y0 + lh // 2
                labels[y0:y1, x0:x1] = mid
                if i == 0:
                    scores = {concepts[0]: 0.9}
                else:
                    scores = {concepts[min(1, len(concepts) - 1)]: 0.8}
                    if len(concepts) > 2:
                        scores[concepts[2]] = 0.6
                infos.append({"id": mid, "concepts": scores, "box": [x0 * 4.0, y0 * 4.0, x1 * 4.0, y1 * 4.0],
                              "area": int((x1 - x0) * (y1 - y0) * 16)})
            np.savez(req["out"], labels=labels, size=np.array([h, w]))
            resp = {"ok": True, "masks": infos}
        elif op == "ask":
            resp = {"ok": True, "answer": a.answer}
        elif op == "quit":
            print(json.dumps({"ok": True}), flush=True)
            return 0
        else:
            resp = {"ok": False, "kind": "protocol", "error": f"unknown op {op!r}"}
        print(json.dumps(resp, ensure_ascii=False), flush=True)
        answered += 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
