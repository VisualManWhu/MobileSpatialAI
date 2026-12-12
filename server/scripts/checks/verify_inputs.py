"""I0 input checks V1-V3 (read-only): load a capture package with the server's own code and measure
cross-frame LiDAR consistency on the tensors the trainer sees.

V1/V3: for 30 frames i, back-project high-confidence depth of i (depth K = image K scaled to the depth grid,
as trainer._depth_K does) to world with ts.c2w, project into frames i+5 and i+20, compare with their
high-confidence depth. Residual |z_proj - D_j| per point; median and share < 3 cm per pose set.
V2: image / depth sizes and trainer._depth_loss_usable for the first 20 frames.

Run with the Recon3D server venv:  python verify_inputs.py <capture.zip> name=poses_cv.npy ...  (name=arkit
uses the package's own poses)
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from recon3d.capture.format import load_capture
from recon3d.config import PROFILES
from recon3d.recon.dataset import build_training_set
from recon3d.recon.trainer import _depth_K, _depth_loss_usable

HIGH = 0.99  # conf 255/255 = ARKit "high" (medium is 127/255)


def residuals(ts, H, W, pairs, max_depth=4.0):
    out = {}
    for off in sorted({j - i for i, j in pairs}):
        res = []
        for i, j in [(a, b) for a, b in pairs if b - a == off]:
            Di, Ci, Dj, Cj = ts.depths[i], ts.confs[i], ts.depths[j], ts.confs[j]
            if Di is None or Dj is None:
                continue
            Ki, Kj = _depth_K(ts, i, H, W).double(), _depth_K(ts, j, H, W).double()
            dh, dw = Di.shape
            v, u = torch.nonzero((Ci >= HIGH) & (Di > 0.1) & (Di <= max_depth), as_tuple=True)
            z = Di[v, u].double()
            # Pixel (u, v) of the depth grid: K scaled by dw/W maps image coords to depth-grid coords.
            x = (u.double() - Ki[0, 2]) / Ki[0, 0] * z
            y = (v.double() - Ki[1, 2]) / Ki[1, 1] * z
            P = torch.stack([x, y, z, torch.ones_like(z)], 1)
            Pw = P @ ts.c2w[i].double().T
            Pj = Pw @ torch.linalg.inv(ts.c2w[j].double()).T
            zj = Pj[:, 2]
            uj = Kj[0, 0] * Pj[:, 0] / zj + Kj[0, 2]
            vj = Kj[1, 1] * Pj[:, 1] / zj + Kj[1, 2]
            ui, vi = torch.round(uj).long(), torch.round(vj).long()
            ok = (zj > 0.1) & (ui >= 0) & (ui < dw) & (vi >= 0) & (vi < dh)
            ui, vi, zj = ui[ok], vi[ok], zj[ok]
            dj, cj = Dj[vi, ui].double(), Cj[vi, ui]
            good = (cj >= HIGH) & (dj > 0.1) & (dj <= max_depth)
            res.append((zj[good] - dj[good]).abs())
        r = torch.cat(res).numpy()
        out[f"+{off}"] = {"points": int(len(r)), "median_cm": round(float(np.median(r)) * 100, 2),
                          "lt3cm": round(float((r < 0.03).mean()), 3), "p90_cm": round(float(np.quantile(r, 0.9)) * 100, 2)}
    return out


def main():
    zip_path = Path(sys.argv[1])
    sets = dict(a.split("=", 1) for a in sys.argv[2:])
    prof = PROFILES["server"]
    report = {}
    with tempfile.TemporaryDirectory() as td:
        cap = load_capture(zip_path, Path(td))
        n = len(cap.frames)
        idx = np.linspace(0, n - 21, 30).astype(int)
        pairs = [(int(i), int(i) + 5) for i in idx] + [(int(i), int(i) + 20) for i in idx]
        for name, src in sets.items():
            override = None if src == "arkit" else np.load(src)
            ts = build_training_set(cap, prof, "cpu", override)
            N, H, W, _ = ts.images.shape
            if name == "arkit":
                report["V2"] = {
                    "frames": N, "train_image": f"{W}x{H}",
                    "depth": "x".join(map(str, reversed(ts.depths[0].shape))),
                    "K0": [round(float(ts.K[0, 0, 0]), 2), round(float(ts.K[0, 1, 1]), 2),
                           round(float(ts.K[0, 0, 2]), 2), round(float(ts.K[0, 1, 2]), 2)],
                    "depth_K0": [round(float(v), 3) for v in _depth_K(ts, 0, H, W)[[0, 1, 0, 1], [0, 1, 2, 2]]],
                    "conf_values": sorted({round(float(v), 3) for v in torch.unique(ts.confs[0])}),
                    "depth_loss_usable_first20": [bool(_depth_loss_usable(ts, i, H, W)) for i in range(20)],
                    "depth_loss_usable_all": int(sum(_depth_loss_usable(ts, i, H, W) for i in range(N))),
                }
                print("V2", json.dumps(report["V2"]), flush=True)
            report[name] = residuals(ts, H, W, pairs)
            print(name, json.dumps(report[name]), flush=True)
            del ts
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
