"""V6: RGB-pose alignment check without training. For 40 frames i: back-project high-confidence LiDAR depth
of i (synchronous with the pose), project into frame i+3 with the package poses, sample both images and
compare grey values (median |diff|, 0-255). A wrong image/pose pairing raises it.
Usage: zip[::poses_cv.npy] ...  (poses_cv.npy = precise-mode poses instead of the package's)"""
import sys, tempfile
from pathlib import Path
import numpy as np, torch
from recon3d.capture.format import load_capture
from recon3d.config import PROFILES
from recon3d.recon.dataset import build_training_set
from recon3d.recon.trainer import _depth_K

for arg in sys.argv[1:]:
    z, _, poses = arg.partition("::")
    with tempfile.TemporaryDirectory() as td:
        ts = build_training_set(load_capture(Path(z), Path(td)), PROFILES["server"], "cpu", np.load(poses) if poses else None)
    N, H, W, _ = ts.images.shape
    grey = ts.images.mean(-1)
    diffs = []
    for i in np.linspace(0, N - 4, 40).astype(int):
        j = i + 3
        d, c = ts.depths[i], ts.confs[i]
        Kd = _depth_K(ts, i, H, W).double()
        v, u = torch.nonzero((c >= 0.99) & (d > 0.1) & (d < 4), as_tuple=True)
        zz = d[v, u].double()
        P = torch.stack([(u - Kd[0, 2]) / Kd[0, 0] * zz, (v - Kd[1, 2]) / Kd[1, 1] * zz, zz, torch.ones_like(zz)], 1)
        # image pixel of the depth cell centre in frame i
        ui = ((u + 0.5) * W / d.shape[1] - 0.5).round().long(); vi = ((v + 0.5) * H / d.shape[0] - 0.5).round().long()
        Pw = P @ ts.c2w[i].double().T
        Q = Pw @ torch.linalg.inv(ts.c2w[j].double()).T
        K = ts.K[j].double()
        uj = (K[0, 0] * Q[:, 0] / Q[:, 2] + K[0, 2]).round().long(); vj = (K[1, 1] * Q[:, 1] / Q[:, 2] + K[1, 2]).round().long()
        ok = (Q[:, 2] > 0.1) & (uj >= 0) & (uj < W) & (vj >= 0) & (vj < H)
        diffs.append((grey[i][vi[ok], ui[ok]] - grey[j][vj[ok], uj[ok]]).abs().numpy() * 255)
    e = np.concatenate(diffs)
    print(Path(z).name + (" [" + Path(poses).parent.name + " poses]" if poses else " [ARKit poses]"), "median |grey diff| %.2f, mean %.2f, n=%d" % (np.median(e), e.mean(), len(e)), flush=True)
