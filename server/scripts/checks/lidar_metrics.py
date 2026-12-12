"""LiDAR-referenced geometry metrics for a trained scene on an iPhone LiDAR capture (fast mode / ARKit poses).

(a) every `stride`-th frame: expected depth rendered at training resolution, average-pooled to the depth
    grid (as the trainer's depth loss does), vs high-confidence LiDAR depth <= 4 m: median |error|, share < 3 cm;
(b) share of opaque Gaussians (opacity > 0.5) farther than 10 cm from the high-confidence LiDAR cloud
    (all frames, 2 cm voxels; no consistency filtering so the reference is the same for every variant);
(c) median distance from LiDAR cloud points to the nearest opaque Gaussian (completeness);
(d) flatness: on planar LiDAR patches (walls, floor, tabletops: local PCA over 60 neighbours with the
    smallest eigenvalue < 6% of the sum; the fused multi-frame cloud is ~1-2 cm thick), the distance of each opaque Gaussian centre within 10 cm of
    such a patch to the patch's plane (median and p90), i.e. how thick the reconstructed flat surfaces are.
Usage (Recon3D venv, PYTHONPATH = branch server dir):
  python lidar_metrics.py <capture.zip> <out.json> name=scene.ply[::poses_cv.npy] ... [--stride 10]
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from recon3d.capture.format import load_capture
from recon3d.config import PROFILES
from recon3d.recon.dataset import build_training_set
from recon3d.recon.export_splat import load_ply
from recon3d.recon.trainer import _depth_K, _rasterize

HIGH = 0.99
MAX_D = 4.0


def lidar_cloud(ts, H, W, voxel=0.02):
    pts = []
    for i, d in enumerate(ts.depths):
        if d is None:
            continue
        c = ts.confs[i]
        K = _depth_K(ts, i, H, W).double()
        v, u = torch.nonzero((c >= HIGH) & (d > 0.1) & (d <= MAX_D), as_tuple=True)
        z = d[v, u].double()
        P = torch.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
        c2w = ts.c2w[i].double()
        pts.append((P @ c2w[:3, :3].T + c2w[:3, 3]).numpy())
    xyz = np.concatenate(pts)
    keys = np.floor(xyz / voxel).astype(np.int64)
    _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    s = np.zeros((len(cnt), 3)); np.add.at(s, inv.reshape(-1), xyz)
    return s / cnt[:, None]


@torch.no_grad()
def planar_patches(ref, n_sample=300000, k=60, flat=0.06, seed=0):
    """(centroids [M,3], normals [M,3]) of planar LiDAR neighbourhoods around a subsample of the cloud."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ref), min(n_sample, len(ref)), replace=False)
    tree = cKDTree(ref)
    _, nb = tree.query(ref[idx], k=k, workers=-1)
    P = ref[nb]  # [M,k,3]
    c = P.mean(1)
    X = P - c[:, None]
    cov = np.einsum("mki,mkj->mij", X, X) / k
    w, v = np.linalg.eigh(cov)
    planar = w[:, 0] < flat * w.sum(1)
    return c[planar], v[planar, :, 0]


def flatness(xyz, cent, nrm, max_d=0.10):
    d, j = cKDTree(cent).query(xyz, workers=-1)
    near = d < max_d
    r = np.abs(((xyz[near] - cent[j[near]]) * nrm[j[near]]).sum(1))
    return {"planar_gaussians": int(near.sum()), "plane_resid_median_cm": round(float(np.median(r)) * 100, 2),
            "plane_resid_p90_cm": round(float(np.quantile(r, 0.9)) * 100, 2)}


@torch.no_grad()
def depth_errors(splats, ts, H, W, stride):
    params = {k: getattr(splats, k) for k in ("means", "quats", "scales", "opacities", "sh0", "shN")}
    errs = []
    for i in range(0, len(ts.depths), stride):
        d = ts.depths[i]
        if d is None:
            continue
        vm = torch.linalg.inv(ts.c2w[i].cuda())[None]
        out, _, _ = _rasterize(params, vm, ts.K[i : i + 1].cuda(), W, H, 0, "ED")
        dh, dw = d.shape
        pooled = F.avg_pool2d(out[..., 0][None], kernel_size=(H // dh, W // dw))[0, 0].cpu()
        m = (ts.confs[i] >= HIGH) & (d > 0.1) & (d <= MAX_D)
        errs.append((pooled[m] - d[m]).abs().numpy())
    e = np.concatenate(errs)
    return {"frames": len(errs), "abs_err_median_cm": round(float(np.median(e)) * 100, 2),
            "lt3cm": round(float((e < 0.03).mean()), 4), "abs_err_p90_cm": round(float(np.quantile(e, 0.9)) * 100, 2)}


def main():
    args = sys.argv[1:]
    stride = 10
    if "--stride" in args:
        k = args.index("--stride"); stride = int(args[k + 1]); del args[k : k + 2]
    zip_path, out = Path(args[0]), Path(args[1])
    scenes = dict(a.split("=", 1) for a in args[2:])
    res = json.loads(out.read_text()) if out.exists() else {}
    with tempfile.TemporaryDirectory() as td:
        cap = load_capture(zip_path, Path(td))
        ts = build_training_set(cap, PROFILES["server"], "cpu")
        N, H, W, _ = ts.images.shape
        ref = lidar_cloud(ts, H, W)
        tree = cKDTree(ref)
        cent, nrm = planar_patches(ref)
        print("planar patches", len(cent), flush=True)
        res["_reference"] = {"lidar_points_2cm": int(len(ref)), "stride": stride}
        print("reference", len(ref), flush=True)
        ts_arkit = ts
        for name, spec in scenes.items():
            ply, _, poses = spec.partition("::")
            if poses:  # precise-mode scene: evaluate with its own (COLMAP) poses; reference cloud stays ARKit
                ts = build_training_set(cap, PROFILES["server"], "cpu", np.load(poses))
            else:
                ts = ts_arkit
            splats = load_ply(Path(ply), device="cuda")
            op = torch.sigmoid(splats.opacities).cpu().numpy()
            xyz = splats.means.cpu().numpy()[op > 0.5]
            d_g, _ = tree.query(xyz, workers=-1)
            d_l, _ = cKDTree(xyz).query(ref, workers=-1)
            r = {"ply": ply, "gaussians": int(len(op)), "opaque": int(len(xyz)),
                 "opaque_gt10cm_from_lidar": round(float((d_g > 0.10).mean()), 4),
                 "lidar_to_gaussian_median_cm": round(float(np.median(d_l)) * 100, 2),
                 "lidar_within_5cm": round(float((d_l < 0.05).mean()), 4)}
            r.update(flatness(xyz, cent, nrm))
            r.update(depth_errors(splats, ts, H, W, stride))
            print(name, json.dumps(r), flush=True)
            res[name] = r
            out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
            del splats
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
