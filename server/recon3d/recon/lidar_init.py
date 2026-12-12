"""Initial cloud for LiDAR captures: cross-frame consistent depth samples with surface normals.

init_points.py back-projects every confident depth pixel. LiDAR depth is metric and dense enough that the
initial cloud can also carry the surface orientation, and noise (flying pixels at depth edges, multipath on
shiny surfaces) can be removed by asking neighbouring frames whether they see the same surface:

* consistency: a sample of frame i is projected into frames i + o (o in offsets). Where frame j has
  confident depth at that pixel, the sample is *confirmed* if |z_j - D_j| <= tol and *contradicted* if it
  lies more than tol in front of D_j (frame j looked through it). Behind D_j is occlusion and says nothing.
  A sample is kept if some frame confirms it or none contradicts it.
* normals: per-pixel normal from the cross product of the depth map's central differences, oriented
  towards the camera, invalid at depth discontinuities. Normals are summed per voxel and renormalised.
"""
from __future__ import annotations

import numpy as np

from recon3d.recon.dataset import TrainingSet
from recon3d.recon.init_points import CONF_MIN

DEFAULT_OFFSETS = (-10, -5, 5, 10)
EDGE_REL = 0.05  # central-difference depth jump (relative) above which a normal is not trusted


def _depth_intrinsics(ts: TrainingSet, i: int, dh: int, dw: int, H: int, W: int) -> tuple[float, float, float, float]:
    dK = ts.depth_K[i] if ts.depth_K is not None else None
    if dK is not None:
        dK = dK.detach().cpu().numpy().astype(np.float64)
        return dK[0, 0], dK[1, 1], dK[0, 2], dK[1, 2]
    K = ts.K[i].detach().cpu().numpy().astype(np.float64)
    return K[0, 0] * dw / W, K[1, 1] * dh / H, K[0, 2] * dw / W, K[1, 2] * dh / H


def depth_normals(d: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    """Camera-frame normals [h,w,3] of a depth map (metres, 0 = invalid) and their validity mask [h,w]."""
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    P = np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], axis=-1)
    n = np.zeros_like(P)
    ok = np.zeros((h, w), bool)
    du = P[1:-1, 2:] - P[1:-1, :-2]
    dv = P[2:, 1:-1] - P[:-2, 1:-1]
    c = np.cross(du, dv)
    norm = np.linalg.norm(c, axis=-1)
    dc = d[1:-1, 1:-1]
    nb = np.stack([d[1:-1, 2:], d[1:-1, :-2], d[2:, 1:-1], d[:-2, 1:-1]])
    smooth = (nb > 0).all(0) & (dc > 0) & (np.abs(nb - dc).max(0) <= EDGE_REL * dc) & (norm > 1e-12)
    c = c / np.maximum(norm, 1e-12)[..., None]
    # Orient towards the camera (the viewing ray is +P).
    flip = (c * P[1:-1, 1:-1]).sum(-1) > 0
    c[flip] *= -1
    n[1:-1, 1:-1] = c
    ok[1:-1, 1:-1] = smooth
    return n, ok


def lidar_init_points(
    ts: TrainingSet,
    voxel_size: float = 0.02,
    conf_min: float = CONF_MIN,
    consistency_m: float = 0.03,
    offsets: tuple[int, ...] = DEFAULT_OFFSETS,
    min_points: int = 5000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(xyz [M,3], rgb [M,3] in 0..1, normals [M,3] (zero where unknown), stats), float32.

    consistency_m <= 0 skips the consistency test. Frames with a separate depth pose are not supported
    here (LiDAR depth is synchronous); their samples are back-projected with that pose all the same.
    """
    images = ts.images.detach().cpu().numpy()
    c2ws = ts.c2w.detach().cpu().numpy().astype(np.float64)
    n_img, H, W = images.shape[:3]
    depths = [None if d is None else d.detach().cpu().numpy().astype(np.float64) for d in ts.depths]
    confs = [None if c is None else c.detach().cpu().numpy() for c in ts.confs]
    w2cs = np.linalg.inv(c2ws)

    xyz_all, rgb_all, nrm_all = [], [], []
    n_total = n_dropped = 0
    for i in range(n_img):
        d, c = depths[i], confs[i]
        if d is None or c is None:
            continue
        dh, dw = d.shape
        fx, fy, cx, cy = _depth_intrinsics(ts, i, dh, dw, H, W)
        valid = (c >= conf_min) & (c > 0) & (d > 0) & np.isfinite(d)
        v, u = np.nonzero(valid)
        if len(v) == 0:
            continue
        z = d[v, u]
        pc = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1)
        dc2w = ts.depth_c2w[i] if i < len(ts.depth_c2w) else None
        c2w = c2ws[i] if dc2w is None else dc2w.detach().cpu().numpy().astype(np.float64)
        pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
        keep = np.ones(len(z), bool)
        n_total += len(z)
        if consistency_m > 0:
            confirmed = np.zeros(len(z), bool)
            contradicted = np.zeros(len(z), bool)
            for o in offsets:
                j = i + o
                if not 0 <= j < n_img or depths[j] is None or confs[j] is None:
                    continue
                dj, cj = depths[j], confs[j]
                hj, wj = dj.shape
                fxj, fyj, cxj, cyj = _depth_intrinsics(ts, j, hj, wj, H, W)
                q = pw @ w2cs[j][:3, :3].T + w2cs[j][:3, 3]
                zq = q[:, 2]
                front = zq > 1e-3
                uq = np.full(len(z), -1, np.int64)
                vq = np.full(len(z), -1, np.int64)
                uq[front] = np.round(fxj * q[front, 0] / zq[front] + cxj).astype(np.int64)
                vq[front] = np.round(fyj * q[front, 1] / zq[front] + cyj).astype(np.int64)
                inside = front & (uq >= 0) & (uq < wj) & (vq >= 0) & (vq < hj)
                idx = np.nonzero(inside)[0]
                dq = dj[vq[idx], uq[idx]]
                ok = (cj[vq[idx], uq[idx]] >= conf_min) & (dq > 0)
                idx, dq, zz = idx[ok], dq[ok], zq[idx[ok]]
                confirmed[idx[np.abs(zz - dq) <= consistency_m]] = True
                contradicted[idx[zz < dq - consistency_m]] = True
            keep = confirmed | ~contradicted
            n_dropped += int((~keep).sum())
        nc, nok = depth_normals(d, fx, fy, cx, cy)
        nw = nc[v, u] @ c2w[:3, :3].T
        nw[~nok[v, u]] = 0.0
        iu = np.clip(np.round((u + 0.5) * W / dw - 0.5).astype(int), 0, W - 1)
        iv = np.clip(np.round((v + 0.5) * H / dh - 0.5).astype(int), 0, H - 1)
        xyz_all.append(pw[keep])
        rgb_all.append(images[i][iv[keep], iu[keep]].astype(np.float64))
        nrm_all.append(nw[keep])

    if xyz_all:
        xyz = np.concatenate(xyz_all)
        rgb = np.concatenate(rgb_all)
        nrm = np.concatenate(nrm_all)
        keys = np.floor(xyz / voxel_size).astype(np.int64)
        _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        m = len(counts)
        sx = np.zeros((m, 3)); sc = np.zeros((m, 3)); sn = np.zeros((m, 3))
        np.add.at(sx, inv, xyz)
        np.add.at(sc, inv, rgb)
        np.add.at(sn, inv, nrm)
        xyz = (sx / counts[:, None]).astype(np.float32)
        rgb = (sc / counts[:, None]).astype(np.float32)
        ln = np.linalg.norm(sn, axis=1, keepdims=True)
        # A voxel whose normals disagree (sum much shorter than its count) is an edge or thin structure.
        good = ln[:, 0] > 0.5 * np.maximum(1, (np.abs(sn).sum(1) > 0) * counts)
        nrm = np.where(good[:, None], sn / np.maximum(ln, 1e-12), 0.0).astype(np.float32)
    else:
        xyz = np.zeros((0, 3), np.float32); rgb = np.zeros((0, 3), np.float32); nrm = np.zeros((0, 3), np.float32)

    if len(xyz) < min_points:
        cams = c2ws[:, :3, 3]
        lo, hi = cams.min(axis=0) - 1.0, cams.max(axis=0) + 1.0
        k = min_points - len(xyz)
        extra = np.random.default_rng(seed).uniform(lo, hi, size=(k, 3)).astype(np.float32)
        xyz = np.concatenate([xyz, extra])
        rgb = np.concatenate([rgb, np.full((k, 3), 0.5, np.float32)])
        nrm = np.concatenate([nrm, np.zeros((k, 3), np.float32)])
    stats = {
        "samples": n_total, "inconsistent_dropped": n_dropped, "points": int(len(xyz)),
        "with_normal": int((np.abs(nrm).sum(1) > 0).sum()),
    }
    return xyz, rgb, nrm, stats


def normal_quats(normals: np.ndarray) -> np.ndarray:
    """wxyz quaternions [M,4] rotating the local z axis onto each normal (identity where normal is zero)."""
    n = np.asarray(normals, np.float64)
    q = np.zeros((len(n), 4))
    q[:, 0] = 1.0
    ok = np.abs(n).sum(1) > 0
    nz = n[ok]
    # Rotation from e_z to n: axis e_z x n = (-n_y, n_x, 0), q = (1 + n_z, -n_y, n_x, 0) normalised.
    w = 1.0 + nz[:, 2]
    qq = np.stack([w, -nz[:, 1], nz[:, 0], np.zeros(len(nz))], 1)
    anti = w < 1e-6  # n == -e_z: 180 deg about x
    qq[anti] = (0.0, 1.0, 0.0, 0.0)
    qq /= np.linalg.norm(qq, axis=1, keepdims=True)
    q[ok] = qq
    return q.astype(np.float32)
