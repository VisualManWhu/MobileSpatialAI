"""Instances from the surface points (spec 2026-11-28 §3.4, v3.1).

Clustering runs on the visible-surface point cloud (surface.py): every point has one position and one
feature, so HDBSCAN on [feature, position] partitions space the way instance segmentation needs. A
cluster that is two separate 3D blobs is split; each cluster's points define the object's box and its
per-keyframe mask (by projection); Gaussians are only labelled at the very end, by their nearest
labelled surface point, for highlighting and export.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch

from recon3d.objects.embed import PUSH_MARGIN, scaled_K

log = logging.getLogger(__name__)

MIN_CLUSTER_SIZE = 300
MIN_SAMPLES = 20
MAX_FIT = 300_000
ASSIGN_RADIUS = PUSH_MARGIN / 2
POS_WEIGHT = 1.0  # metres -> feature units; one margin per metre
SPLIT_VOXEL_M = 0.05
SPLIT_GAP_M = 0.3
SPLIT_MIN_PART = 300


@dataclass
class Instance:
    cid: int
    gaussian_idx: np.ndarray  # int64 indices into the splat arrays
    center: np.ndarray  # [3]
    bbox_min: np.ndarray  # [3], 2nd percentile
    bbox_max: np.ndarray  # [3], 98th percentile
    size_lwh: tuple[float, float, float]  # gravity frame: l >= w horizontal, h vertical
    frame_masks: dict[int, np.ndarray] = field(default_factory=dict)  # keyframe idx -> bool [lh, lw]


# ---- clustering --------------------------------------------------------------------------------


def cluster_embeddings(
    feat: np.ndarray,
    cand: np.ndarray,
    *,
    positions: np.ndarray | None = None,
    pos_weight: float = POS_WEIGHT,
    min_cluster_size: int = MIN_CLUSTER_SIZE,
    min_samples: int = MIN_SAMPLES,
    max_fit: int = MAX_FIT,
    assign_radius: float = ASSIGN_RADIUS,
    seed: int = 0,
) -> np.ndarray:
    """[N] int64 labels, 0 = background, 1..k = clusters (largest first). HDBSCAN is fitted on at most
    max_fit candidates; the remaining candidates join the nearest cluster centre within assign_radius.

    With `positions`, the clustering space is [feature, pos_weight x metres]: the in-frame contrastive
    loss only pushes apart objects that share a keyframe, so two desks on opposite sides of a room can
    end up with the same embedding (lab run 11-28: one 49k-Gaussian cluster spanning 7.7 m); their
    distance in space separates them, while touching objects still rely on the embedding."""
    from sklearn.cluster import HDBSCAN

    feat = np.asarray(feat, dtype=np.float32)
    if positions is not None:
        feat = np.concatenate([feat, np.asarray(positions, dtype=np.float32) * pos_weight], axis=1)
    cand = np.asarray(cand, bool)
    labels = np.zeros(len(feat), np.int64)
    idx = np.nonzero(cand)[0]
    if len(idx) < min_cluster_size:
        return labels
    rng = np.random.default_rng(seed)
    fit_idx = idx if len(idx) <= max_fit else np.sort(rng.choice(idx, max_fit, replace=False))
    # the thresholds are meant per object in the full candidate set; on a subsample they shrink with it,
    # else a 400-Gaussian tissue box vanishes when only 58 % of the candidates are fitted (lab run 11-28)
    ratio = len(fit_idx) / len(idx)
    mcs = max(20, int(round(min_cluster_size * ratio)))
    ms = max(5, int(round(min_samples * ratio)))
    # allow_single_cluster: a scene with one object must not come back as all noise
    raw = HDBSCAN(min_cluster_size=mcs, min_samples=ms, allow_single_cluster=True).fit_predict(feat[fit_idx])
    ids, counts = np.unique(raw[raw >= 0], return_counts=True)
    if len(ids) == 0:
        return labels
    order = ids[np.argsort(-counts)]
    remap = {int(old): new + 1 for new, old in enumerate(order)}
    labels[fit_idx] = np.array([remap.get(int(r), 0) for r in raw], np.int64)
    rest = np.setdiff1d(idx, fit_idx, assume_unique=True)
    if len(rest):
        centres = np.stack([feat[fit_idx][raw == old].mean(axis=0) for old in order])
        d = np.linalg.norm(feat[rest][:, None, :] - centres[None, :, :], axis=2)
        nearest = d.argmin(axis=1)
        ok = d[np.arange(len(rest)), nearest] <= assign_radius
        labels[rest[ok]] = nearest[ok] + 1
    return labels


def split_disconnected(means: np.ndarray, labels: np.ndarray, voxel_m: float = SPLIT_VOXEL_M, gap_m: float = SPLIT_GAP_M, min_part: int = SPLIT_MIN_PART) -> np.ndarray:
    """A label whose Gaussians form several 3D components farther than gap_m apart becomes one label
    per component (components under min_part go to background). Labels stay 1..k, largest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    means = np.asarray(means, dtype=np.float64)
    labels = np.asarray(labels, np.int64)
    out = np.zeros_like(labels)
    parts: list[np.ndarray] = []
    reach = int(np.ceil(gap_m / voxel_m))
    for lab in np.unique(labels[labels > 0]):
        idx = np.nonzero(labels == lab)[0]
        vox = np.floor(means[idx] / voxel_m).astype(np.int64)
        uniq, inv = np.unique(vox, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        # voxels within `reach` cells (Chebyshev) of each other are connected
        from scipy.spatial import cKDTree

        tree = cKDTree(uniq)
        pairs = tree.query_pairs(r=reach + 1e-6, p=np.inf, output_type="ndarray")
        n = len(uniq)
        if len(pairs):
            adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        else:
            adj = coo_matrix((n, n))
        _, comp = connected_components(adj, directed=False)
        comp_of_pt = comp[inv]
        for c in np.unique(comp_of_pt):
            members = idx[comp_of_pt == c]
            if len(members) >= min_part:
                parts.append(members)
    parts.sort(key=lambda m: -len(m))
    for new, members in enumerate(parts, start=1):
        out[members] = new
    return out


def _horizontal_extent(xz: np.ndarray) -> tuple[float, float]:
    """(l, w) of the minimum-area bounding rectangle in the horizontal plane (2-98 percentile sides)."""
    best = None
    for deg in range(0, 90, 3):
        t = np.radians(deg)
        c, s = np.cos(t), np.sin(t)
        a = xz[:, 0] * c + xz[:, 1] * s
        b = -xz[:, 0] * s + xz[:, 1] * c
        la = np.percentile(a, 98) - np.percentile(a, 2)
        lb = np.percentile(b, 98) - np.percentile(b, 2)
        if best is None or la * lb < best[0]:
            best = (la * lb, la, lb)
    _, la, lb = best
    return (float(max(la, lb)), float(min(la, lb)))


def instances_from_labels(means: np.ndarray, labels: np.ndarray) -> list[Instance]:
    means = np.asarray(means, dtype=np.float64)
    labels = np.asarray(labels, np.int64)
    out: list[Instance] = []
    for lab in np.unique(labels[labels > 0]):
        idx = np.nonzero(labels == lab)[0]
        p = means[idx]
        lo = np.percentile(p, 2, axis=0)
        hi = np.percentile(p, 98, axis=0)
        l, w = _horizontal_extent(p[:, [0, 2]])
        out.append(Instance(
            cid=int(lab), gaussian_idx=idx.astype(np.int64), center=(lo + hi) / 2, bbox_min=lo, bbox_max=hi,
            size_lwh=(l, w, float(hi[1] - lo[1])),
        ))
    return out


# ---- masks by projection, Gaussian ids by proximity -------------------------------------------


def project(points: np.ndarray, viewmat: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel u, v and camera depth z of world points (OpenCV camera, z forward)."""
    cam = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = cam[:, 2]
    safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
    u = K[0, 0] * cam[:, 0] / safe + K[0, 2]
    v = K[1, 1] * cam[:, 1] / safe + K[1, 2]
    return u, v, z


def instance_masks_by_projection(instances: list[Instance], xyz: np.ndarray, keyframes: list, viewmats, Ks) -> None:
    """Fills inst.frame_masks[i] with the projection of the instance's surface points into keyframe i's
    label grid: the cells hit, with one-cell gaps closed (a 3 x 3 closing fills holes between 2 cm
    voxels without growing the silhouette, which matters for the IoU vote on small objects). Frames
    where fewer than 4 points land are skipped."""
    from scipy.ndimage import binary_closing

    vm = np.asarray(viewmats.detach().cpu().numpy() if isinstance(viewmats, torch.Tensor) else viewmats, dtype=np.float64)
    ks = np.asarray(Ks.detach().cpu().numpy() if isinstance(Ks, torch.Tensor) else Ks, dtype=np.float64)
    xyz = np.asarray(xyz, np.float64)
    struct = np.ones((3, 3), bool)
    for inst in instances:
        pts = xyz[inst.gaussian_idx]
        inst.frame_masks = {}
        for i, kf in enumerate(keyframes):
            lh, lw = kf.labels.shape
            sy, sx = kf.label_scale
            u, v, z = project(pts, vm[i], ks[i])
            cu = np.floor(u / sx).astype(np.int64)
            cv = np.floor(v / sy).astype(np.int64)
            ok = (z > 0) & (cu >= 0) & (cu < lw) & (cv >= 0) & (cv < lh)
            if ok.sum() < 4:
                continue
            m = np.zeros((lh, lw), bool)
            m[cv[ok], cu[ok]] = True
            inst.frame_masks[i] = binary_closing(m, structure=struct) | m


def assign_gaussians(means: np.ndarray, xyz: np.ndarray, point_ids: np.ndarray, radius_m: float = 0.03) -> np.ndarray:
    """uint16 [N] object id per Gaussian: the id of the nearest labelled surface point within radius_m,
    0 otherwise. Display and export only; no decision depends on it."""
    from scipy.spatial import cKDTree

    out = np.zeros(len(means), np.uint16)
    src = np.nonzero(point_ids > 0)[0]
    if len(src) == 0:
        return out
    d, j = cKDTree(np.asarray(xyz, np.float32)[src]).query(np.asarray(means, np.float32), k=1, distance_upper_bound=radius_m)
    ok = np.isfinite(d)
    out[ok] = point_ids[src[j[ok]]].astype(np.uint16)
    return out
