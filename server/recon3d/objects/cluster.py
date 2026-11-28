"""Instances from the per-Gaussian embeddings (spec 2026-11-28 §3.4).

Candidates = solid Gaussians whose centre fell on a SAM 3 mask in at least min_hits keyframes where
they were visible; HDBSCAN on their features gives the clusters; a cluster that is two separate
3D blobs is split; each cluster's Gaussians are the object's highlight set and define its box.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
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
MASK_ALPHA = 0.5


@dataclass
class Instance:
    cid: int
    gaussian_idx: np.ndarray  # int64 indices into the splat arrays
    center: np.ndarray  # [3]
    bbox_min: np.ndarray  # [3], 2nd percentile
    bbox_max: np.ndarray  # [3], 98th percentile
    size_lwh: tuple[float, float, float]  # gravity frame: l >= w horizontal, h vertical
    frame_masks: dict[int, np.ndarray] = field(default_factory=dict)  # keyframe idx -> bool [lh, lw]


# ---- candidates -------------------------------------------------------------------------------


def project(means: np.ndarray, viewmat: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel u, v and camera depth z of world points (OpenCV camera, z forward)."""
    cam = means @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = cam[:, 2]
    safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
    u = K[0, 0] * cam[:, 0] / safe + K[0, 2]
    v = K[1, 1] * cam[:, 1] / safe + K[1, 2]
    return u, v, z


def mask_hits(means: np.ndarray, keyframes: list, viewmats, Ks, visible: Callable[[int], np.ndarray]) -> np.ndarray:
    """[N] int: keyframes in which the Gaussian is visible (visible(i) -> bool [N]) and its centre
    projects onto a mask cell of keyframes[i]."""
    means = np.asarray(means, dtype=np.float64)
    vm = np.asarray(viewmats.detach().cpu().numpy() if isinstance(viewmats, torch.Tensor) else viewmats, dtype=np.float64)
    ks = np.asarray(Ks.detach().cpu().numpy() if isinstance(Ks, torch.Tensor) else Ks, dtype=np.float64)
    hits = np.zeros(len(means), np.int32)
    for i, kf in enumerate(keyframes):
        lh, lw = kf.labels.shape
        sy, sx = kf.label_scale
        u, v, z = project(means, vm[i], ks[i])
        cu = np.floor(u / sx).astype(np.int64)
        cv = np.floor(v / sy).astype(np.int64)
        inside = (z > 0) & (cu >= 0) & (cu < lw) & (cv >= 0) & (cv < lh)
        on = np.zeros(len(means), bool)
        on[inside] = kf.labels[cv[inside], cu[inside]] > 0
        hits += (on & np.asarray(visible(i), bool)).astype(np.int32)
    return hits


def candidate_mask(opacities: np.ndarray, hits: np.ndarray, min_opacity: float = 0.1, min_hits: int = 3) -> np.ndarray:
    return (np.asarray(opacities) >= min_opacity) & (np.asarray(hits) >= min_hits)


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


def fill_by_proximity(
    means: np.ndarray, opacities: np.ndarray, labels: np.ndarray, radius_m: float = 0.02, min_opacity: float = 0.1,
    allowed: np.ndarray | None = None,
) -> np.ndarray:
    """One pass of region growing: an unlabelled Gaussian with opacity >= min_opacity (and `allowed`,
    when given: typically "not on a structure plane") takes the label of the nearest labelled Gaussian
    within radius_m. Fills the semi-transparent shell around a clustered object (the candidate filter
    only admits well-hit Gaussians) so the highlight is not thin."""
    from scipy.spatial import cKDTree

    labels = np.asarray(labels, np.int64).copy()
    src = np.nonzero(labels > 0)[0]
    if len(src) == 0:
        return labels
    fillable = (labels == 0) & (np.asarray(opacities) >= min_opacity)
    if allowed is not None:
        fillable &= np.asarray(allowed, bool)
    cand = np.nonzero(fillable)[0]
    if len(cand) == 0:
        return labels
    d, j = cKDTree(np.asarray(means, np.float32)[src]).query(np.asarray(means, np.float32)[cand], k=1, distance_upper_bound=radius_m)
    ok = np.isfinite(d)
    labels[cand[ok]] = labels[src[j[ok]]]
    return labels


# ---- instances ---------------------------------------------------------------------------------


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


def off_structure(means: np.ndarray, room, band_m: float = 0.05) -> np.ndarray:
    """bool [N]: Gaussians farther than band_m from every structure plane (floor, ceiling, walls)."""
    p = np.asarray(means, np.float64)
    on = np.zeros(len(p), bool)
    if room.floor_y is not None:
        on |= np.abs(p[:, 1] - room.floor_at(p)) < band_m
    if room.ceiling_y is not None:
        on |= np.abs(p[:, 1] - room.ceiling_at(p)) < band_m
    for w in room.walls:
        on |= np.abs(room.wall_distance(p, w)) < band_m
    return ~on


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


# ---- renders (GPU) -----------------------------------------------------------------------------


DEPTH_MARGIN_M = 0.1
DEPTH_MARGIN_REL = 0.05


@torch.no_grad()
def visible_gaussians(splats, viewmat: torch.Tensor, K: torch.Tensor, w: int, h: int) -> np.ndarray:
    """bool [N]: Gaussians inside the frustum whose centre is not behind the rendered surface at its
    pixel (expected depth from a full-scene render, margin DEPTH_MARGIN_M + DEPTH_MARGIN_REL x depth)."""
    from gsplat import rasterization

    N = len(splats.means)
    out, alpha, info = rasterization(
        means=splats.means, quats=splats.quats, scales=torch.exp(splats.scales), opacities=torch.sigmoid(splats.opacities),
        colors=torch.zeros(N, 3, device=splats.means.device), viewmats=viewmat, Ks=K, width=w, height=h,
        sh_degree=None, packed=True, render_mode="RGB+ED",
    )
    depth = out[0, ..., 3]
    radii = info["radii"]
    if radii.dim() >= 2 and radii.shape[-1] == 2:
        radii = radii.amax(dim=-1)
    ids = info.get("gaussian_ids")
    in_frustum = torch.zeros(N, dtype=torch.bool, device=splats.means.device)
    if ids is not None:
        in_frustum[ids[radii > 0]] = True
    else:
        in_frustum = (radii > 0).any(dim=0)
    cam = splats.means @ viewmat[0, :3, :3].T + viewmat[0, :3, 3]
    z = cam[:, 2]
    safe = torch.where(z.abs() > 1e-6, z, torch.full_like(z, 1e-6))
    u = (K[0, 0, 0] * cam[:, 0] / safe + K[0, 0, 2]).long()
    v = (K[0, 1, 1] * cam[:, 1] / safe + K[0, 1, 2]).long()
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    surf = torch.zeros(N, device=z.device)
    surf[inside] = depth[v[inside], u[inside]]
    covered = torch.zeros(N, dtype=torch.bool, device=z.device)
    covered[inside] = alpha[0, ..., 0][v[inside], u[inside]] > MASK_ALPHA
    not_behind = ~covered | (z <= surf + DEPTH_MARGIN_M + DEPTH_MARGIN_REL * surf)
    return (in_frustum & inside & not_behind).cpu().numpy()


@torch.no_grad()
def render_instance_masks(splats, instances: list[Instance], keyframes: list, viewmats: torch.Tensor, Ks: torch.Tensor, render=None) -> None:
    """Fills inst.frame_masks[i] = alpha(> MASK_ALPHA) of the instance's Gaussians alone, at the label
    resolution of keyframes[i]. `render(splats_subset, viewmat, K, w, h) -> alpha [h, w]` is injectable."""
    from recon3d.objects.embed import render_features

    device = splats.means.device
    for inst in instances:
        sel = torch.from_numpy(inst.gaussian_idx).to(device)
        sub = type(splats)(
            means=splats.means[sel], scales=splats.scales[sel], quats=splats.quats[sel], opacities=splats.opacities[sel],
            sh0=splats.sh0[sel], shN=splats.shN[sel],
        )
        for i, kf in enumerate(keyframes):
            lh, lw = kf.labels.shape
            K_small = scaled_K(Ks[i : i + 1].to(device), lw / kf.size[1], lh / kf.size[0])
            if render is not None:
                alpha = render(sub, viewmats[i : i + 1].to(device), K_small, lw, lh)
            else:
                _, alpha = render_features(sub, torch.zeros(len(sel), 1, device=device), viewmats[i : i + 1].to(device), K_small, lw, lh)
            inst.frame_masks[i] = (alpha > MASK_ALPHA).cpu().numpy()
