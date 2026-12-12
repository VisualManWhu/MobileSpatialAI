"""Visible-surface point cloud with per-point instance features (spec 2026-11-28 §3.4, v3.1).

Decisions about objects are made on surface points, not on Gaussians: a Gaussian is an overlapping,
semi-transparent rendering primitive, while instance segmentation wants a partition of space. For
every keyframe the trained scene is rendered once more with the learned feature as colour plus the
camera depth and its square, giving per pixel: feature, expected depth, depth variance and alpha.
Pixels are kept only where the depth is trustworthy (alpha high, one dominant depth mode, away from
mask boundaries) and where the point agrees with the depth seen from neighbouring keyframes; the survivors
are fused on a 2 cm voxel grid with a support count that later weights the clustering.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

log = logging.getLogger(__name__)

ALPHA_MIN = 0.9
DEPTH_SIGMA_M = 0.08  # allowed depth std inside the dominant mode: a 3DGS surface is a few cm thick (median 5.6 cm on the 11-09 scene), so base ...
DEPTH_SIGMA_REL = 0.02  # ... plus this fraction of the depth
BOUNDARY_CELLS = 2  # pixels this close to a mask boundary are discarded (depth mixes two objects)
CONSIST_M = 0.05  # same thickness argument for the cross-view depth agreement
CONSIST_REL = 0.02
MIN_CONSISTENT_VIEWS = 2
NEIGHBOUR_VIEWS = 6
VOXEL_M = 0.02
MIN_SUPPORT = 3


@dataclass
class SurfaceView:
    """One keyframe's render at label resolution: everything [h, w] except feat [h, w, D]."""

    frame_idx: int
    feat: np.ndarray
    depth: np.ndarray
    depth_std: np.ndarray
    alpha: np.ndarray
    K: np.ndarray  # [3, 3] at this resolution
    c2w: np.ndarray  # [4, 4] OpenCV camera-to-world
    peak: np.ndarray | None = None  # share of the pixel's opacity mass in the dominant depth bins (None = 1)


@dataclass
class SurfacePoints:
    xyz: np.ndarray  # [M, 3] float32, world
    feat: np.ndarray  # [M, D] float32, alpha-weighted mean over the supporting views
    support: np.ndarray  # [M] int32, number of consistent views that saw the voxel


# ---- rendering --------------------------------------------------------------------------------

DEPTH_BINS = 48
DEPTH_MIN_M = 0.25
DEPTH_MAX_M = 8.0
PEAK_MIN = 0.6  # share of a pixel's opacity mass that must sit in the dominant depth bin (+-1)


def _bin_edges(device) -> torch.Tensor:
    return torch.logspace(np.log10(DEPTH_MIN_M), np.log10(DEPTH_MAX_M), DEPTH_BINS + 1, device=device)


@torch.no_grad()
def render_surface_view(splats, feat: torch.Tensor, viewmat: torch.Tensor, K: torch.Tensor, w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(feat [h,w,D], depth [h,w], depth_std [h,w], alpha [h,w], peak [h,w]) for one camera.

    A 3DGS ray is a whole distribution of depths (fog, floaters, layered semi-transparent Gaussians),
    so the plain expected depth mixes surfaces and its variance is large almost everywhere (lab run
    11-28: median std 0.2 m at 1.7 m). The depth is therefore read off the dominant mode: the opacity
    mass per log-spaced depth bin is rendered (one channel per bin, plus z and z^2 per bin), the
    bin with the most mass and its two neighbours give the surface depth, its std and `peak`, the
    share of the pixel's mass in those bins. Features are alpha-normalised over the whole ray."""
    from gsplat import rasterization

    dev = splats.means.device
    cam = splats.means @ viewmat[0, :3, :3].T + viewmat[0, :3, 3]
    z = cam[:, 2]
    edges = _bin_edges(dev)
    b = torch.bucketize(z.clamp(DEPTH_MIN_M, DEPTH_MAX_M - 1e-6), edges) - 1
    b = b.clamp(0, DEPTH_BINS - 1)
    onehot = torch.zeros(len(z), DEPTH_BINS, device=dev)
    onehot[torch.arange(len(z), device=dev), b] = 1.0
    colors = torch.cat([feat, onehot, onehot * z[:, None], onehot * (z * z)[:, None]], dim=1)
    common = dict(
        means=splats.means, quats=splats.quats, scales=torch.exp(splats.scales), opacities=torch.sigmoid(splats.opacities),
        viewmats=viewmat, Ks=K, width=w, height=h, sh_degree=None, packed=True, render_mode="RGB",
    )
    out, alpha, _ = rasterization(colors=colors, **common)
    out = out[0]
    a = alpha[0, ..., 0]
    d = feat.shape[1]
    f = out[..., :d] / a.clamp_min(1e-6)[..., None]
    mass = out[..., d : d + DEPTH_BINS]
    mz = out[..., d + DEPTH_BINS : d + 2 * DEPTH_BINS]
    mz2 = out[..., d + 2 * DEPTH_BINS : d + 3 * DEPTH_BINS]
    # dominant bin +- 1 neighbour
    k3 = torch.nn.functional.avg_pool1d(mass.reshape(-1, 1, DEPTH_BINS), 3, stride=1, padding=1).reshape(h, w, DEPTH_BINS) * 3
    best = k3.argmax(dim=-1)
    lo = (best - 1).clamp_min(0)
    hi = (best + 1).clamp_max(DEPTH_BINS - 1)
    idx = torch.arange(DEPTH_BINS, device=dev).view(1, 1, -1)
    win = (idx >= lo[..., None]) & (idx <= hi[..., None])
    m = (mass * win).sum(-1)
    depth = (mz * win).sum(-1) / m.clamp_min(1e-9)
    var = ((mz2 * win).sum(-1) / m.clamp_min(1e-9) - depth * depth).clamp_min(0.0)
    peak = m / a.clamp_min(1e-6)
    depth = torch.where(m > 1e-6, depth, torch.zeros_like(depth))
    return f.cpu().numpy(), depth.cpu().numpy(), var.sqrt().cpu().numpy(), a.cpu().numpy(), peak.cpu().numpy()


# ---- LiDAR depth instead of the rendered depth --------------------------------------------------

LIDAR_EDGE_M = 0.05  # depth range in a 3x3 neighbourhood above max(this, LIDAR_EDGE_REL x depth) = discontinuity
LIDAR_EDGE_REL = 0.03
LIDAR_CONF_MIN = 100  # 8-bit confidence (ARKit high = 255, medium = 127): high and medium


def lidar_depth_on_grid(depth_m: np.ndarray, conf_u8: np.ndarray | None, h: int, w: int) -> np.ndarray:
    """Metric depth [h, w] on a label grid from a sensor depth map that spans the same field of view.

    Nearest-neighbour upsampling (no blending across edges); cells whose source pixel is low-confidence,
    invalid or next to a depth discontinuity get 0 (no surface point there)."""
    d = np.asarray(depth_m, np.float64)
    dh, dw = d.shape
    ok = np.isfinite(d) & (d > 0)
    if conf_u8 is not None:
        ok &= np.asarray(conf_u8) >= LIDAR_CONF_MIN
    pad = np.pad(np.where(ok, d, np.nan), 1, mode="edge")
    win = np.stack([pad[1 + dy : 1 + dy + dh, 1 + dx : 1 + dx + dw] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    with np.errstate(invalid="ignore"):
        rng = np.nanmax(win, 0) - np.nanmin(win, 0)
        edge = ~np.isfinite(win).all(0) | (rng > np.maximum(LIDAR_EDGE_M, LIDAR_EDGE_REL * d))
    good = np.where(ok & ~edge, d, 0.0)
    vs = np.minimum(((np.arange(h) + 0.5) * dh / h).astype(np.int64), dh - 1)
    us = np.minimum(((np.arange(w) + 0.5) * dw / w).astype(np.int64), dw - 1)
    return good[vs][:, us].astype(np.float32)


def with_lidar_depth(view: "SurfaceView", lidar: np.ndarray) -> "SurfaceView":
    """The view with LiDAR depth wherever the sensor measured (zero spread, full weight, dominant-mode test
    passed); elsewhere (glass, beyond range, low confidence, depth edges) the rendered depth and its
    reliability tests stay, so coverage is never below the render-only surface. The feature is the render's.

    First run (12-05 office) used LiDAR cells only: 85.6 k surface points and 9 objects, because about half
    of the cells are below high confidence and every cell next to them was dropped as a possible edge."""
    valid = lidar > 0
    peak = view.peak if view.peak is not None else np.ones_like(lidar, np.float32)
    return SurfaceView(
        view.frame_idx, view.feat,
        np.where(valid, lidar, view.depth).astype(np.float32),
        np.where(valid, 0.0, view.depth_std).astype(np.float32),
        np.where(valid, 1.0, view.alpha).astype(np.float32),
        view.K, view.c2w,
        np.where(valid, 1.0, peak).astype(np.float32),
    )


# ---- per-view filtering -------------------------------------------------------------------------


def mask_boundary(labels: np.ndarray, cells: int = BOUNDARY_CELLS) -> np.ndarray:
    """bool [h,w]: within `cells` of a change in the label map (object/background or object/object)."""
    lab = labels.astype(np.int32)
    edge = np.zeros(lab.shape, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge[:-1, :] |= lab[1:, :] != lab[:-1, :]
    if cells <= 0 or not edge.any():
        return edge
    from scipy.ndimage import binary_dilation

    return binary_dilation(edge, iterations=cells)


def reliable_pixels(view: SurfaceView, labels: np.ndarray | None = None) -> np.ndarray:
    """bool [h,w]: alpha >= ALPHA_MIN, depth > 0, depth std within DEPTH_SIGMA_M + DEPTH_SIGMA_REL x depth,
    not next to a mask boundary."""
    ok = (view.alpha >= ALPHA_MIN) & (view.depth > 0) & np.isfinite(view.depth)
    ok &= view.depth_std <= DEPTH_SIGMA_M + DEPTH_SIGMA_REL * np.maximum(view.depth, 0)
    if view.peak is not None:
        ok &= view.peak >= PEAK_MIN
    if labels is not None:
        ok &= ~mask_boundary(labels)
    return ok


def backproject(view: SurfaceView, valid: np.ndarray) -> np.ndarray:
    """World points [n, 3] (float64) of the valid pixels (pixel centres)."""
    vs, us = np.nonzero(valid)
    z = view.depth[vs, us].astype(np.float64)
    K = view.K
    x = (us + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (vs + 0.5 - K[1, 2]) / K[1, 1] * z
    cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
    return (cam @ view.c2w.T)[:, :3]


def project_depth(points: np.ndarray, view: SurfaceView) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(u, v, z, inside) of world points in `view`'s pixel grid."""
    w2c = np.linalg.inv(view.c2w)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
    u = np.floor(view.K[0, 0] * cam[:, 0] / safe + view.K[0, 2]).astype(np.int64)
    v = np.floor(view.K[1, 1] * cam[:, 1] / safe + view.K[1, 2]).astype(np.int64)
    h, w = view.depth.shape
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, z, inside


def consistent_views(points: np.ndarray, others: list[SurfaceView]) -> np.ndarray:
    """[n] int: in how many of `others` the point's depth matches that view's rendered depth
    (|dz| <= CONSIST_M + CONSIST_REL x z, alpha >= ALPHA_MIN). Points outside a view do not count."""
    count = np.zeros(len(points), np.int32)
    for o in others:
        u, v, z, inside = project_depth(points, o)
        idx = np.nonzero(inside)[0]
        d = o.depth[v[idx], u[idx]]
        a = o.alpha[v[idx], u[idx]]
        ok = (a >= ALPHA_MIN) & (np.abs(z[idx] - d) <= CONSIST_M + CONSIST_REL * z[idx])
        count[idx[ok]] += 1
    return count


def neighbour_views(i: int, views: list[SurfaceView], k: int = NEIGHBOUR_VIEWS) -> list[SurfaceView]:
    """The k other views whose camera centres are nearest to view i's (they see the same surfaces)."""
    centres = np.stack([v.c2w[:3, 3] for v in views])
    d = np.linalg.norm(centres - centres[i], axis=1)
    d[i] = np.inf
    order = np.argsort(d)[:k]
    return [views[j] for j in order if np.isfinite(d[j])]


# ---- fusion ------------------------------------------------------------------------------------


def fuse(points: np.ndarray, feats: np.ndarray, weights: np.ndarray, voxel_m: float = VOXEL_M, min_support: int = MIN_SUPPORT) -> SurfacePoints:
    """Voxel fusion: mean position, weight-averaged feature and the number of contributing samples per
    voxel; voxels with fewer than min_support samples are dropped."""
    if len(points) == 0:
        return SurfacePoints(np.zeros((0, 3), np.float32), np.zeros((0, feats.shape[1] if feats.ndim == 2 else 0), np.float32), np.zeros(0, np.int32))
    keys = np.floor(points / voxel_m).astype(np.int64) + (1 << 20)
    packed = (keys[:, 0] << 42) | (keys[:, 1] << 21) | keys[:, 2]
    uniq, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    w = np.asarray(weights, np.float64).reshape(-1)
    wsum = np.bincount(inv, weights=w, minlength=len(uniq))
    xyz = np.stack([np.bincount(inv, weights=points[:, c] * w, minlength=len(uniq)) for c in range(3)], axis=1) / np.maximum(wsum, 1e-9)[:, None]
    feat = np.stack([np.bincount(inv, weights=feats[:, c] * w, minlength=len(uniq)) for c in range(feats.shape[1])], axis=1) / np.maximum(wsum, 1e-9)[:, None]
    keep = counts >= min_support
    return SurfacePoints(xyz[keep].astype(np.float32), feat[keep].astype(np.float32), counts[keep].astype(np.int32))


# ---- the whole stage ---------------------------------------------------------------------------


def build_surface(views: list[SurfaceView], keyframes: list | None = None, *, voxel_m: float = VOXEL_M, min_support: int = MIN_SUPPORT) -> SurfacePoints:
    """Reliable pixels of every view -> world points -> multi-view consistency -> voxel fusion.
    keyframes[i].labels (optional) supplies the mask boundaries to avoid."""
    pts_all, feat_all, w_all = [], [], []
    n_pixels = n_reliable = n_consistent = 0
    for i, view in enumerate(views):
        labels = keyframes[i].labels if keyframes is not None else None
        valid = reliable_pixels(view, labels)
        n_pixels += valid.size
        n_reliable += int(valid.sum())
        if not valid.any():
            continue
        pts = backproject(view, valid)
        count = consistent_views(pts, neighbour_views(i, views))
        ok = count >= MIN_CONSISTENT_VIEWS
        n_consistent += int(ok.sum())
        if not ok.any():
            continue
        vs, us = np.nonzero(valid)
        pts_all.append(pts[ok])
        feat_all.append(view.feat[vs[ok], us[ok]])
        w_all.append(view.alpha[vs[ok], us[ok]])
    if not pts_all:
        log.warning("surface: no reliable surface point in %d views", len(views))
        return fuse(np.zeros((0, 3)), np.zeros((0, 1)), np.zeros(0), voxel_m, min_support)
    surf = fuse(np.concatenate(pts_all), np.concatenate(feat_all), np.concatenate(w_all), voxel_m, min_support)
    log.info("surface: %d px -> %d reliable -> %d consistent -> %d voxels (support >= %d)", n_pixels, n_reliable, n_consistent, len(surf.xyz), min_support)
    return surf
