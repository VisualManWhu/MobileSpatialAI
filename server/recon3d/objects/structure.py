"""Room structure (floor, ceiling, walls) fitted on the Gaussian centres (spec 2026-11-28 §3.1).

World frame is ARCore's: +Y up, poses gravity-aligned. Floor / ceiling are peaks of the height
histogram, walls are vertical planes found by RANSAC (a vertical plane is a line in the top view,
so pairs of points suffice). `gaussian_points` turns scene.ply into the input cloud."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_INLIER_M = 0.03
UP = np.array([0.0, 1.0, 0.0])


@dataclass(frozen=True)
class Wall:
    id: int
    normal: np.ndarray  # unit, horizontal, pointing into the room
    d: float  # plane: normal · p + d = 0
    u: np.ndarray  # horizontal in-plane unit axis
    extent: tuple[float, float, float, float]  # u_min, u_max, y_min, y_max

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "normal": [float(v) for v in self.normal],
            "d": float(self.d),
            "u": [float(v) for v in self.u],
            "extent": [float(v) for v in self.extent],
        }


CELL_M = 1.0  # XZ cell of the local floor / ceiling height grids


@dataclass(frozen=True)
class Room:
    floor_y: float | None  # dominant floor height (global)
    ceiling_y: float | None
    walls: list[Wall]
    # Local heights per CELL_M cell (floor(x / CELL_M), floor(z / CELL_M)): over a long trajectory the
    # reconstructed floor drifts by decimetres, so "on the floor" must be judged against the floor there.
    floor_cells: dict | None = None
    ceiling_cells: dict | None = None

    def _height_at(self, cells: dict | None, default: float | None, p: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(p, dtype=np.float64))
        if default is None:
            return np.full(len(p), np.nan)
        out = np.full(len(p), float(default))
        if cells:
            ix = np.floor(p[:, 0] / CELL_M).astype(np.int64)
            iz = np.floor(p[:, 2] / CELL_M).astype(np.int64)
            keys, inverse = np.unique(np.stack([ix, iz], axis=1), axis=0, return_inverse=True)
            vals = np.array([cells.get((int(a), int(b)), float(default)) for a, b in keys])
            out = vals[inverse.reshape(-1)]
        return out

    def floor_at(self, p: np.ndarray) -> np.ndarray:
        """Floor height under each point (local cell, else the global floor; NaN without a floor)."""
        return self._height_at(self.floor_cells, self.floor_y, p)

    def ceiling_at(self, p: np.ndarray) -> np.ndarray:
        return self._height_at(self.ceiling_cells, self.ceiling_y, p)

    def wall_distance(self, p: np.ndarray, wall: Wall) -> np.ndarray:
        """Signed distance in metres, positive on the room side of the wall."""
        return np.asarray(p, dtype=np.float64) @ wall.normal + wall.d

    def encloses(self, cam_positions: np.ndarray, margin_m: float = 0.3, frac: float = 0.9) -> bool:
        """True when the walls are worth trusting as the room boundary: at least `frac` of the camera
        positions are inside them. With fewer than two walls there is no boundary to trust."""
        if len(self.walls) < 2:
            return False
        return bool(self.inside_xz(np.atleast_2d(cam_positions), margin_m).mean() >= frac)

    def inside_xz(self, p: np.ndarray, margin_m: float) -> np.ndarray:
        """True for points not farther than margin_m behind any wall *they face*: a wall only judges
        points whose in-plane position falls within its own extent (plus margin), so an L-shaped room
        or a partition does not condemn the far side of its plane's extension. All True with < 2 walls."""
        p = np.atleast_2d(np.asarray(p, dtype=np.float64))
        if len(self.walls) < 2:
            return np.ones(len(p), dtype=bool)
        ok = np.ones(len(p), dtype=bool)
        for w in self.walls:
            u = p @ w.u
            u0, u1, _, _ = w.extent
            faces = (u >= u0 - margin_m) & (u <= u1 + margin_m)
            ok &= ~faces | (self.wall_distance(p, w) >= -margin_m)
        return ok

    def to_json(self) -> dict:
        return {
            "floor_y": None if self.floor_y is None else float(self.floor_y),
            "ceiling_y": None if self.ceiling_y is None else float(self.ceiling_y),
            "walls": [w.to_json() for w in self.walls],
        }


def _voxel_dedup(pts: np.ndarray, voxel_m: float) -> np.ndarray:
    keys = np.floor(pts / voxel_m).astype(np.int64) + (1 << 20)
    packed = (keys[:, 0] << 42) | (keys[:, 1] << 21) | keys[:, 2]
    _, first = np.unique(packed, return_index=True)
    return pts[np.sort(first)]


def gaussian_points(
    means: np.ndarray, opacities: np.ndarray, min_opacity: float = 0.3, voxel_m: float = 0.03,
    max_points: int = 300_000, seed: int = 0,
) -> np.ndarray:
    """Centres of the solid Gaussians, voxel-deduplicated at voxel_m (so fit_room's area = count x
    voxel_m^2 holds) and capped at max_points by random subsampling. float32 [m, 3]."""
    means = np.asarray(means, dtype=np.float32).reshape(-1, 3)
    opac = np.asarray(opacities, dtype=np.float32).reshape(-1)
    pts = means[opac >= min_opacity]
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    pts = _voxel_dedup(pts.astype(np.float64), voxel_m).astype(np.float32)
    if len(pts) > max_points:
        rng = np.random.default_rng(seed)
        pts = pts[np.sort(rng.choice(len(pts), max_points, replace=False))]
    return pts


def _height_peak(y: np.ndarray, lo: float | None, hi: float | None, bin_m: float, min_count: float, pick: str) -> float | None:
    """A horizontal surface as a *peak* of the y histogram inside (lo, hi): the smoothed count (5 bins)
    must reach min_count and stand at least 3x above the median bin — a slice through the walls of a big
    room also holds square metres of points, but it is background, not a plane. Among qualifying local
    maxima `pick` = "lowest" (floor) or "highest" (ceiling). Returns the refined height or None."""
    if len(y) == 0:
        return None
    edges = np.arange(y.min() - bin_m, y.max() + 2 * bin_m, bin_m)
    if len(edges) < 4:
        return None
    hist, _ = np.histogram(y, bins=edges)
    smooth = np.convolve(hist, np.ones(5), mode="same")
    centres = (edges[:-1] + edges[1:]) / 2
    background = float(np.median(smooth[smooth > 0])) if np.any(smooth > 0) else 0.0
    ok = (smooth >= min_count) & (smooth >= 3.0 * background)
    if lo is not None:
        ok &= centres > lo
    if hi is not None:
        ok &= centres < hi
    left = np.r_[0, smooth[:-1]]
    right = np.r_[smooth[1:], 0]
    peaks = np.nonzero(ok & (smooth >= left) & (smooth >= right))[0]
    if len(peaks) == 0:
        return None
    # ignore side lobes: keep peaks within 40% of the strongest qualifying one
    strong = peaks[smooth[peaks] >= 0.4 * smooth[peaks].max()]
    b = strong.min() if pick == "lowest" else strong.max()
    near = y[np.abs(y - centres[b]) < 2.5 * bin_m]
    return float(np.median(near)) if len(near) else float(centres[b])


def _height_cells(points: np.ndarray, y0: float, band_m: float, bin_m: float, min_pts: int = 30) -> dict:
    """Local surface height per CELL_M cell: the histogram mode of the points within band_m of y0."""
    sel = points[np.abs(points[:, 1] - y0) < band_m]
    cells: dict = {}
    if len(sel) == 0:
        return cells
    ix = np.floor(sel[:, 0] / CELL_M).astype(np.int64)
    iz = np.floor(sel[:, 2] / CELL_M).astype(np.int64)
    order = np.lexsort((iz, ix))
    ix, iz, ys = ix[order], iz[order], sel[order, 1]
    change = np.nonzero((np.diff(ix) != 0) | (np.diff(iz) != 0))[0] + 1
    bounds = np.r_[0, change, len(ys)]
    edges = np.arange(y0 - band_m, y0 + band_m + bin_m, bin_m)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < min_pts:
            continue
        hist, _ = np.histogram(ys[a:b], bins=edges)
        k = int(np.argmax(np.convolve(hist, np.ones(3), mode="same")))
        centre = (edges[k] + edges[k + 1]) / 2
        near = ys[a:b][np.abs(ys[a:b] - centre) < 1.5 * bin_m]
        cells[(int(ix[a]), int(iz[a]))] = float(np.median(near)) if len(near) else float(centre)
    return cells


def _ransac_vertical(points: np.ndarray, inlier_m: float, iters: int, rng) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Best vertical plane (contains the up direction) through random point pairs: the plane's
    normal is the horizontal perpendicular of the pair's XZ offset (p^2 sampling, not p^3)."""
    if len(points) < 2:
        return None
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(points), 2, replace=False)
        dx, dz = points[j, 0] - points[i, 0], points[j, 2] - points[i, 2]
        norm = np.hypot(dx, dz)
        if norm < 0.2:  # pairs too close give unstable normals
            continue
        n = np.array([-dz / norm, 0.0, dx / norm])
        d = float(-n @ points[i])
        dist = np.abs(points @ n + d)
        inl = dist < inlier_m
        count = int(inl.sum())
        if best is None or count > best[0]:
            best = (count, n, d, inl)
    if best is None:
        return None
    count, n, d, inl = best
    # refine on the inliers (least squares via SVD) — but a wall stays vertical: if the refined normal
    # tilts away from horizontal (the inliers were a strip across a table top, say) keep the RANSAC plane
    q = points[inl]
    centroid = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - centroid, full_matrices=False)
    n2 = vt[-1] / np.linalg.norm(vt[-1])
    if abs(n2 @ UP) < np.cos(np.radians(85.0)):
        d2 = float(-n2 @ centroid)
        inl2 = np.abs(points @ n2 + d2) < inlier_m
        if inl2.sum() >= count:
            return n2, d2, inl2
    return n, d, inl


def fit_room(
    points: np.ndarray,
    cam_positions: np.ndarray,
    *,
    min_floor_area_m2: float = 2.0,
    min_wall_area_m2: float = 1.5,
    inlier_m: float = DEFAULT_INLIER_M,
    wall_inlier_m: float = 0.05,
    merge_deg: float = 10.0,
    merge_dist_m: float = 0.3,
    voxel_m: float = 0.03,
    iters: int = 300,
    max_walls: int = 8,
    wall_min_len_m: float = 1.5,
    floor_min_frac: float = 0.03,
    wall_min_frac: float = 0.02,
    cam_side_frac: float = 0.95,
    cam_side_margin_m: float = 0.3,
    ransac_points: int = 200_000,
    seed: int = 0,
) -> Room:
    """Floor = lowest strong peak of the height histogram below the cameras, ceiling = highest strong
    peak above them (each with a local height grid); walls = vertical planes by area, at least
    wall_min_len_m long along the wall, near-coplanar ones merged, at most max_walls (more means the
    capture is not one room: the smallest are dropped and a line is logged). Area = inliers x
    voxel_m^2 (the cloud is voxel-deduplicated at voxel_m)."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(points, dtype=np.float64)
    cams = np.atleast_2d(np.asarray(cam_positions, dtype=np.float64))
    area_per_pt = voxel_m * voxel_m
    if len(pts) == 0:
        return Room(None, None, [])

    # --- floor / ceiling ---
    # dense clouds: a floor is at least min_floor_area_m2 of cells; sparse ones (few Gaussians): 3 % of the points
    min_count = min(min_floor_area_m2 / area_per_pt, max(50.0, floor_min_frac * len(pts)))
    cam_min, cam_max = float(cams[:, 1].min()), float(cams[:, 1].max())
    floor_y = _height_peak(pts[:, 1], None, cam_min - 0.3, inlier_m, min_count, "lowest")
    ceiling_y = _height_peak(pts[:, 1], cam_max + 0.3, None, inlier_m, min_count, "highest")
    floor_cells = _height_cells(pts, floor_y, 0.4, inlier_m) if floor_y is not None else None
    ceiling_cells = _height_cells(pts, ceiling_y, 0.4, inlier_m) if ceiling_y is not None else None
    room0 = Room(floor_y, ceiling_y, [], floor_cells, ceiling_cells)
    keep = np.ones(len(pts), dtype=bool)
    if floor_y is not None:
        keep &= np.abs(pts[:, 1] - room0.floor_at(pts)) > 0.1
    if ceiling_y is not None:
        keep &= np.abs(pts[:, 1] - room0.ceiling_at(pts)) > 0.1
    remaining = pts[keep]

    # --- walls: RANSAC on a subsample, inliers and extent from the full cloud ---
    raw: list[tuple[np.ndarray, float, np.ndarray]] = []
    rejected = 0
    while len(remaining) >= 3 and len(raw) < max_walls + 4 and rejected < 8:
        sub = remaining if len(remaining) <= ransac_points else remaining[rng.choice(len(remaining), ransac_points, replace=False)]
        fit = _ransac_vertical(sub, wall_inlier_m, iters, rng)
        if fit is None:
            break
        n, d, _ = fit
        inl = np.abs(remaining @ n + d) < wall_inlier_m
        if inl.sum() < min(min_wall_area_m2 / area_per_pt, max(50.0, wall_min_frac * len(pts))):
            break
        q = remaining[inl]
        remaining = remaining[~inl]
        along = q @ np.array([-n[2], 0.0, n[0]])
        if np.percentile(along, 98) - np.percentile(along, 2) < wall_min_len_m:
            rejected += 1  # a planar strip (cabinet side, door leaf), not a wall; keep searching
            continue
        # a room wall has the whole camera path on one side; a row of desks, a partition or a
        # window plane through the middle of an office has cameras on both sides (lab run 11-28:
        # six such "walls" put every camera outside and the harmony filter dropped the objects)
        side = cams @ n + d
        if side.mean() < 0:
            side = -side
        if (side > -cam_side_margin_m).mean() < cam_side_frac:
            rejected += 1
            continue
        raw.append((n, d, q))
    # merge near-coplanar planes
    merged: list[tuple[np.ndarray, float, np.ndarray]] = []
    cos_merge = np.cos(np.radians(merge_deg))
    for n, d, q in sorted(raw, key=lambda t: -len(t[2])):
        for i, (mn, md, mq) in enumerate(merged):
            if abs(n @ mn) < cos_merge:
                continue
            # orient both planes the same way before comparing offsets (opposite walls share |d|)
            dd = d if n @ mn > 0 else -d
            if abs(dd - md) < merge_dist_m:
                merged[i] = (mn, md, np.concatenate([mq, q]))
                break
        else:
            merged.append((n, d, q))
    if len(merged) > max_walls:
        log.info("structure: %d vertical planes, keeping the %d largest (not a single room?)", len(merged), max_walls)
        merged = sorted(merged, key=lambda t: -len(t[2]))[:max_walls]
    walls: list[Wall] = []
    centre = cams.mean(axis=0)
    for wid, (n, d, q) in enumerate(merged, start=1):
        n = n.copy()
        n[1] = 0.0
        n /= np.linalg.norm(n)
        d = float(-n @ q.mean(axis=0))
        if centre @ n + d < 0:  # make the normal point towards the cameras (into the room)
            n, d = -n, -d
        u = np.array([-n[2], 0.0, n[0]])
        proj_u = q @ u
        y0, y1 = float(q[:, 1].min()), float(q[:, 1].max())
        # the floor / ceiling bands were cut out before the wall search: a wall that reaches them still does
        mid = q.mean(axis=0)[None]
        if floor_y is not None and y0 - float(room0.floor_at(mid)[0]) < 0.25:
            y0 = min(y0, float(room0.floor_at(mid)[0]))
        if ceiling_y is not None and float(room0.ceiling_at(mid)[0]) - y1 < 0.25:
            y1 = max(y1, float(room0.ceiling_at(mid)[0]))
        walls.append(Wall(wid, n, d, u, (float(proj_u.min()), float(proj_u.max()), y0, y1)))
    return Room(floor_y, ceiling_y, walls, floor_cells, ceiling_cells)
