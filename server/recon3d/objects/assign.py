"""Structure assignment (spec 2026-11-28 §3.6): object ids come from the 3D instances and are written
first; floor, ceiling, walls and door / window openings then claim the Gaussians still at 0 by
distance to their plane. An id already set is never overwritten (a desk top stays the desk's)."""
from __future__ import annotations

import numpy as np

from recon3d.objects.structure import Room

PLANE_BAND_M = 0.05
OPENING_BAND_M = 0.15


def assign_structure(
    positions: np.ndarray, room: Room, ids: np.ndarray, first_id: int, openings: list[tuple[int, object]],
    plane_band_m: float = PLANE_BAND_M, normals: np.ndarray | None = None, normal_cos: float = 0.7,
) -> tuple[np.ndarray, list[int]]:
    """Fills Gaussians still at 0: door / window openings first (within OPENING_BAND_M of their wall
    plane and inside their bbox), then floor, ceiling and each wall (within PLANE_BAND_M, inside the
    extent). Returns the ids and the structure ids created in order [floor?, ceiling?, walls...];
    openings keep the ids they were given.

    normals (optional [N,3], zero = unknown): a Gaussian with a known normal joins a plane only if
    |cos(normal, plane normal)| >= normal_cos, so a wide band does not swallow furniture standing on it."""
    out = np.array(ids, dtype=np.uint16, copy=True)
    p = np.asarray(positions, dtype=np.float64)
    free = out == 0
    created: list[int] = []
    next_id = first_id

    for oid, box in openings:  # anything with bbox_min / bbox_max (cluster.Instance)
        inside = np.all((p >= box.bbox_min) & (p <= box.bbox_max), axis=1)
        near = np.zeros(len(p), dtype=bool)
        for wall in room.walls:
            near |= np.abs(room.wall_distance(p, wall)) < OPENING_BAND_M
        take = free & inside & near
        out[take] = oid
        free &= ~take

    up = np.array([0.0, 1.0, 0.0])

    def facing(n_plane: np.ndarray) -> np.ndarray:
        if normals is None:
            return np.ones(len(p), dtype=bool)
        known = np.abs(normals).sum(1) > 0
        return ~known | (np.abs(normals @ n_plane) >= normal_cos)

    if room.floor_y is not None:
        take = free & (np.abs(p[:, 1] - room.floor_at(p)) < plane_band_m) & facing(up)
        out[take] = next_id
        free &= ~take
        created.append(next_id)
        next_id += 1
    if room.ceiling_y is not None:
        take = free & (np.abs(p[:, 1] - room.ceiling_at(p)) < plane_band_m) & facing(up)
        out[take] = next_id
        free &= ~take
        created.append(next_id)
        next_id += 1
    for wall in room.walls:
        u = p @ wall.u
        u0, u1, y0, y1 = wall.extent
        take = (free & (np.abs(room.wall_distance(p, wall)) < plane_band_m) & (u >= u0) & (u <= u1)
                & (p[:, 1] >= y0) & (p[:, 1] <= y1) & facing(np.asarray(wall.normal, dtype=np.float64)))
        out[take] = next_id
        free &= ~take
        created.append(next_id)
        next_id += 1
    return out, created
