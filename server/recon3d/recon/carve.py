"""Free-space carving with metric depth (LiDAR captures).

A depth sample says the ray from the camera to it is empty. A Gaussian centre that projects into a depth
map with a valid sample and lies more than ``margin`` in front of it sits in space the sensor looked
through. One such view can be a pose or edge error; a floater is in front in several views and in front
in most of the views that see it at all. Views where the centre is behind the measured surface are
occlusions and do not count either way; pixels without valid depth (glass, beyond range, low confidence)
give no vote, so geometry only the camera saw is never carved.
"""
from __future__ import annotations

import numpy as np
import torch

from recon3d.recon.bounds import _KEY_BITS, _KEY_OFF, _voxel_keys
from recon3d.recon.dataset import TrainingSet
from recon3d.recon.init_points import CONF_MIN


def cloud_keys(xyz: np.ndarray, cell: float) -> torch.Tensor:
    """Sorted unique voxel keys of a point cloud (for near_cloud)."""
    return torch.unique(_voxel_keys(torch.as_tensor(np.asarray(xyz, np.float32)), cell))


@torch.no_grad()
def near_cloud(pts: torch.Tensor, keys: torch.Tensor, cell: float) -> torch.Tensor:
    """True where the point's voxel or one of its 26 neighbours holds a cloud point (<= 2*sqrt(3)*cell)."""
    keys = keys.to(pts.device)
    base = torch.floor(pts / cell).long() + _KEY_OFF
    hit = torch.zeros(len(pts), dtype=torch.bool, device=pts.device)
    top = (1 << _KEY_BITS) - 1
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                ijk = (base + torch.tensor([dx, dy, dz], device=pts.device)).clamp(0, top)
                k = (ijk[:, 0] << (2 * _KEY_BITS)) | (ijk[:, 1] << _KEY_BITS) | ijk[:, 2]
                pos = torch.searchsorted(keys, k).clamp_max(len(keys) - 1)
                hit |= keys[pos] == k
    return hit


class Carver:
    """Holds the depth maps of a frame subset on the device and votes on Gaussian centres."""

    def __init__(self, ts: TrainingSet, cloud_xyz: np.ndarray, n_frames: int, margin_m: float,
                 dist_m: float, min_votes: int, device: str):
        H, W = ts.images.shape[1:3]
        cand = [i for i in range(len(ts.depths)) if ts.depths[i] is not None and ts.confs[i] is not None]
        if n_frames > 0 and len(cand) > n_frames:
            cand = [cand[int(k)] for k in np.linspace(0, len(cand) - 1, n_frames).round()]
        self.frames = cand
        self.margin = margin_m
        self.min_votes = min_votes
        self.device = device
        self.depth, self.w2c, self.K = [], [], []
        for i in cand:
            d = ts.depths[i].to(device).float()
            c = ts.confs[i].to(device).float()
            self.depth.append(torch.where(c >= CONF_MIN, d, torch.zeros_like(d)))
            dc2w = ts.depth_c2w[i] if i < len(ts.depth_c2w) and ts.depth_c2w[i] is not None else ts.c2w[i]
            self.w2c.append(torch.linalg.inv(dc2w.to(device).float()))
            dK = ts.depth_K[i] if ts.depth_K is not None and ts.depth_K[i] is not None else None
            if dK is None:
                dh, dw = d.shape
                S = torch.diag(torch.tensor([dw / W, dh / H, 1.0]))
                dK = S @ ts.K[i].cpu().float()
            self.K.append(dK.to(device).float())
        # Cell of half the distance: the 27-cell lookup then accepts points up to ~1.7 * dist_m away.
        self.cell = dist_m / 2.0
        self.keys = cloud_keys(cloud_xyz, self.cell).to(device) if dist_m > 0 and len(cloud_xyz) else None

    @torch.no_grad()
    def votes(self, means: torch.Tensor, chunk: int = 1 << 21) -> tuple[torch.Tensor, torch.Tensor]:
        """(front [N], seen [N]) int counts: views with the centre > margin in front of the depth, and views
        where it is in front or on the surface (within margin)."""
        n = len(means)
        front = torch.zeros(n, dtype=torch.int32, device=means.device)
        seen = torch.zeros(n, dtype=torch.int32, device=means.device)
        for s in range(0, n, chunk):
            p = means[s : s + chunk].float()
            ph = torch.cat([p, torch.ones(len(p), 1, device=p.device)], 1)
            f = front[s : s + chunk]
            sn = seen[s : s + chunk]
            for d, w2c, K in zip(self.depth, self.w2c, self.K):
                q = ph @ w2c[:3].T
                z = q[:, 2]
                ok = z > 0.05
                u = torch.round(K[0, 0] * q[:, 0] / z.clamp_min(1e-6) + K[0, 2]).long()
                v = torch.round(K[1, 1] * q[:, 1] / z.clamp_min(1e-6) + K[1, 2]).long()
                h, w = d.shape
                ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
                dz = torch.zeros_like(z)
                dz[ok] = d[v[ok], u[ok]]
                ok &= dz > 0
                is_front = ok & (z < dz - self.margin)
                is_near = ok & ((z - dz).abs() <= self.margin)
                f += is_front.int()
                sn += (is_front | is_near).int()
        return front, seen

    @torch.no_grad()
    def floater_mask(self, means: torch.Tensor) -> torch.Tensor:
        front, seen = self.votes(means)
        mask = (front >= self.min_votes) & (2 * front >= seen)
        if self.keys is not None and bool(mask.any()):
            idx = torch.nonzero(mask).flatten()
            mask[idx[near_cloud(means[idx].float(), self.keys, self.cell)]] = False
        return mask
