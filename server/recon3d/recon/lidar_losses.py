"""Extra training terms for metric-depth (LiDAR) captures: motion-blur frame weights and a normal-consistency loss.

* Motion blur: a hand-held capture has frames smeared by fast rotation (the 12-05 office has several).
  Fitting them pulls the Gaussians towards a blurred scene. Each frame's sharpness is the variance of the
  Laplacian of its grey image; frames below `rel` x the running median of their neighbours get a photometric
  weight that falls linearly to 0 (their LiDAR depth, which motion does not blur, keeps full weight).
* Normal consistency: normals of the rendered depth (average-pooled to the depth grid, as the depth loss
  compares it) should match the normals of the sensor depth on smooth surfaces: 1 - |cos| over cells where
  both are valid, weighted by the sensor confidence. Depth alone pins the surface position; the normal term
  also flattens walls and tabletops whose rendered depth is right on average but rippled.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

BLUR_WINDOW = 21  # frames in the running median of blur_weights
EDGE_REL = 0.05  # central-difference depth jump (relative) above which a normal is not used


def frame_sharpness(images: torch.Tensor, max_side: int = 480) -> np.ndarray:
    """[N] variance of the Laplacian of each frame's grey image (downscaled so the longest side is max_side)."""
    lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])[None, None]
    out = np.empty(len(images), np.float64)
    for i in range(len(images)):
        g = images[i].float().mean(-1)[None, None]
        h, w = g.shape[-2:]
        s = max_side / max(h, w)
        if s < 1:
            g = F.interpolate(g, scale_factor=s, mode="area")
        out[i] = float(F.conv2d(g, lap).var())
    return out


def blur_weights(sharpness: np.ndarray, rel: float, window: int = BLUR_WINDOW) -> np.ndarray:
    """Photometric weight per frame: 1 at or above rel x the running median sharpness of the neighbouring
    `window` frames, falling linearly to 0 at 0. The running median, not the global one: Laplacian variance
    depends on the content (a white wall scores low however sharp), and consecutive frames see the same
    content, so a frame well below its neighbours is blurred."""
    from scipy.ndimage import median_filter

    s = np.asarray(sharpness, np.float64)
    thr = rel * median_filter(s, size=max(1, window), mode="nearest")
    return np.where(thr > 0, np.clip(s / np.maximum(thr, 1e-12), 0.0, 1.0), 1.0)


def depth_normals_t(d: torch.Tensor, K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Camera-frame unit normals [h,w,3] of a depth map [h,w] (metres, 0 = invalid) and a validity mask [h,w].

    Central differences of the back-projected points; invalid at the border, next to invalid depth and at
    depth jumps above EDGE_REL. Oriented towards the camera. Differentiable in d."""
    h, w = d.shape
    v, u = torch.meshgrid(torch.arange(h, device=d.device, dtype=d.dtype), torch.arange(w, device=d.device, dtype=d.dtype), indexing="ij")
    P = torch.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], dim=-1)
    du = P[1:-1, 2:] - P[1:-1, :-2]
    dv = P[2:, 1:-1] - P[:-2, 1:-1]
    n = torch.cross(du, dv, dim=-1)
    norm = n.norm(dim=-1)
    dc = d[1:-1, 1:-1]
    nb = torch.stack([d[1:-1, 2:], d[1:-1, :-2], d[2:, 1:-1], d[:-2, 1:-1]])
    ok = (nb > 0).all(0) & (dc > 0) & ((nb - dc).abs().amax(0) <= EDGE_REL * dc) & (norm > 1e-12)
    n = n / norm.clamp_min(1e-12)[..., None]
    sign = torch.where((n * P[1:-1, 1:-1]).sum(-1, keepdim=True) > 0, -1.0, 1.0)
    n = n * sign
    full = torch.zeros(h, w, 3, device=d.device, dtype=d.dtype)
    full[1:-1, 1:-1] = n
    valid = torch.zeros(h, w, dtype=torch.bool, device=d.device)
    valid[1:-1, 1:-1] = ok
    return full, valid


def normal_loss(pooled_render: torch.Tensor, target_n: torch.Tensor, target_valid: torch.Tensor,
                conf: torch.Tensor, K: torch.Tensor) -> torch.Tensor | None:
    """Confidence-weighted mean of 1 - |cos(n_render, n_sensor)| over cells valid in both; None if none."""
    n_r, ok_r = depth_normals_t(pooled_render, K)
    m = target_valid & ok_r & (conf > 0)
    if not bool(m.any()):
        return None
    cos = (n_r[m] * target_n[m]).sum(-1).abs()
    w = conf[m]
    return ((1.0 - cos) * w).sum() / w.sum().clamp_min(1e-9)
