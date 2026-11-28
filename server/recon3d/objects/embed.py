"""Per-Gaussian instance embedding (spec 2026-11-28 §3.3).

A 16-d vector per Gaussian, rendered like a colour with gsplat (alpha blending, geometry frozen) and
trained with an in-frame contrastive loss against the SAM 3 keyframe masks: pixels of one mask pull
towards the mask's mean, mask means push apart to at least PUSH_MARGIN, and a 3D smoothness term ties
each Gaussian to its near neighbours. No cross-frame mask correspondence is needed: the same chair is
covered by one mask in every frame, so its Gaussians converge to one point in feature space.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

import numpy as np
import torch

log = logging.getLogger(__name__)

EMBED_DIM = 16
PUSH_MARGIN = 1.0
PIX_PER_MASK = 256
BG_PIX = 512
KNN_K = 8
KNN_MAX_M = 0.05
REG_3D = 0.1
SMOOTH_SAMPLE = 20_000
ALPHA_MIN = 0.5
DEFAULT_STEPS = 3000
DEFAULT_LR = 5e-3


def contrastive_loss(feat_px: torch.Tensor, group: torch.Tensor, margin: float = PUSH_MARGIN) -> tuple[torch.Tensor, torch.Tensor]:
    """(pull, push) over sampled pixel features [P, D] with integer group ids [P] (0 = background,
    which counts as a group of its own). pull = mean squared distance to the group mean; push = mean
    over group pairs of max(0, margin - ||mu_i - mu_j||)^2. Zero tensors when there is nothing to compare."""
    zero = feat_px.sum() * 0.0
    if feat_px.numel() == 0:
        return zero, zero
    ids = torch.unique(group)
    mus = []
    pull_terms = []
    for g in ids:
        sel = feat_px[group == g]
        mu = sel.mean(dim=0)
        mus.append(mu)
        pull_terms.append(((sel - mu) ** 2).sum(dim=1).mean())
    pull = torch.stack(pull_terms).mean()
    if len(mus) < 2:
        return pull, zero
    M = torch.stack(mus)
    d = torch.cdist(M, M)
    iu = torch.triu_indices(len(M), len(M), offset=1, device=M.device)
    push = (torch.clamp(margin - d[iu[0], iu[1]], min=0.0) ** 2).mean()
    return pull, push


def sample_pixels(
    labels: np.ndarray, alpha: np.ndarray, rng: np.random.Generator, pix_per_mask: int = PIX_PER_MASK, bg_pix: int = BG_PIX
) -> tuple[np.ndarray, np.ndarray]:
    """Flat pixel indices and their group ids: up to pix_per_mask opaque (alpha > ALPHA_MIN) pixels per
    mask id and up to bg_pix opaque background pixels (group 0). Without replacement."""
    lab = labels.reshape(-1)
    opaque = alpha.reshape(-1) > ALPHA_MIN
    idx_out: list[np.ndarray] = []
    grp_out: list[np.ndarray] = []
    for g in np.unique(lab):
        cand = np.nonzero((lab == g) & opaque)[0]
        want = bg_pix if g == 0 else pix_per_mask
        if len(cand) == 0 or want <= 0:
            continue
        take = cand if len(cand) <= want else rng.choice(cand, want, replace=False)
        idx_out.append(take)
        grp_out.append(np.full(len(take), int(g), np.int64))
    if not idx_out:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(idx_out), np.concatenate(grp_out)


def knn_graph(means: np.ndarray, k: int = KNN_K, max_m: float = KNN_MAX_M) -> tuple[np.ndarray, np.ndarray]:
    """Directed edges (src, dst) int64 to each point's k nearest neighbours within max_m (cKDTree)."""
    from scipy.spatial import cKDTree

    pts = np.asarray(means, dtype=np.float32)
    if len(pts) < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    kk = min(k + 1, len(pts))
    dist, nb = cKDTree(pts).query(pts, k=kk, distance_upper_bound=max_m)
    dist, nb = dist[:, 1:], nb[:, 1:]  # drop self
    src = np.repeat(np.arange(len(pts), dtype=np.int64), nb.shape[1])
    dst = nb.reshape(-1).astype(np.int64)
    ok = np.isfinite(dist.reshape(-1)) & (dst < len(pts))
    return src[ok], dst[ok]


def smooth_loss(feat: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_sample: int, gen: torch.Generator) -> torch.Tensor:
    """Mean squared feature difference over a random sample of n_sample edges."""
    if len(src) == 0:
        return feat.sum() * 0.0
    if len(src) > n_sample:
        pick = torch.randint(len(src), (n_sample,), generator=gen).to(src.device)
        src, dst = src[pick], dst[pick]
    return ((feat[src] - feat[dst]) ** 2).sum(dim=1).mean()


def render_features(splats, feat: torch.Tensor, viewmat: torch.Tensor, K: torch.Tensor, w: int, h: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Alpha-blended features [h, w, D] and alpha [h, w] for one camera (viewmat [1,4,4], K [1,3,3])."""
    from gsplat import rasterization

    out, alpha, _ = rasterization(
        means=splats.means,
        quats=splats.quats,
        scales=torch.exp(splats.scales),
        opacities=torch.sigmoid(splats.opacities),
        colors=feat,
        viewmats=viewmat,
        Ks=K,
        width=w,
        height=h,
        sh_degree=None,
        packed=True,
        render_mode="RGB",
    )
    return out[0], alpha[0, ..., 0]


def scaled_K(K: torch.Tensor, sx: float, sy: float) -> torch.Tensor:
    """Intrinsics for an image scaled by (sx, sy) (pixel-centre convention kept)."""
    K2 = K.clone()
    K2[..., 0, :] *= sx
    K2[..., 1, :] *= sy
    return K2


def train_embedding(
    splats,
    keyframes: list,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    *,
    steps: int = DEFAULT_STEPS,
    lr: float = DEFAULT_LR,
    dim: int = EMBED_DIM,
    device: str = "cuda",
    seed: int = 0,
    on_progress: Callable[[float], None] | None = None,
) -> torch.Tensor:
    """Returns feat [N, dim] (detached, on device). keyframes[i] pairs with viewmats[i] / Ks[i] (full-image
    intrinsics; rendering happens at the label-map resolution)."""
    t0 = time.monotonic()
    N = len(splats.means)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    feat = torch.nn.Parameter(torch.randn(N, dim, generator=gen).to(device) * 0.1)
    opt = torch.optim.Adam([feat], lr=lr)
    src_np, dst_np = knn_graph(splats.means.detach().cpu().numpy())
    src = torch.from_numpy(src_np).to(device)
    dst = torch.from_numpy(dst_np).to(device)
    usable = [i for i, kf in enumerate(keyframes) if kf.labels.any()]
    if not usable:
        log.warning("embedding: no keyframe has a mask; features stay random")
        return feat.detach()
    viewmats = viewmats.to(device)
    Ks = Ks.to(device)
    for step in range(steps):
        i = usable[int(torch.randint(len(usable), (1,), generator=gen))]
        kf = keyframes[i]
        lh, lw = kf.labels.shape
        K_small = scaled_K(Ks[i : i + 1], lw / kf.size[1], lh / kf.size[0])
        fimg, alpha = render_features(splats, feat, viewmats[i : i + 1], K_small, lw, lh)
        idx_np, grp_np = sample_pixels(kf.labels, alpha.detach().cpu().numpy(), rng)
        if len(idx_np) == 0:
            continue
        idx = torch.from_numpy(idx_np).to(device)
        grp = torch.from_numpy(grp_np).to(device)
        px = fimg.reshape(-1, dim)[idx]
        pull, push = contrastive_loss(px, grp)
        loss = pull + push + REG_3D * smooth_loss(feat, src, dst, SMOOTH_SAMPLE, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if on_progress is not None and ((step + 1) % 50 == 0 or step + 1 == steps):
            on_progress((step + 1) / steps)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") and torch.cuda.is_available() else math.nan
    log.info("embedding: %d steps on %d keyframes, %d Gaussians, %.1f s, peak %.2f GB", steps, len(usable), N, time.monotonic() - t0, peak)
    return feat.detach()
