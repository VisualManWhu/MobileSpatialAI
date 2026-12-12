"""3D Gaussian Splatting trainer on gsplat.

Parameter init and learning rates follow gsplat ``examples/simple_trainer.py``.
CUDA OOM is deliberately not caught here; the caller decides how to degrade.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from recon3d.config import Profile
from recon3d.recon.bounds import SceneBounds
from recon3d.recon.dataset import TrainingSet
from recon3d.recon.init_points import init_points
from recon3d.recon.mono_depth import pearson_patch_loss, predict_disparity
from recon3d.recon.appearance import AffineColor
from recon3d.recon.pose_opt import PoseRefine

log = logging.getLogger(__name__)

SH_C0 = 0.28209479177387814
PROGRESS_EVERY = 100
SH_DEGREE_INTERVAL = 1000
SSIM_LAMBDA = 0.2
PACKED = True  # packed projection: lower memory; the strategy must be told
RESET_EVERY = 3000  # opacity reset period (upstream default)
# Collapse guard: from COLLAPSE_CHECK_FROM on, a scene whose most solid Gaussian is below
# COLLAPSE_MAX_OPACITY has faded (healthy runs keep thousands above 0.9 from step ~500). Seen with
# ARCore poses on a close-range capture (lab server, fast mode 11-23): max opacity 0.13 by step
# 8000, every Gaussian inflated to metre size and the rasteriser's tile table OOMed at 45 GB.
COLLAPSE_CHECK_FROM = 2000
COLLAPSE_MAX_OPACITY = 0.3
POSE_REG = 1e-2  # weight of the per-camera pose-correction penalty
DEPTH_HUBER_DELTA = 0.1  # metres; ARCore depth noise is 5-20 cm (Profile.depth_huber_delta overrides)
DISK_FLATNESS = 0.2  # normal-seeded Gaussians: thickness along the normal relative to the disk radius


@dataclass
class Splats:
    """Trained Gaussians (raw, pre-activation parameters).

    means [N,3]; scales [N,3] log; quats [N,4] wxyz (unnormalized); opacities [N] logit;
    sh0 [N,1,3]; shN [N,K,3] with K = (sh_degree+1)^2 - 1.
    """

    means: torch.Tensor
    scales: torch.Tensor
    quats: torch.Tensor
    opacities: torch.Tensor
    sh0: torch.Tensor
    shN: torch.Tensor

    @property
    def sh_degree(self) -> int:
        return int(round(math.sqrt(self.shN.shape[1] + 1))) - 1


def _rasterize(params, viewmats, Ks, W, H, sh_degree, render_mode: str = "RGB"):
    from gsplat import rasterization

    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    return rasterization(
        means=params["means"],
        quats=params["quats"],
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]),
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=W,
        height=H,
        sh_degree=sh_degree,
        packed=PACKED,
        render_mode=render_mode,
    )


@torch.no_grad()
def render(splats: Splats, ts: TrainingSet) -> torch.Tensor:
    """Render every camera of ts. Returns [N,H,W,3] in 0..1 on the splats' device."""
    dev = splats.means.device
    H, W = ts.images.shape[1:3]
    params = {
        "means": splats.means, "quats": splats.quats, "scales": splats.scales,
        "opacities": splats.opacities, "sh0": splats.sh0, "shN": splats.shN,
    }
    viewmats = torch.linalg.inv(ts.c2w.to(dev))
    Ks = ts.K.to(dev)
    out = []
    for i in range(len(viewmats)):
        img, _, _ = _rasterize(params, viewmats[i : i + 1], Ks[i : i + 1], W, H, splats.sh_degree)
        out.append(img[0].clamp(0.0, 1.0))
    return torch.stack(out)


def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()


def ssim(a: torch.Tensor, b: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Mean SSIM of [B,3,H,W] images in 0..1 (11x11 Gaussian window, 'same' padding)."""
    c1, c2 = 0.01**2, 0.03**2
    pad = window.shape[-1] // 2
    mu_a = F.conv2d(a, window, padding=pad, groups=3)
    mu_b = F.conv2d(b, window, padding=pad, groups=3)
    s_aa = F.conv2d(a * a, window, padding=pad, groups=3) - mu_a**2
    s_bb = F.conv2d(b * b, window, padding=pad, groups=3) - mu_b**2
    s_ab = F.conv2d(a * b, window, padding=pad, groups=3) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * s_ab + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (s_aa + s_bb + c2)
    return (num / den).mean()


def depth_loss(
    rendered: torch.Tensor, target: torch.Tensor, conf: torch.Tensor, delta: float = DEPTH_HUBER_DELTA
) -> torch.Tensor | None:
    """Huber(|pooled(rendered) - target|, delta) weighted by conf, mean over conf>0.

    rendered [1,H,W] expected depth is average-pooled down to the depth map's [dh,dw].
    None if H % dh or W % dw != 0, or if no cell has conf > 0.
    """
    H, W = rendered.shape[-2:]
    dh, dw = target.shape
    if H % dh or W % dw:
        return None
    n = (conf > 0).sum()
    if n == 0:
        return None
    pooled = F.avg_pool2d(rendered[None], kernel_size=(H // dh, W // dw))[0, 0]
    h = F.huber_loss(pooled, target, reduction="none", delta=delta)
    return (conf * h).sum() / n


def _depth_view(ts: TrainingSet, i: int) -> torch.Tensor | None:
    """c2w of frame i's depth map when it differs from c2w[i] (raw depth paired with its own pose)."""
    dc2w = ts.depth_c2w[i] if i < len(ts.depth_c2w) else None
    if dc2w is None:
        return None
    if torch.allclose(dc2w.detach().cpu(), ts.c2w[i].detach().cpu(), atol=1e-6):
        return None
    return dc2w


def _depth_K(ts: TrainingSet, i: int, H: int, W: int) -> torch.Tensor:
    """[3,3] intrinsics of frame i's depth map: depth_K[i] or K[i] scaled to the depth size."""
    dK = ts.depth_K[i] if ts.depth_K is not None else None
    if dK is not None:
        return dK
    dh, dw = ts.depths[i].shape[-2:]
    S = torch.tensor([[dw / W, 0.0, 0.0], [0.0, dh / H, 0.0], [0.0, 0.0, 1.0]],
                     dtype=ts.K.dtype, device=ts.K.device)
    return S @ ts.K[i]


def _depth_loss_usable(ts: TrainingSet, i: int, H: int, W: int) -> bool:
    """Whether frame i's depth map can be compared with a depth render.

    With its own depth pose (depth_c2w[i] differs from c2w[i]) the depth is rendered
    directly at the depth map's size with the depth intrinsics, so only depth + confidence
    are needed. Otherwise the colour render is average-pooled to the depth grid, which
    assumes the depth map spans exactly the image field of view: no depth_K given, or
    depth_K[i] equals K[i] scaled by (dw/W, dh/H) (focal lengths within 1 % relative,
    principal point within 0.5 depth pixels), and the sizes must divide evenly.
    """
    depth = ts.depths[i]
    conf = ts.confs[i] if i < len(ts.confs) else None
    if depth is None or conf is None:
        return False
    if _depth_view(ts, i) is not None:
        return True
    dh, dw = depth.shape[-2:]
    if H % dh or W % dw:
        return False
    dK = ts.depth_K[i] if ts.depth_K is not None else None
    if dK is None:
        return True
    dK = dK.detach().cpu().double()
    K = ts.K[i].detach().cpu().double()
    sx, sy = dw / W, dh / H
    fx, fy, cx, cy = float(K[0, 0]) * sx, float(K[1, 1]) * sy, float(K[0, 2]) * sx, float(K[1, 2]) * sy
    return (
        abs(float(dK[0, 0]) - fx) <= 0.01 * abs(fx)
        and abs(float(dK[1, 1]) - fy) <= 0.01 * abs(fy)
        and abs(float(dK[0, 2]) - cx) <= 0.5
        and abs(float(dK[1, 2]) - cy) <= 0.5
    )


def visible_mask(info: dict, n: int) -> torch.Tensor:
    """Bool [n]: which Gaussians the rendered camera(s) see, from gsplat's rasterization info.

    Packed projection (our PACKED=True) lists only the projected Gaussians: radii [nnz] or
    [nnz, 2] with their indices in gaussian_ids. Unpacked (gaussian_ids None) radii are [C, N] or
    [C, N, 2]; a Gaussian is visible when any camera gave it a positive radius.
    """
    radii = info["radii"]
    if radii.shape[-1] == 2 and radii.dim() >= 2:
        radii = radii.amax(dim=-1)
    ids = info.get("gaussian_ids")
    if ids is not None:
        mask = torch.zeros(n, dtype=torch.bool, device=radii.device)
        mask[ids[radii > 0]] = True
        return mask
    return (radii > 0).any(dim=0)


def contributing_mask(params) -> torch.Tensor:
    """Bool [N]: which Gaussians the image loss just pulled on, i.e. whose opacity got a gradient from
    its backward pass. Call after that backward and before the optimizer step.

    gsplat's projection radii (visible_mask) say "inside the frustum"; a Gaussian of the next room,
    in the frustum but behind a wall, has a radius and no gradient. Those are the ones the regulariser
    must not touch (see reg_loss).
    """
    g = params["opacities"].grad
    if g is None:
        return torch.zeros(len(params["opacities"]), dtype=torch.bool, device=params["opacities"].device)
    return g != 0


def reg_loss(params, opacity_reg: float, scale_reg: float, visible: torch.Tensor | None = None) -> torch.Tensor:
    """Opacity and scale regularisers: opacity_reg * mean(sigmoid(opacity logits)) + scale_reg * mean(exp(log scales)).

    With visible (bool [N]), the means run over those Gaussians only. The image loss only pulls on
    the Gaussians the current frame actually blends, so a regulariser over the rest is unopposed;
    with Adam that always-on pull wins however small its weight. Two collapses, same mechanism:
    along a 140 m walk a Gaussian is in view ~3 % of the frames and every opacity sank below 0.15 by
    step 1500 (lab server 11-20, fixed by restricting to the frustum); in a three-room flat (11-29,
    756 frames) the next room's Gaussians are inside the frustum yet behind a wall, got only the
    regulariser, died, and MCMC relocation split the solid ones to replace them until nothing was
    above 0.3 (fixed by restricting to contributing_mask). 0 when nothing is in the mask.
    """
    total = torch.zeros((), device=params["opacities"].device)
    if visible is not None:
        if not bool(visible.any()):
            return total
        params = {"opacities": params["opacities"][visible], "scales": params["scales"][visible]}
    if opacity_reg:
        total = total + opacity_reg * torch.sigmoid(params["opacities"]).mean()
    if scale_reg:
        total = total + scale_reg * torch.exp(params["scales"]).mean()
    return total


def _log_pose_stats(pose: PoseRefine | None) -> None:
    if pose is None:
        return
    d = pose.delta.detach()
    rot = torch.rad2deg(d[:, :3].norm(dim=1))
    trans = d[:, 3:].norm(dim=1) * 100.0
    log.info(
        "位姿修正：旋转中位数 %.3f° / 最大 %.3f°，平移中位数 %.2f cm / 最大 %.2f cm",
        float(rot.median()), float(rot.max()), float(trans.median()), float(trans.max()),
    )


def _knn_mean_sq_dist(xyz: np.ndarray, k: int = 3) -> np.ndarray:
    """Mean squared distance to the k nearest other points, [M] (CPU KD-tree; O(M log M) memory-light)."""
    from scipy.spatial import cKDTree

    k_eff = min(k, len(xyz) - 1)
    if k_eff < 1:
        return np.full(len(xyz), 1e-4, np.float32)
    d, _ = cKDTree(xyz).query(xyz, k=k_eff + 1, workers=-1)
    return (d[:, 1:] ** 2).mean(axis=1).astype(np.float32)


# Upper bound on the scene scale that feeds the means lr and the MCMC position noise. gsplat's
# constants (1.6e-4 * scale, noise_lr * lr) were tuned for normalised scenes of a few units; a
# 140 m walk (lab server, 11-20) gave 84 m, i.e. 27x a room's step sizes, and the noise threw
# low-opacity Gaussians tens of metres per step until some blew up to NaN. Geometry along a long
# trajectory is still room-sized locally, so the step sizes should not grow with its length.
SCENE_SCALE_MAX_M = 10.0


def _scene_scale(c2w: torch.Tensor) -> float:
    centers = c2w[:, :3, 3]
    return min(float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1, SCENE_SCALE_MAX_M)


def _init_params(
    ts: TrainingSet,
    profile: Profile,
    device: str,
    bounds: SceneBounds | None = None,
    cloud: tuple[np.ndarray, np.ndarray] | None = None,
    normals: np.ndarray | None = None,
) -> torch.nn.ParameterDict:
    """cloud: (xyz, rgb) from init_points(ts), when the caller already computed it (for the bounds).

    normals: optional [M,3] unit normals of the cloud (zero = unknown). Points with a normal start as flat
    disks in the surface plane (thickness DISK_FLATNESS of the radius) instead of random-rotation spheres.
    """
    xyz, rgb = cloud if cloud is not None else init_points(ts)
    if bounds is not None and bounds.enabled:
        keep = bounds.keep_np(xyz)
        if 0 < keep.sum() < len(xyz):
            log.info("初始点云裁掉场景范围外的 %d/%d 个点", len(xyz) - int(keep.sum()), len(xyz))
            xyz, rgb = xyz[keep], rgb[keep]
            normals = normals[keep] if normals is not None else None
    if len(xyz) > profile.max_gaussians:
        idx = np.random.default_rng(0).choice(len(xyz), profile.max_gaussians, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
        normals = normals[idx] if normals is not None else None
    means = torch.from_numpy(xyz).to(device)
    rgb_t = torch.from_numpy(rgb).to(device)
    n = len(means)
    dist2 = torch.from_numpy(_knn_mean_sq_dist(xyz)).to(device).clamp_min(1e-7)
    scales = torch.log(torch.sqrt(dist2))[:, None].repeat(1, 3)
    quats = torch.rand(n, 4, device=device, generator=torch.Generator(device).manual_seed(0))
    if normals is not None:
        from recon3d.recon.lidar_init import normal_quats

        has_n = torch.from_numpy(np.abs(normals).sum(1) > 0).to(device)
        quats[has_n] = torch.from_numpy(normal_quats(normals)).to(device)[has_n]
        scales[has_n, 2] += math.log(DISK_FLATNESS)
    opacities = torch.logit(torch.full((n,), 0.1, device=device))
    K = (profile.sh_degree + 1) ** 2 - 1
    sh0 = ((rgb_t - 0.5) / SH_C0)[:, None, :]
    shN = torch.zeros(n, K, 3, device=device)
    return torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means),
            "scales": torch.nn.Parameter(scales),
            "quats": torch.nn.Parameter(quats),
            "opacities": torch.nn.Parameter(opacities),
            "sh0": torch.nn.Parameter(sh0),
            "shN": torch.nn.Parameter(shN),
        }
    )


@torch.no_grad()
def _enforce_cap(params, optimizers, state, max_gaussians: int) -> None:
    """Prune lowest-opacity Gaussians if a densify step overshot max_gaussians."""
    from gsplat.strategy.ops import remove

    n = len(params["means"])
    if n <= max_gaussians:
        return
    order = torch.argsort(params["opacities"].flatten())
    mask = torch.zeros(n, dtype=torch.bool, device=order.device)
    mask[order[: n - max_gaussians]] = True
    remove(params=params, optimizers=optimizers, state=state, mask=mask)


@torch.no_grad()
def _remove_masked(params, optimizers, state, mask: torch.Tensor, keep: bool) -> tuple[int, Splats | None]:
    """Remove the masked Gaussians; returns (n_removed, removed Gaussians on the CPU if keep else None).

    Never empties the set: a mask that selects nothing or everything removes nothing. The slice is
    taken before removal and only when keep, so passes without a dump copy nothing.
    """
    from gsplat.strategy.ops import remove

    n = int(mask.sum())
    if n == 0 or n == len(mask):
        return 0, None
    removed = _slice(params, mask) if keep else None
    remove(params=params, optimizers=optimizers, state=state, mask=mask)
    return n, removed


@torch.no_grad()
def _cull_outside(params, optimizers, state, bounds: SceneBounds | None) -> int:
    """Remove Gaussians outside the scene bounds; returns how many went. Never empties the set."""
    if bounds is None or not bounds.enabled:
        return 0
    n, _ = _remove_masked(params, optimizers, state, ~bounds.keep(params["means"]), keep=False)
    return n


@torch.no_grad()
def _cull_nonfinite(params, optimizers, state) -> int:
    """Remove Gaussians with a NaN/inf in any parameter; returns the count.

    One blown-up Gaussian is enough to break the strategy: MCMC's relocation samples live
    Gaussians by opacity with torch.multinomial, and a NaN weight is a CUDA device-side assert that
    poisons the whole process. Checked every step, before the strategy runs.
    """
    bad = torch.zeros(len(params["means"]), dtype=torch.bool, device=params["means"].device)
    for v in params.values():
        bad |= ~torch.isfinite(v.reshape(len(bad), -1)).all(dim=1)
    if not bad.any():
        return 0
    n, _ = _remove_masked(params, optimizers, state, bad, keep=False)
    return n


class TrainingCollapsed(RuntimeError):
    """The scene faded (no Gaussian above COLLAPSE_MAX_OPACITY): the photometric fit lost against
    whatever lowers opacity (poses too loose for the images, or an unopposed regulariser), and
    carrying on only grows transparent blobs until the GPU runs out of memory."""

    def __init__(self, step: int, max_opacity: float):
        super().__init__(f"scene collapsed at step {step}: max opacity {max_opacity:.3f} < {COLLAPSE_MAX_OPACITY}")
        self.step = step
        self.max_opacity = max_opacity


@torch.no_grad()
def check_collapse(params, step: int) -> None:
    """Raise TrainingCollapsed when, from COLLAPSE_CHECK_FROM on, no Gaussian is solid any more."""
    if step < COLLAPSE_CHECK_FROM:
        return
    max_opacity = float(torch.sigmoid(params["opacities"].detach()).max())
    if max_opacity < COLLAPSE_MAX_OPACITY:
        raise TrainingCollapsed(step, max_opacity)


def _cull_huge(params, optimizers, state, max_scale_m: float) -> int:
    """Remove Gaussians whose largest axis (exp(log scale)) exceeds max_scale_m; 0 disables. Returns the count.

    A single Gaussian that grew to cover a whole off-trajectory view is a floater the centre-based
    statistics never count; real geometry at the training resolution never needs a metre-sized primitive.
    """
    if max_scale_m <= 0:
        return 0
    huge = torch.exp(params["scales"]).max(dim=1).values > max_scale_m
    if not huge.any():
        return 0
    n, _ = _remove_masked(params, optimizers, state, huge, keep=False)
    return n


def _slice(params, mask: torch.Tensor) -> Splats:
    """The masked Gaussians as a detached Splats on the CPU (masked indexing already copies)."""
    return Splats(**{k: params[k][mask].detach().cpu() for k in Splats.__dataclass_fields__})


def _cat_splats(parts: list[Splats]) -> Splats:
    return Splats(**{k: torch.cat([getattr(p, k) for p in parts]) for k in Splats.__dataclass_fields__})


def _contrib_pass_allowed(step: int, last_reset_step: int | None, min_gap: int = 500) -> bool:
    """Whether a contribution pass may run at step: not within min_gap steps after an opacity reset.

    Right after a reset every opacity is low, so contributions are too and a pass would gut the scene.
    """
    return last_reset_step is None or not (0 < step - last_reset_step < min_gap)


@torch.no_grad()
def _prune_contrib(
    params, optimizers, state, viewmats, Ks, W: int, H: int, profile: Profile,
    relocatable: bool = False, keep: bool = True,
) -> tuple[int, Splats | None, tuple[int, int, int]]:
    """Remove Gaussians seen in too few views or contributing too little (recon/contrib.py).

    Returns (n_marked, marked Gaussians on the CPU or None, (only_views, only_total, both)): the
    marked count split by which rule failed (view count only, total contribution only, both).
    The slice is taken only when keep. Never empties the set (all counts 0 then). With relocatable
    (MCMC while relocation still runs) the marked Gaussians are not removed but get opacity 1e-4
    so MCMC relocates them; the slice is taken before that, so it shows what was marked.
    """
    from recon3d.recon.contrib import compute_contrib, prune_mask

    total, nviews = compute_contrib(params, viewmats, Ks, W, H, downscale=2, min_px=profile.contrib_view_px)
    mask = prune_mask(total, nviews, profile.contrib_min_views, profile.contrib_min_px)
    n = int(mask.sum())
    if n == 0 or n == len(mask):
        return 0, None, (0, 0, 0)
    few_views = nviews < profile.contrib_min_views
    low_total = total < profile.contrib_min_px
    split = (
        int((few_views & ~low_total).sum()),
        int((~few_views & low_total).sum()),
        int((few_views & low_total).sum()),
    )
    if relocatable:
        removed = _slice(params, mask) if keep else None
        params["opacities"].data[mask] = torch.logit(torch.tensor(1e-4)).item()
        return n, removed, split
    n, removed = _remove_masked(params, optimizers, state, mask, keep)
    return n, removed, split


@torch.no_grad()
def _prune_sor(params, optimizers, state, sigma: float, keep: bool = True) -> tuple[int, Splats | None]:
    """Remove statistical outliers among the Gaussian centres (k = 8). Never empties the set."""
    from recon3d.recon.outliers import sor_mask

    out = sor_mask(params["means"].detach().cpu().numpy(), k=8, sigma=sigma)
    mask = torch.from_numpy(out).to(params["means"].device)
    return _remove_masked(params, optimizers, state, mask, keep)


CARVE_EVERY = 1000  # steps between free-space carving passes (plus one after training)


@torch.no_grad()
def _carve(params, optimizers, state, carver, relocatable: bool) -> int:
    """Free-space carving pass (recon/carve.py). With relocatable (MCMC while relocation runs) the floaters
    get opacity 1e-4 so MCMC reuses them; afterwards they are removed. Returns how many were marked."""
    mask = carver.floater_mask(params["means"].detach())
    n = int(mask.sum())
    if n == 0 or n == len(mask):
        return 0
    if relocatable:
        params["opacities"].data[mask] = torch.logit(torch.tensor(1e-4)).item()
        return n
    n, _ = _remove_masked(params, optimizers, state, mask, keep=False)
    return n


def train(
    ts: TrainingSet,
    profile: Profile,
    on_progress: Callable[[float], None],
    device: str = "cuda",
    pruned_out: Path | None = None,
) -> Splats:
    """Optimize Gaussians on ts. Calls on_progress(i/iterations) every 100 steps (and at the end).

    With pruned_out, every Gaussian removed by contribution pruning or the outlier filter
    (not bounds culling) is written there as a PLY once training ends (nothing written if none).
    """
    if profile.strategy not in ("default", "mcmc"):
        raise ValueError(f"未知的训练策略：{profile.strategy}")
    from gsplat import DefaultStrategy, MCMCStrategy
    from gsplat.strategy import ops

    mcmc = profile.strategy == "mcmc"
    iters = profile.iterations
    # The image stack stays on the CPU (a real capture is GBs of float32); one frame is
    # copied to the GPU per step. Not pinned: pinning multi-GB host buffers is unreliable
    # under WSL and the per-step copy is ~1 ms.
    images = ts.images.cpu()
    viewmats = torch.linalg.inv(ts.c2w.to(device))
    Ks = ts.K.to(device)
    n_img, H, W = images.shape[:3]
    scene_scale = _scene_scale(ts.c2w.to(device))
    # The depth init cloud doubles as the support set for the bounds (see recon/bounds.py).
    normals = None
    if profile.init_consistency_m > 0 or profile.init_normals:
        from recon3d.recon.lidar_init import lidar_init_points

        xyz0, rgb0, nrm0, st = lidar_init_points(ts, consistency_m=profile.init_consistency_m)
        cloud = (xyz0, rgb0)
        normals = nrm0 if profile.init_normals else None
        log.info(
            "LiDAR 初始点云：%d 个深度样本，跨帧不一致丢弃 %d，体素融合后 %d 点（%d 个有法向）",
            st["samples"], st["inconsistent_dropped"], st["points"], st["with_normal"],
        )
    else:
        cloud = init_points(ts)
    bounds = SceneBounds.from_c2w(
        ts.c2w, profile.far_m, profile.bbox_margin_m,
        support_xyz=cloud[0], support_far_m=profile.support_far_m, support_dist_m=profile.support_dist_m,
    )
    culled = 0
    huge_culled = 0
    nonfinite_culled = 0
    use_contrib = profile.contrib_min_views > 0 or profile.contrib_min_px > 0
    contrib_steps = {iters // 2, 3 * iters // 4} if use_contrib else set()
    pruned: list[Splats] = []
    last_reset_step: int | None = None  # most recent manual opacity reset (default strategy only)

    def _contrib(at_step: int) -> None:
        if not _contrib_pass_allowed(at_step, last_reset_step):
            log.info("贡献度剪枝跳过（步 %d）：距上次不透明度重置仅 %d 步", at_step, at_step - last_reset_step)
            return
        # Renders use the uncorrected viewmats (PoseRefine deltas ignored; pose_lr is 0 by default).
        # MCMC: a pass before refine_stop_iter only lowers opacity so relocation can reuse those
        # Gaussians (none with the current schedule: the first pass is at iters // 2 == refine_stop_iter).
        relocatable = mcmc and at_step < strategy.refine_stop_iter
        # Relocated Gaussians stay in the model, so they are not part of the pruned dump.
        keep = pruned_out is not None and not relocatable
        n, removed, (only_views, only_total, both) = _prune_contrib(
            params, optimizers, rm_state, viewmats, Ks, W, H, profile, relocatable, keep
        )
        if removed is not None:
            pruned.append(removed)
        log.info(
            "贡献度剪枝（步 %d）：移除 %d 个高斯（<%d 个视角可见或贡献<%.1f px），剩余 %d"
            "；其中仅因视角数 %d、仅因贡献 %d、两者 %d" + ("（MCMC：压低不透明度）" if relocatable else ""),
            at_step, n, profile.contrib_min_views, profile.contrib_min_px, len(params["means"]),
            only_views, only_total, both,
        )

    # Monocular disparity for every frame (CPU, float16), predicted before the Gaussians take the GPU.
    mono = predict_disparity(images, device) if profile.mono_lambda > 0 else None
    params = _init_params(ts, profile, device, bounds, cloud, normals)
    carver = None
    carved = 0
    if profile.carve_margin_m > 0:
        from recon3d.recon.carve import Carver

        carver = Carver(ts, cloud[0], profile.carve_frames, profile.carve_margin_m, profile.carve_dist_m,
                        profile.carve_min_votes, device)
    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20,
    }
    optimizers = {
        k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
        for k, lr in lrs.items()
    }
    means_sched = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=0.01 ** (1.0 / iters)
    )
    if mcmc:
        # cap_max bounds the count, so _enforce_cap is not needed; MCMC has no opacity reset.
        strategy = MCMCStrategy(
            cap_max=profile.max_gaussians,
            noise_lr=profile.mcmc_noise_lr,
            refine_start_iter=min(500, iters // 10),
            refine_stop_iter=iters // 2,
            refine_every=100,
            min_opacity=0.005,
        )
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state()
        # ops.remove slices every tensor in state, but MCMC's only entry ("binoms") is a lookup
        # table, not per-Gaussian; MCMC keeps no per-Gaussian running state, so removals get none.
        rm_state: dict = {}
    else:
        strategy = DefaultStrategy(
            refine_start_iter=min(500, iters // 10),
            refine_stop_iter=iters // 2,
            reset_every=RESET_EVERY,
            refine_every=100,
        )
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state(scene_scale=scene_scale)
        rm_state = state
    window = _gaussian_window(device=device)
    gen = torch.Generator().manual_seed(0)
    t_start = time.monotonic()
    use_depth = profile.depth_lambda > 0
    # Motion-blur photometric weights and sensor normals for the normal-consistency term (LiDAR options).
    photo_w = None
    if profile.blur_weight_rel > 0:
        from recon3d.recon.lidar_losses import blur_weights, frame_sharpness

        photo_w = blur_weights(frame_sharpness(images), profile.blur_weight_rel)
        log.info("运动模糊降权：%d/%d 帧权重 < 1，%d 帧 < 0.5（阈值 %.2f × 中位清晰度）",
                 int((photo_w < 1).sum()), n_img, int((photo_w < 0.5).sum()), profile.blur_weight_rel)
    sensor_normals: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    normal_used = 0
    # Pose refinement starts with densification, once the initial cloud has settled.
    pose: PoseRefine | None = None
    pose_opt = None
    # Per-frame affine colour correction (opt-in), learned from step 0.
    color: AffineColor | None = None
    color_opt = None
    if profile.appearance_lr > 0:
        color = AffineColor(n_img, device)
        color_opt = torch.optim.Adam(color.parameters(), lr=profile.appearance_lr)
    # Depth usability is decided once per frame; per-step cost is a list lookup.
    has_depth = [ts.depths[i] is not None for i in range(n_img)]
    if profile.depth_render_native:
        # Every depth frame gets its own expected-depth render at the depth map's size (depth K = image K
        # scaled to the depth grid), so the image no longer has to be an integer multiple of the depth map.
        depth_ok = [use_depth and ts.depths[i] is not None and i < len(ts.confs) and ts.confs[i] is not None
                    for i in range(n_img)]
    else:
        depth_ok = [use_depth and _depth_loss_usable(ts, i, H, W) for i in range(n_img)]
    # Frames whose depth was captured from its own pose get a second, depth-only render
    # from that pose at the depth map's size (viewmat + K per frame, None = pooled path).
    depth_vms = [None] * n_img
    depth_Ks = [None] * n_img
    for i in range(n_img):
        if not depth_ok[i]:
            continue
        dv = _depth_view(ts, i)
        if dv is None and profile.depth_render_native:
            dv = ts.c2w[i]
        if dv is not None:
            depth_vms[i] = torch.linalg.inv(dv.to(device))[None]
            depth_Ks[i] = _depth_K(ts, i, H, W).to(device)[None]
    n_depth_view = sum(v is not None for v in depth_vms)
    depth_used = [False] * n_img
    mono_used = 0
    warned_skip = False

    def _warn_skip(i: int, reason: str) -> None:
        nonlocal warned_skip
        if not warned_skip:
            log.warning("深度约束跳过：帧 %d %s（之后同类情况不再提示）", i, reason)
            warned_skip = True

    if use_depth:
        for i in range(n_img):
            if has_depth[i] and not depth_ok[i]:
                _warn_skip(i, "的深度图与图像不对齐或尺寸不整除")
                break

    for step in range(iters):
        if pose is None and profile.pose_lr > 0 and step >= strategy.refine_start_iter:
            pose = PoseRefine(n_img, device)
            pose_opt = torch.optim.Adam(pose.parameters(), lr=profile.pose_lr)
        i = int(torch.randint(n_img, (1,), generator=gen))
        sh_deg = min(step // SH_DEGREE_INTERVAL, profile.sh_degree)
        vm = viewmats[i : i + 1]
        idx = torch.tensor([i], device=device)
        if pose is not None:
            vm = pose(vm, idx)
        need_ed = mono is not None or (depth_ok[i] and depth_vms[i] is None)
        render_mode = "RGB+ED" if need_ed else "RGB"
        out, alphas, info = _rasterize(params, vm, Ks[i : i + 1], W, H, sh_deg, render_mode)
        img = out[..., :3]
        if color is not None:
            img = color(img, idx)
        gt = images[i : i + 1].to(device, non_blocking=True)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        l1 = (img - gt).abs().mean()
        ssim_v = ssim(img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), window)
        loss = (1.0 - SSIM_LAMBDA) * l1 + SSIM_LAMBDA * (1.0 - ssim_v)
        if photo_w is not None:
            loss = loss * float(photo_w[i])
        if depth_ok[i]:
            if depth_vms[i] is not None:
                dvm = depth_vms[i]
                if pose is not None:
                    # The per-camera correction is a trajectory error; apply it to the depth view too.
                    dvm = pose(dvm, idx)
                dh, dw = ts.depths[i].shape[-2:]
                pred = _rasterize(params, dvm, depth_Ks[i], dw, dh, 0, "ED")[0][..., 0]
            else:
                pred = out[..., 3]
            dl = depth_loss(pred, ts.depths[i].to(device), ts.confs[i].to(device), profile.depth_huber_delta)
            if dl is not None:
                loss = loss + profile.depth_lambda * dl
                depth_used[i] = True
            else:
                _warn_skip(i, "没有可用的深度像素（置信度全为 0）")
            if profile.normal_lambda > 0:
                from recon3d.recon.lidar_losses import depth_normals_t, normal_loss

                dh, dw = ts.depths[i].shape[-2:]
                dK = _depth_K(ts, i, H, W).to(device).float()
                if i not in sensor_normals:
                    sensor_normals[i] = depth_normals_t(ts.depths[i].to(device).float(), dK)
                if depth_vms[i] is None:
                    pooled = F.avg_pool2d(pred[None], kernel_size=(H // dh, W // dw))[0, 0]
                else:
                    pooled = pred if pred.dim() == 2 else pred[0]
                nl = normal_loss(pooled, *sensor_normals[i], ts.confs[i].to(device), dK)
                if nl is not None:
                    loss = loss + profile.normal_lambda * nl
                    normal_used += 1
        if pose is not None:
            loss = loss + POSE_REG * pose.reg()
        if color is not None and profile.appearance_reg:
            loss = loss + profile.appearance_reg * color.reg()
        if mono is not None:
            mmask = alphas[0, ..., 0] > 0.5
            if profile.mono_where_no_depth and ts.depths[i] is not None and ts.confs[i] is not None:
                # Metric depth supervises where it is valid; the relative prior only fills the gaps.
                dvalid = (ts.confs[i].to(device) > 0).float()
                dh, dw = dvalid.shape
                up = F.interpolate(dvalid[None, None], size=(H, W), mode="nearest")[0, 0] > 0.5
                mmask = mmask & ~up
            ml = pearson_patch_loss(out[0, ..., 3], mono[i].to(device), mmask, profile.mono_patch)
            if ml is not None:
                w = profile.mono_lambda + (profile.mono_lambda_end - profile.mono_lambda) * step / max(1, iters - 1)
                loss = loss + w * ml
                mono_used += 1
        loss.backward()
        if profile.opacity_reg or profile.scale_reg:
            # Second, cheap backward: the regularisers pull only on the Gaussians the image loss just
            # pulled on (see contributing_mask), never on frustum-visible but occluded ones.
            reg_loss(params, profile.opacity_reg, profile.scale_reg, contributing_mask(params)).backward()
        if pose_opt is not None:
            pose_opt.step()
            pose_opt.zero_grad(set_to_none=True)
        if color_opt is not None:
            color_opt.step()
            color_opt.zero_grad(set_to_none=True)
        # Same order as upstream simple_trainer: optimizer step first, then the
        # strategy (grow/prune) on the updated params.
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_sched.step()
        nonfinite_culled += _cull_nonfinite(params, optimizers, rm_state)
        # The strategy keeps running at the cap so pruning continues. Default strategy: growth
        # past the cap is trimmed (lowest opacity first) by _enforce_cap below; MCMC caps itself.
        if mcmc:
            strategy.step_post_backward(params, optimizers, state, step, info, lr=means_sched.get_last_lr()[0])
        else:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=PACKED)
        # Floaters that densified or drifted out of the room go at the strategy's cadence.
        if step > 0 and step % strategy.refine_every == 0:
            culled += _cull_outside(params, optimizers, rm_state, bounds)
            huge_culled += _cull_huge(params, optimizers, rm_state, profile.max_scale_m)
            check_collapse(params, step)
        if step in contrib_steps:
            _contrib(step)
        if carver is not None and step > 0 and step % CARVE_EVERY == 0:
            carved += _carve(params, optimizers, rm_state, carver, relocatable=mcmc and step < strategy.refine_stop_iter)
        if not mcmc:
            _enforce_cap(params, optimizers, state, profile.max_gaussians)
            # gsplat 1.5.3 never resets opacity (`step % reset_every == 0 & step > 0` is
            # always False by operator precedence), so do the strategy's reset here.
            if 0 < step < strategy.refine_stop_iter and step % strategy.reset_every == 0:
                ops.reset_opa(params=params, optimizers=optimizers, state=state, value=strategy.prune_opa * 2.0)
                last_reset_step = step
        if (step + 1) % PROGRESS_EVERY == 0 or step + 1 == iters:
            on_progress((step + 1) / iters)

    if use_depth:
        log.info(
            "深度约束用于 %d/%d 个有深度的帧（其中 %d 帧按深度自身位姿单独渲染）",
            sum(depth_used), sum(has_depth), n_depth_view,
        )
    if profile.normal_lambda > 0:
        log.info("法向一致性约束：%d/%d 步（权重 %.3f）", normal_used, iters, profile.normal_lambda)
    if mono is not None:
        log.info("单目深度约束：%d/%d 步有可用图块（权重 %.3f → %.3f，%d px 图块）", mono_used, iters, profile.mono_lambda, profile.mono_lambda_end, profile.mono_patch)
    if use_contrib:
        _contrib(iters)
    if carver is not None:
        carved += _carve(params, optimizers, rm_state, carver, relocatable=False)
        log.info(
            "自由空间剔除（深度前方 > %.2f m、≥%d 个视角、距深度点云 > %.2f m，%d 帧深度）：共处理 %d 个高斯",
            profile.carve_margin_m, profile.carve_min_votes, profile.carve_dist_m, len(carver.frames), carved,
        )
    culled += _cull_outside(params, optimizers, rm_state, bounds)
    huge_culled += _cull_huge(params, optimizers, rm_state, profile.max_scale_m)
    if profile.max_scale_m > 0:
        log.info("超大高斯裁剪（最长轴 > %.2f m）：训练中共移除 %d 个", profile.max_scale_m, huge_culled)
    if nonfinite_culled:
        log.warning("参数出现 NaN/inf 的高斯：训练中共移除 %d 个（场景尺度 %.1f m）", nonfinite_culled, scene_scale)
    if profile.sor_sigma > 0:
        n, removed = _prune_sor(params, optimizers, rm_state, profile.sor_sigma, keep=pruned_out is not None)
        if removed is not None:
            pruned.append(removed)
        log.info("离群点滤波（k=8，%.1fσ）：移除 %d 个高斯，剩余 %d", profile.sor_sigma, n, len(params["means"]))
    if pruned_out is not None and pruned:
        from recon3d.recon.export_splat import export_ply

        export_ply(_cat_splats(pruned), pruned_out)
        log.info("被剪高斯已写入 %s（%d 个）", pruned_out, sum(len(p.means) for p in pruned))
    if bounds.enabled:
        log.info(
            "场景范围裁剪（距最近相机 ≤ %.1f m，相机包围盒外扩 %.1f m，距相机 > %.1f m 处需距深度点云 ≤ %.2f m）"
            "：训练中共移除 %d 个高斯，剩余 %d",
            profile.far_m, profile.bbox_margin_m, bounds.support_far_m, bounds.support_dist_m,
            culled, len(params["means"]),
        )
    log.info("训练耗时 %.1f s（%d 步）", time.monotonic() - t_start, iters)
    _log_pose_stats(pose)
    if color is not None:
        st = color.stats()
        log.info(
            "逐帧颜色校正：增益偏离单位阵 ||A-I|| 中位数 %.3f / 最大 %.3f，偏置 ||b|| 中位数 %.3f / 最大 %.3f（导出时丢弃）",
            st["gain_med"], st["gain_max"], st["off_med"], st["off_max"],
        )
    return Splats(**{k: v.detach() for k, v in params.items()})
