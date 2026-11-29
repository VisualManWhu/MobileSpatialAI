"""Reconstruction profiles."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]  # <repo>/server/recon3d/config.py -> <repo>


@dataclass(frozen=True)
class Profile:
    name: str
    max_image_side: int
    iterations: int
    max_gaussians: int
    sh_degree: int
    # Depth loss is opt-in (0 = off): on three real captures, including one with raw-depth confidence,
    # it changed the floater score by < 0.002 and PSNR by < 0.1 dB while costing +40% training time
    # (docs/acceptance/phase1.md section 5). The confidence maps act through init_points instead.
    depth_lambda: float = 0.0
    # Pose refinement is opt-in (0 = off): on the office capture it lost 2.2 dB PSNR, removed fewer floaters
    # and cost +50% time (docs/acceptance/phase1.md section 5).
    pose_lr: float = 0.0
    # Scene bounds (recon/bounds.py): a Gaussian survives only within far_m of the nearest camera position
    # and inside the camera bounding box grown by bbox_margin_m. Far depth is noise and Gaussians that
    # drift out of the room are floaters. 0 disables a criterion. Applied to the initial cloud, at every
    # densification step and once more at the end of training.
    far_m: float = 5.0
    bbox_margin_m: float = 5.0
    # Depth-cloud support (recon/bounds.py): a Gaussian farther than support_far_m from every camera must lie
    # within support_dist_m of a point of the confidence-filtered depth init cloud, or it goes. Far from the
    # cameras that cloud is the only evidence of geometry; on the far_m = 5 -> 3 experiment the floaters
    # just moved into the 2-3 m band (docs/acceptance/phase1.md section 5), so a hard radius cannot fix
    # them. Applied with the other bounds criteria. 0 in either value disables it. The lookup is a voxel
    # hash with cell = support_dist_m, so up to 2 * sqrt(3) * support_dist_m counts as supported.
    support_far_m: float = 2.0
    support_dist_m: float = 0.3
    # Floater pruning (recon/contrib.py, recon/outliers.py), opt-in (0 = off). Contribution pruning renders
    # every training view at half resolution and removes Gaussians visible (> contrib_view_px blended pixels
    # at half resolution) in fewer than contrib_min_views views, or whose total contribution is below
    # contrib_min_px; it runs at iterations // 2, 3 * iterations // 4 and once after training (both
    # thresholds 0 disables it). The kNN statistical outlier filter (k = 8) then removes isolated Gaussian
    # centres beyond mean + sor_sigma * std (0 disables). Evidence: on two real captures contribution
    # pruning cost 1.3 to 4 dB PSNR at every threshold tried (docs/acceptance/phase1.md section 5);
    # the old opt-in values were contrib_min_views=3, contrib_min_px=0.5.
    contrib_min_views: int = 0
    contrib_min_px: float = 0.0
    # A Gaussian counts as visible in a view when its blended weight there exceeds this many
    # half-resolution pixels (the per-view threshold behind contrib_min_views).
    contrib_view_px: float = 1.0
    # SOR is off: its effect was never isolated in the A/B (docs/acceptance/phase1.md section 5);
    # the old opt-in value was 3.0.
    sor_sigma: float = 0.0
    # Regularisers added to the loss every step (trainer.reg_loss): opacity_reg * mean(opacity) pushes
    # unneeded Gaussians towards transparency so they get pruned; scale_reg * mean(scale) discourages
    # huge blobs. 0 disables each. Measured together with MCMC (see strategy below).
    opacity_reg: float = 0.01
    scale_reg: float = 0.01
    # Densification strategy: "default" (gsplat DefaultStrategy: clone/split/prune plus our cap and opacity
    # reset) or "mcmc" (gsplat MCMCStrategy: relocates dead Gaussians and grows up to max_gaussians).
    # MCMC: contribution-pruning passes during relocation (step < refine_stop_iter) lower opacity so relocation
    # can reuse those Gaussians; passes at or after refine_stop_iter remove, as with "default".
    # Evidence: MCMC + the regularisers above, on two real captures, outdoor 9f6d PSNR 18.71 -> 19.10 dB and
    # floater score 0.375 -> 0.116, indoor 5cba 23.59 -> 24.30 dB and opaque floaters 57.6k -> 16.2k
    # (docs/acceptance/phase1.md section 5).
    strategy: str = "mcmc"
    # MCMC position noise scale (gsplat MCMCStrategy noise_lr; the noise is noise_lr * current means lr, so it
    # already decays 100x over training with the means schedule). gsplat's default is 5e5. Evidence
    # (docs/acceptance/phase1.md section 5, conclusion 10): 5e4 and 1e4 both cut the opaque Gaussians > 0.3 m
    # from the depth cloud (indoor 4.1k -> 2.6k -> 1.3k, outdoor 10.5k -> 4.6k -> 1.5k) and 1e4 is the only
    # setting whose outdoor off-trajectory renders lose the metre-sized near-camera blob; it costs outdoor
    # training-view PSNR -0.44 dB (indoor -0.06), the same kind of trade as the mono prior.
    mcmc_noise_lr: float = 1e4
    # Gaussians whose largest axis exceeds max_scale_m are removed with the bounds culling (0 = off): one
    # metre-sized primitive parked just off the trajectory covers a whole off-trajectory view and the
    # centre-based floater statistics never see it. Opt-in: at 0.5 m with noise 5e4 the blob simply
    # re-formed in another off-trajectory frame (conclusion 10), so it treats the symptom only.
    max_scale_m: float = 0.0
    # Per-frame affine colour correction (recon/appearance.py), opt-in (appearance_lr = 0 turns it off):
    # each training frame learns rgb' = A rgb + b (A = I, b = 0 at start) applied to the render before
    # the photometric loss, so AE/AWB drift between frames is not fitted with semi-transparent blobs.
    # Dropped at export. appearance_reg * mean(||A - I||^2 + ||b||^2) pins the gauge so the exported
    # colours stay those of an average frame.
    appearance_lr: float = 0.0
    appearance_reg: float = 1e-2
    # Monocular depth prior (recon/mono_depth.py), opt-in (mono_lambda = 0 turns it off): Depth Anything V2
    # Small is run once on every frame before training, and every step adds w * (1 - Pearson(1 / rendered
    # depth, predicted disparity)) over mono_patch x mono_patch tiles of pixels with rendered alpha > 0.5,
    # with w decaying linearly from mono_lambda to mono_lambda_end over training. ARCore depth stays in the
    # initial cloud only (where it is proven useful); the network is steadiest on the textureless walls
    # and floors where motion stereo has nothing to triangulate. Evidence (docs/acceptance/phase1.md section
    # 5, conclusion 9): opaque Gaussians > 0.3 m from the depth cloud indoor 5.7k -> 4.1k, outdoor 15.2k ->
    # 10.5k (near-camera band 27% -> 13%), off-trajectory renders visibly cleaner outdoors; PSNR -0.36 /
    # -0.03 dB; +9 s inference and ~+20% training time (the depth render every step).
    mono_lambda: float = 0.1
    mono_lambda_end: float = 0.01
    mono_patch: int = 64
    # Object recognition v3 (objects/pipeline.py): SAM 3 and the VLM run in the vision sidecar
    # (server/vision); the SAM 3 weights are a local file (gated on Hugging Face), the VLM is
    # downloaded. Keyframe count and embedding steps bound the per-job cost.
    objects_sam3_checkpoint: str = os.environ.get("RECON3D_SAM3_CKPT", str(REPO_ROOT / "checkpoints" / "sam3" / "3c879f3" / "sam3.pt"))
    objects_vlm: str = "Qwen/Qwen3-VL-4B-Instruct"
    objects_vlm_4bit: bool = True
    objects_keyframes: int = 80
    objects_embed_steps: int = 1500


PROFILES: dict[str, Profile] = {
    "laptop": Profile("laptop", 960, 15000, 1_500_000, 1),
    "server": Profile(
        "server", 1600, 30000, 4_000_000, 3,
        # 0.01 was tuned on the laptop (960 px, 1.5 M cap). At 1600 px the per-pixel image gradient is 2.8x
        # weaker, and in a three-room flat (11-29, 756 frames, 64 m) the regulariser's constant pull beat it:
        # solid Gaussians (opacity > 0.5) at step 4000 were 21 k with 0.01, 58 k with 0.003, 93 k with 0.001,
        # 184 k with 0 (docs/acceptance/phase1.md section 5, conclusion 11); 0.01 faded the scene until TrainingCollapsed.
        opacity_reg=0.001,
        objects_vlm="Qwen/Qwen3-VL-8B-Instruct",
        objects_vlm_4bit=False,
        objects_keyframes=200,
        objects_embed_steps=3000,
    ),
}
