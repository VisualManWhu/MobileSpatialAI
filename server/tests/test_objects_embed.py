"""Per-Gaussian instance embedding (spec 2026-11-28 §3.3): losses and sampling on the CPU, the
training loop with gsplat rendering on the GPU."""
import numpy as np
import pytest
import torch

from recon3d.objects import embed
from recon3d.objects.embed import EMBED_DIM, PUSH_MARGIN, contrastive_loss, knn_graph, sample_pixels, smooth_loss


def test_contrastive_loss_rewards_tight_separated_groups():
    a = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    b = torch.tensor([[-1.0, 0.0], [-1.0, 0.0]])
    feat = torch.cat([a, b])
    group = torch.tensor([1, 1, 1, 2, 2])
    pull, push = contrastive_loss(feat, group, margin=PUSH_MARGIN)
    assert pull.item() == pytest.approx(0.0) and push.item() == pytest.approx(0.0)  # 2 m apart > margin
    same = torch.zeros(5, 2)
    pull, push = contrastive_loss(same, group, margin=PUSH_MARGIN)
    assert pull.item() == pytest.approx(0.0) and push.item() == pytest.approx(PUSH_MARGIN**2)


def test_contrastive_loss_handles_a_single_group_and_background():
    feat = torch.randn(10, 4)
    group = torch.zeros(10, dtype=torch.long)  # background only
    pull, push = contrastive_loss(feat, group)
    assert torch.isfinite(pull) and push.item() == 0.0
    group[:5] = 3  # one mask + background: the background is a group too, so push applies
    pull, push = contrastive_loss(torch.zeros(10, 4), group)
    assert push.item() == pytest.approx(PUSH_MARGIN**2)


def test_fifty_adam_steps_separate_three_groups_from_random_init():
    torch.manual_seed(0)
    group = torch.repeat_interleave(torch.tensor([1, 2, 3]), 40)
    feat = torch.nn.Parameter(0.1 * torch.randn(120, EMBED_DIM))
    opt = torch.optim.Adam([feat], lr=0.05)
    for _ in range(50):
        pull, push = contrastive_loss(feat, group)
        opt.zero_grad()
        (pull + push).backward()
        opt.step()
    with torch.no_grad():
        mus = torch.stack([feat[group == g].mean(0) for g in (1, 2, 3)])
        stds = torch.stack([feat[group == g].std(0).mean() for g in (1, 2, 3)])
    d = torch.cdist(mus, mus)
    assert d[0, 1] > 0.9 * PUSH_MARGIN and d[0, 2] > 0.9 * PUSH_MARGIN and d[1, 2] > 0.9 * PUSH_MARGIN
    assert (stds < 0.1).all()


def test_sample_pixels_respects_alpha_and_caps():
    labels = np.zeros((20, 30), np.uint8)
    labels[2:10, 2:12] = 1  # 80 px
    labels[12:19, 15:29] = 2  # 98 px
    alpha = np.ones((20, 30), np.float32)
    alpha[:, :5] = 0.1  # transparent stripe through mask 1 and the background
    rng = np.random.default_rng(0)
    idx, grp = sample_pixels(labels, alpha, rng, pix_per_mask=50, bg_pix=60)
    assert len(idx) == len(grp)
    flat_alpha = alpha.reshape(-1)
    assert (flat_alpha[idx] > 0.5).all()
    assert (grp == 1).sum() == 50 and (grp == 2).sum() == 50 and (grp == 0).sum() == 60
    assert (labels.reshape(-1)[idx] == grp).all()
    # no opaque background left -> no background samples, masks still sampled
    alpha2 = np.where(labels > 0, 1.0, 0.0).astype(np.float32)
    idx2, grp2 = sample_pixels(labels, alpha2, rng, pix_per_mask=50, bg_pix=60)
    assert (grp2 == 0).sum() == 0 and (grp2 == 1).sum() == 50
    # a mask smaller than pix_per_mask is sampled without replacement (all of it)
    labels3 = np.zeros((20, 30), np.uint8)
    labels3[0:2, 0:5] = 7
    idx3, grp3 = sample_pixels(labels3, np.ones((20, 30), np.float32), rng, pix_per_mask=50, bg_pix=0)
    assert (grp3 == 7).sum() == 10 and len(np.unique(idx3)) == len(idx3)


def test_knn_graph_never_links_distant_clusters():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.01, (200, 3))
    b = rng.normal(0, 0.01, (200, 3)) + np.array([1.0, 0, 0])
    c = rng.normal(0, 0.01, (200, 3)) + np.array([0, 1.0, 0])
    pts = np.concatenate([a, b, c]).astype(np.float32)
    src, dst = knn_graph(pts, k=8, max_m=0.05)
    assert src.dtype == np.int64 and len(src) == len(dst) > 0
    cluster = np.repeat([0, 1, 2], 200)
    assert (cluster[src] == cluster[dst]).all()
    assert (src != dst).all()
    # isolated point: no neighbours within max_m -> no edges for it
    lone = np.concatenate([pts, np.array([[5.0, 5.0, 5.0]], np.float32)])
    src2, _ = knn_graph(lone, k=8, max_m=0.05)
    assert 600 not in set(src2.tolist())


def test_smooth_loss_is_zero_for_identical_neighbours_and_positive_otherwise():
    feat = torch.zeros(10, 4)
    src = torch.arange(9)
    dst = torch.arange(1, 10)
    gen = torch.Generator().manual_seed(0)
    assert smooth_loss(feat, src, dst, n_sample=5, gen=gen).item() == 0.0
    feat[1::2] = 1.0
    assert smooth_loss(feat, src, dst, n_sample=9, gen=gen).item() > 0.0


# --- GPU: the training loop on a two-blob scene -------------------------------------------------


def _two_blob_scene(device: str, n: int = 500, seed: int = 0):
    """Two Gaussian blobs 0.5 m apart on the x axis, 6 cameras on a ring looking at the origin."""
    from recon3d.recon.trainer import Splats
    from tests.fixtures.synthetic import orbit_c2ws

    g = torch.Generator().manual_seed(seed)
    pts = []
    for cx in (-0.25, 0.25):
        pts.append(torch.randn(n, 3, generator=g) * 0.05 + torch.tensor([cx, 0.0, 0.0]))
    means = torch.cat(pts)
    N = len(means)
    splats = Splats(
        means=means.to(device),
        scales=torch.log(torch.full((N, 3), 0.02)).to(device),
        quats=torch.tensor([[1.0, 0, 0, 0]]).repeat(N, 1).to(device),
        opacities=torch.logit(torch.full((N,), 0.95)).to(device),
        sh0=torch.zeros(N, 1, 3, device=device),
        shN=torch.zeros(N, 0, 3, device=device),
    )
    c2ws = orbit_c2ws([0, 60, 120, 180, 240, 300], [10, -10, 10, -10, 10, -10], radius=2.0).to(device)
    W, H = 160, 120
    f = 0.9 * W
    K = torch.tensor([[f, 0.0, W / 2], [0.0, f, H / 2], [0.0, 0.0, 1.0]], device=device)
    return splats, torch.linalg.inv(c2ws), K.expand(len(c2ws), 3, 3).contiguous(), W, H, torch.tensor([0] * n + [1] * n)


@pytest.mark.gpu
def test_train_embedding_separates_two_blobs():
    from recon3d.objects.masks import KeyframeMasks

    device = "cuda"
    splats, viewmats, Ks, W, H, blob = _two_blob_scene(device)
    # keyframe masks = projected blob masks (ids 1 / 2) at the label resolution (W/4, H/4)
    kfs = []
    lw, lh = W // 4, H // 4
    for i in range(len(viewmats)):
        labels = np.zeros((lh, lw), np.uint8)
        for b in (0, 1):
            m = splats.means[blob == b]
            cam = (viewmats[i, :3, :3] @ m.T).T + viewmats[i, :3, 3]
            uv = (Ks[i, :2, :2] @ (cam[:, :2] / cam[:, 2:3]).T).T + Ks[i, :2, 2]
            u = (uv[:, 0] / 4).long().clamp(0, lw - 1).cpu().numpy()
            v = (uv[:, 1] / 4).long().clamp(0, lh - 1).cpu().numpy()
            labels[v, u] = b + 1
        kfs.append(KeyframeMasks(frame_idx=i, size=(H, W), labels=labels, infos=[]))
    torch.cuda.reset_peak_memory_stats()
    feat = embed.train_embedding(splats, kfs, viewmats, Ks, steps=300, device=device, seed=0)
    assert feat.shape == (len(splats.means), EMBED_DIM) and torch.isfinite(feat).all()
    f0, f1 = feat[blob.to(device) == 0], feat[blob.to(device) == 1]
    between = (f0.mean(0) - f1.mean(0)).norm().item()
    within = max(f0.std(0).mean().item(), f1.std(0).mean().item())
    print(f"\nbetween={between:.3f} within={within:.3f} peak={torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    assert between > 0.8 and within < 0.15


@pytest.mark.gpu
def test_render_features_shapes_and_alpha():
    device = "cuda"
    splats, viewmats, Ks, W, H, _ = _two_blob_scene(device, n=100)
    feat = torch.randn(len(splats.means), EMBED_DIM, device=device)
    fimg, alpha = embed.render_features(splats, feat, viewmats[:1], embed.scaled_K(Ks[:1], 0.25, 0.25), W // 4, H // 4)
    assert fimg.shape == (H // 4, W // 4, EMBED_DIM) and alpha.shape == (H // 4, W // 4)
    assert 0.0 <= alpha.min() and alpha.max() <= 1.0 + 1e-4 and alpha.max() > 0.5
