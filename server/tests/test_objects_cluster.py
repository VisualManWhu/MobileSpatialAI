"""Instances from the embeddings (spec 2026-11-28 §3.4): candidate filter, HDBSCAN, connectivity split,
instance geometry; GPU for the visibility / mask renders."""
import numpy as np
import pytest
import torch

from recon3d.objects import cluster
from recon3d.objects.cluster import (
    candidate_mask,
    cluster_embeddings,
    instances_from_labels,
    mask_hits,
    split_disconnected,
)
from recon3d.objects.masks import KeyframeMasks


def _features(rng, sizes, noise, dim=16):
    parts, truth = [], []
    for k, n in enumerate(sizes):
        centre = np.zeros(dim)
        centre[k] = 3.0
        parts.append(centre + rng.normal(0, 0.05, (n, dim)))
        truth.append(np.full(n, k + 1))
    parts.append(rng.uniform(-3, 3, (noise, dim)))
    truth.append(np.zeros(noise, int))
    return np.concatenate(parts).astype(np.float32), np.concatenate(truth)


def test_cluster_embeddings_finds_the_big_clusters_and_ignores_small_and_noise():
    rng = np.random.default_rng(0)
    feat, truth = _features(rng, sizes=(300, 400, 50), noise=2000)
    cand = np.ones(len(feat), bool)
    labels = cluster_embeddings(feat, cand, min_cluster_size=100, min_samples=10)
    assert labels.shape == (len(feat),) and labels.dtype == np.int64
    found = sorted(set(labels[labels > 0]))
    assert found == [1, 2]
    # each found cluster is (almost) exactly one of the two big truth groups
    for k in found:
        members = truth[labels == k]
        assert len(members) >= 290 and (members == members[0]).mean() > 0.99
    assert (labels[truth == 3] == 0).all() and (labels[truth == 0] == 0).mean() > 0.95


def test_cluster_embeddings_respects_candidates_and_assigns_the_rest_by_nearest_centre():
    rng = np.random.default_rng(1)
    feat, truth = _features(rng, sizes=(400, 400), noise=100)
    cand = np.ones(len(feat), bool)
    cand[:10] = False  # excluded Gaussians never get a label
    labels = cluster_embeddings(feat, cand, min_cluster_size=100, min_samples=10, max_fit=300)
    assert (labels[:10] == 0).all()
    big = labels[(truth > 0) & cand]
    assert (big > 0).mean() > 0.98  # points beyond max_fit were assigned by nearest centre
    assert (labels[truth == 0] == 0).mean() > 0.9  # noise is farther than the assign radius


def test_split_disconnected_separates_two_blobs_and_keeps_one():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 0.03, (400, 3))
    b = rng.normal(0, 0.03, (400, 3)) + np.array([1.0, 0, 0])
    means = np.concatenate([a, b]).astype(np.float32)
    labels = np.ones(800, np.int64)
    out = split_disconnected(means, labels, voxel_m=0.05, gap_m=0.3, min_part=100)
    assert sorted(set(out)) == [1, 2]
    assert len(set(out[:400])) == 1 and len(set(out[400:])) == 1 and out[0] != out[400]
    one = split_disconnected(a.astype(np.float32), np.ones(400, np.int64), voxel_m=0.05, gap_m=0.3, min_part=100)
    assert set(one) == {1}
    # a tiny far fragment (< min_part) is dropped to background, not made an object
    frag = np.concatenate([a, b[:20]]).astype(np.float32)
    out2 = split_disconnected(frag, np.ones(420, np.int64), voxel_m=0.05, gap_m=0.3, min_part=100)
    assert (out2[:400] == 1).all() and (out2[400:] == 0).all()


def test_mask_hits_counts_visible_on_mask_frames_only():
    # two Gaussians, two keyframes; identity pose, K puts (0,0,2) at the image centre
    means = np.array([[0.0, 0.0, 2.0], [10.0, 0.0, 2.0]], np.float32)
    W, H = 160, 120
    K = torch.tensor([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]])
    viewmats = torch.eye(4).expand(2, 4, 4).clone()
    Ks = K.expand(2, 3, 3).clone()
    lab = np.zeros((H // 4, W // 4), np.uint8)
    lab[H // 8 - 2 : H // 8 + 2, W // 8 - 2 : W // 8 + 2] = 1  # mask around the image centre
    kfs = [KeyframeMasks(0, (H, W), lab, []), KeyframeMasks(1, (H, W), lab, [])]
    hits = mask_hits(means, kfs, viewmats, Ks, visible=lambda i: np.array([True, True]))
    assert hits.tolist() == [2, 0]  # the second Gaussian projects off-image
    hits2 = mask_hits(means, kfs, viewmats, Ks, visible=lambda i: np.array([i == 0, True]))
    assert hits2.tolist() == [1, 0]


def test_candidate_mask_uses_opacity_and_hits():
    opac = np.array([0.9, 0.9, 0.05, 0.9])
    hits = np.array([3, 2, 5, 0])
    assert candidate_mask(opac, hits, min_opacity=0.1, min_hits=3).tolist() == [True, False, False, False]


def test_instances_from_labels_geometry_in_gravity_frame():
    rng = np.random.default_rng(3)
    # a 1.0 x 0.5 x 0.8 m box rotated 45 degrees about Y, centred at (2, 0.4, -1)
    local = rng.uniform([-0.5, -0.4, -0.25], [0.5, 0.4, 0.25], (3000, 3))
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    pts = (local @ R.T + np.array([2.0, 0.4, -1.0])).astype(np.float32)
    means = np.concatenate([pts, rng.uniform(-5, 5, (500, 3)).astype(np.float32)])
    labels = np.r_[np.full(3000, 4, np.int64), np.zeros(500, np.int64)]
    inst = instances_from_labels(means, labels)
    assert len(inst) == 1 and inst[0].cid == 4 and len(inst[0].gaussian_idx) == 3000
    l, w, h = inst[0].size_lwh
    assert l == pytest.approx(1.0, abs=0.08) and w == pytest.approx(0.5, abs=0.08) and h == pytest.approx(0.8, abs=0.08)
    assert np.allclose(inst[0].center, [2.0, 0.4, -1.0], atol=0.05)
    assert inst[0].bbox_min[1] == pytest.approx(0.0, abs=0.05) and inst[0].bbox_max[1] == pytest.approx(0.8, abs=0.05)


# --- GPU ---------------------------------------------------------------------------------------


@pytest.mark.gpu
def test_visible_gaussians_marks_an_occluded_blob_invisible():
    from tests.test_objects_embed import _two_blob_scene

    device = "cuda"
    splats, viewmats, Ks, W, H, blob = _two_blob_scene(device, n=300)
    # a camera on the +x axis sees blob 1 (x = +0.25) in front of blob 0 (x = -0.25)
    eye = torch.tensor([3.0, 0.0, 0.0])
    from tests.fixtures.synthetic import look_at_c2w

    c2w = look_at_c2w(eye, torch.zeros(3), torch.tensor([0.0, 1.0, 0.0])).to(device)
    vis = cluster.visible_gaussians(splats, torch.linalg.inv(c2w)[None], Ks[:1], W, H)
    assert vis.shape == (len(splats.means),) and vis.dtype == bool
    front = vis[blob.numpy() == 1].mean()
    back = vis[blob.numpy() == 0].mean()
    assert front > 0.5 and back < 0.3  # the back blob is hidden behind the front one


@pytest.mark.gpu
def test_render_instance_masks_fills_frame_masks():
    from tests.test_objects_embed import _two_blob_scene

    device = "cuda"
    splats, viewmats, Ks, W, H, blob = _two_blob_scene(device, n=300)
    labels = (blob.numpy() + 1).astype(np.int64)
    inst = instances_from_labels(splats.means.cpu().numpy(), labels)
    kfs = [KeyframeMasks(i, (H, W), np.zeros((H // 4, W // 4), np.uint8), []) for i in range(len(viewmats))]
    cluster.render_instance_masks(splats, inst, kfs, viewmats, Ks)
    for it in inst:
        assert set(it.frame_masks) == set(range(len(viewmats)))
        m = it.frame_masks[0]
        assert m.shape == (H // 4, W // 4) and m.dtype == bool and m.sum() > 0
    assert not (inst[0].frame_masks[0] & inst[1].frame_masks[0]).mean() > 0.5


def test_fill_by_proximity_adds_nearby_faint_gaussians_but_not_the_floor():
    from recon3d.objects.cluster import fill_by_proximity

    rng = np.random.default_rng(5)
    core = rng.uniform([0, 0.05, 0], [0.5, 0.9, 0.5], (500, 3))  # a chair's clustered Gaussians
    faint = core[:100] + rng.normal(0, 0.005, (100, 3))  # semi-transparent neighbours of the same chair
    floor = rng.uniform([-1, -0.01, -1], [1.5, 0.01, 1.5], (400, 3))  # floor plane under it
    far = rng.uniform([2, 0, 2], [3, 1, 3], (100, 3))
    means = np.concatenate([core, faint, floor, far]).astype(np.float32)
    opac = np.r_[np.full(500, 0.9), np.full(100, 0.15), np.full(400, 0.9), np.full(100, 0.9)].astype(np.float32)
    labels = np.r_[np.ones(500, np.int64), np.zeros(600, np.int64)]
    allowed = np.abs(means[:, 1]) > 0.02  # not on the floor plane (pipeline: cluster.off_structure)
    out = fill_by_proximity(means, opac, labels, radius_m=0.02, min_opacity=0.1, allowed=allowed)
    assert (out[:500] == 1).all()
    assert (out[500:600] == 1).mean() > 0.9  # faint neighbours join
    assert (out[600:1000] == 0).all()  # the floor plane is never filled
    assert (out[1000:] == 0).all()
    too_faint = fill_by_proximity(means, np.where(opac < 0.5, 0.05, opac), labels, radius_m=0.02, min_opacity=0.1)
    assert (too_faint[500:600] == 0).all()


def test_cluster_thresholds_scale_with_the_subsample():
    """A 400-point cluster must survive when only half of the candidates are fitted."""
    rng = np.random.default_rng(9)
    feat, truth = _features(rng, sizes=(2000, 400), noise=1600)
    cand = np.ones(len(feat), bool)
    labels = cluster_embeddings(feat, cand, min_cluster_size=300, min_samples=20, max_fit=2000)
    found = sorted(set(labels[labels > 0]))
    assert found == [1, 2]
    assert (labels[truth == 2] > 0).mean() > 0.9


def test_positions_separate_identical_embeddings_far_apart():
    """Two desks never seen together get the same embedding; 3 m apart they must still be two clusters."""
    rng = np.random.default_rng(11)
    feat = np.concatenate([np.full((400, 16), 2.0) + rng.normal(0, 0.05, (400, 16)) for _ in range(2)]).astype(np.float32)
    pos = np.concatenate([rng.normal(0, 0.1, (400, 3)), rng.normal(0, 0.1, (400, 3)) + np.array([3.0, 0, 0])]).astype(np.float32)
    cand = np.ones(800, bool)
    one = cluster_embeddings(feat, cand, min_cluster_size=100, min_samples=10)
    assert len(set(one[one > 0])) == 1
    two = cluster_embeddings(feat, cand, positions=pos, min_cluster_size=100, min_samples=10)
    assert len(set(two[two > 0])) == 2 and two[0] != two[400]
