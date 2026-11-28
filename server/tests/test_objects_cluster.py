"""Instances from the embeddings (spec 2026-11-28 §3.4): candidate filter, HDBSCAN, connectivity split,
instance geometry; GPU for the visibility / mask renders."""
import numpy as np
import pytest
import torch

from recon3d.objects import cluster
from recon3d.objects.cluster import (
    assign_gaussians,
    cluster_embeddings,
    instance_masks_by_projection,
    instances_from_labels,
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


def test_instance_masks_by_projection_and_gaussian_assignment():
    # surface points of a 0.5 m cube 2 m in front of an identity camera; label grid 40 x 30 at scale 4
    rng = np.random.default_rng(12)
    cube = rng.uniform([-0.25, -0.25, 1.75], [0.25, 0.25, 2.25], (20000, 3))  # dense enough for a 3 cm radius
    far = rng.uniform([6, 2, 5], [7, 3, 6], (500, 3))  # u = 100 * 6.5 / 5.5 + 80 > 160: outside the image
    xyz = np.concatenate([cube, far]).astype(np.float32)
    labels = np.r_[np.ones(20000, np.int64), np.full(500, 2, np.int64)]
    inst = instances_from_labels(xyz, labels)
    W, H = 160, 120
    K = torch.tensor([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]]).expand(1, 3, 3).clone()
    vm = torch.eye(4).expand(1, 4, 4).clone()
    kfs = [KeyframeMasks(0, (H, W), np.zeros((H // 4, W // 4), np.uint8), [])]
    instance_masks_by_projection(inst, xyz, kfs, vm, K)
    m = inst[0].frame_masks[0]
    assert m.shape == (30, 40) and m.sum() > 20
    ys, xs = np.nonzero(m)
    assert 10 <= xs.min() and xs.max() <= 30 and 8 <= ys.min() and ys.max() <= 22  # a square around the image centre
    assert 0 not in inst[1].frame_masks  # the far cluster projects outside the image
    # Gaussians within 3 cm of a labelled surface point take its id; others stay 0
    means = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 2.26], [0.0, 0.0, 2.4], xyz[20000] + np.float32(0.01)], np.float32)  # last: 1.7 cm from a far point
    ids = assign_gaussians(means, xyz, labels, radius_m=0.03)
    assert ids.tolist()[0] == 1 and ids.tolist()[1] == 1 and ids.tolist()[2] == 0 and ids.tolist()[3] == 2
    assert ids.dtype == np.uint16
