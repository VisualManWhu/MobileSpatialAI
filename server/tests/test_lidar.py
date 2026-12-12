"""LiDAR capture support: depth_kind "lidar", LIDAR_OVERRIDES, consistent/normal init cloud, carving."""
import dataclasses

import numpy as np
import torch

from recon3d.capture.format import load_capture
from recon3d.config import LIDAR_OVERRIDES, PROFILES, Profile, apply_lidar
from recon3d.recon.carve import Carver
from recon3d.recon.dataset import TrainingSet
from recon3d.recon.lidar_init import depth_normals, lidar_init_points, normal_quats
from tests.fixtures.make_capture import make_capture

H, W = 40, 60  # image; depth is 20 x 30 (half)


def _ts(depths, c2w=None, conf_value=1.0):
    n = len(depths)
    K = torch.tensor([[50.0, 0, W / 2], [0, 50.0, H / 2], [0, 0, 1]]).repeat(n, 1, 1)
    if c2w is None:
        c2w = torch.eye(4).repeat(n, 1, 1)
    confs = [None if d is None else torch.where(d > 0, torch.full_like(d, conf_value), torch.zeros_like(d)) for d in depths]
    return TrainingSet(images=torch.rand(n, H, W, 3), K=K, c2w=c2w, depths=depths, confs=confs)


def test_lidar_depth_kind_and_is_lidar(tmp_path):
    z = make_capture(tmp_path, n_frames=2, format_version=2, depth_kind="lidar")
    cap = load_capture(z, tmp_path / "w")
    assert [f.depth_kind for f in cap.frames] == ["lidar", "lidar"]
    assert cap.is_lidar
    (tmp_path / "b").mkdir()
    z2 = make_capture(tmp_path / "b", n_frames=2, format_version=2, depth_kind="raw")
    assert not load_capture(z2, tmp_path / "w2").is_lidar


def test_default_profiles_unchanged_and_overrides_only_via_apply_lidar():
    base = Profile("x", 960, 100, 1000, 1)
    for k in LIDAR_OVERRIDES:
        assert getattr(base, k) == Profile.__dataclass_fields__[k].default
    assert base.depth_lambda == 0.0 and base.carve_margin_m == 0.0 and not base.init_normals
    assert base.depth_huber_delta == 0.1 and base.init_consistency_m == 0.0 and not base.mono_where_no_depth
    lid = apply_lidar(PROFILES["server"])
    for k, v in LIDAR_OVERRIDES.items():
        assert getattr(lid, k) == v
    assert lid.max_image_side == PROFILES["server"].max_image_side
    off = dataclasses.replace(PROFILES["server"], lidar_auto=False)
    assert apply_lidar(off) == off


def test_depth_normals_of_tilted_plane():
    # Plane z = 2 + 0.5 x in camera coordinates: normal ~ (0.5, 0, -1) normalised, facing the camera.
    fx = fy = 25.0; cx, cy = 15.0, 10.0
    v, u = np.mgrid[0:20, 0:30].astype(np.float64)
    # Ray (a, b, 1) * z hits the plane where z = 2 + 0.5 a z -> z = 2 / (1 - 0.5 a)
    a = (u - cx) / fx
    d = 2.0 / (1.0 - 0.5 * a)
    n, ok = depth_normals(d, fx, fy, cx, cy)
    assert ok[5:-5, 5:-5].all() and not ok[0].any()
    want = np.array([0.5, 0.0, -1.0]) / np.linalg.norm([0.5, 0.0, -1.0])
    assert np.allclose(n[10, 15], want, atol=1e-6)


def test_normal_quats_rotate_z_onto_normal():
    from scipy.spatial.transform import Rotation

    nrm = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0], [0, 0, -1], [0.6, 0, 0.8], [0, 0, 0]], np.float32)
    q = normal_quats(nrm)
    R = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    for i in range(5):
        assert np.allclose(R[i] @ [0, 0, 1], nrm[i], atol=1e-6)
    assert np.allclose(q[5], [1, 0, 0, 0])


def test_consistency_drops_contradicted_sample_and_keeps_wall():
    wall = torch.full((20, 30), 2.0)
    noisy = wall.clone()
    noisy[10, 15] = 1.0  # a flying pixel 1 m in front of the wall, only in frame 0
    ts = _ts([noisy, wall])
    xyz, _, nrm, st = lidar_init_points(ts, voxel_size=0.01, consistency_m=0.03, offsets=(1, -1), min_points=0)
    assert st["inconsistent_dropped"] == 1
    assert np.allclose(xyz[:, 2], 2.0, atol=1e-4)
    # Wall normals face the camera (-z); edge pixels have no normal.
    has = np.abs(nrm).sum(1) > 0
    assert has.sum() > 0 and np.allclose(nrm[has], [0, 0, -1], atol=1e-5)
    # Without the test the flying pixel stays.
    xyz2, _, _, st2 = lidar_init_points(ts, voxel_size=0.01, consistency_m=0.0, min_points=0)
    assert st2["inconsistent_dropped"] == 0 and (np.abs(xyz2[:, 2] - 1.0) < 1e-4).any()


def test_occluded_sample_is_kept():
    # Frame 1 sees a near object (1 m) where frame 0 sees the wall: the wall sample is behind, not contradicted.
    wall = torch.full((20, 30), 2.0)
    near = wall.clone()
    near[8:12, 13:17] = 1.0
    ts = _ts([wall, near])
    _, _, _, st = lidar_init_points(ts, voxel_size=0.01, consistency_m=0.03, offsets=(1,), min_points=0)
    assert st["inconsistent_dropped"] == 0


def test_carver_marks_free_space_only():
    wall = torch.full((20, 30), 2.0)
    wall[:, :5] = 0.0  # no valid depth on the left (glass): never carve there
    ts = _ts([wall, wall.clone(), wall.clone()])
    cloud = np.array([[x, y, 2.0] for x in np.linspace(-0.5, 0.5, 21) for y in np.linspace(-0.4, 0.4, 17)], np.float32)
    carver = Carver(ts, cloud, n_frames=0, margin_m=0.05, dist_m=0.05, min_votes=2, device="cpu")
    pts = torch.tensor([
        [0.0, 0.0, 1.0],   # 1 m in front of the wall in all views: floater
        [0.0, 0.0, 2.0],   # on the wall
        [0.0, 0.0, 3.0],   # behind the wall: occluded, no evidence
        [-1.0, 0.0, 1.0],  # in front, but projects into the no-depth columns
        [0.0, 0.0, 1.97],  # within the margin of the wall
    ])
    mask = carver.floater_mask(pts)
    assert mask.tolist() == [True, False, False, False, False]
    # Near a depth point even though in front by > margin: kept (thin structures).
    near = torch.tensor([[0.0, 0.0, 1.9]])
    cloud2 = np.concatenate([cloud, [[0.0, 0.0, 1.9]]]).astype(np.float32)
    c2 = Carver(ts, cloud2, n_frames=0, margin_m=0.05, dist_m=0.05, min_votes=2, device="cpu")
    assert not c2.floater_mask(near).any()
    assert carver.floater_mask(near).all()


def test_lidar_depth_on_grid_upsamples_and_drops_edges():
    from recon3d.objects.surface import lidar_depth_on_grid, with_lidar_depth, SurfaceView

    d = np.full((4, 6), 2.0, np.float32)
    d[:, 3:] = 1.0  # a 1 m step between columns 2 and 3
    conf = np.full((4, 6), 255, np.uint8)
    conf[0, 0] = 50  # low confidence: dropped
    g = lidar_depth_on_grid(d, conf, 8, 12)
    assert g.shape == (8, 12)
    # Columns next to the step (source 2 and 3 -> grid 4..7) are 0, and so are the low-confidence cell
    # and its neighbours (source rows/cols 0..1 -> grid 0..3): next to unknown depth may be an edge.
    assert (g[:, 4:8] == 0).all()
    assert (g[:4, :4] == 0).all()
    assert np.allclose(g[4:, :4], 2.0) and np.allclose(g[:, 8:], 1.0)
    v = SurfaceView(0, np.zeros((8, 12, 4), np.float32), np.ones((8, 12), np.float32), np.ones((8, 12), np.float32),
                    np.full((8, 12), 0.5, np.float32), np.eye(3), np.eye(4), np.ones((8, 12), np.float32))
    lv = with_lidar_depth(v, g)
    valid = g > 0
    # LiDAR where measured, the render (depth 1, std 1, alpha 0.5, peak 1) elsewhere.
    assert np.array_equal(lv.depth[valid], g[valid]) and (lv.depth[~valid] == 1).all()
    assert (lv.depth_std[valid] == 0).all() and (lv.depth_std[~valid] == 1).all()
    assert (lv.alpha[valid] == 1).all() and (lv.alpha[~valid] == 0.5).all()
    assert (lv.peak == 1).all()


def test_blur_weights_use_running_median():
    from recon3d.recon.lidar_losses import blur_weights

    s = np.full(50, 10.0)
    s[25:] = 1.0  # a dull wall section: low but uniform, not blurred
    s[10] = 4.0   # one smeared frame among sharp neighbours
    w = blur_weights(s, 0.8, window=5)
    assert w[10] == 0.5 and np.allclose(np.delete(w, 10), 1.0)


def test_normal_loss_zero_for_matching_plane_and_positive_when_tilted():
    from recon3d.recon.lidar_losses import depth_normals_t, normal_loss

    K = torch.tensor([[25.0, 0, 15.0], [0, 25.0, 10.0], [0, 0, 1]])
    v, u = torch.meshgrid(torch.arange(20.0), torch.arange(30.0), indexing="ij")
    flat = torch.full((20, 30), 2.0)
    tilted = 2.0 / (1.0 - 0.5 * (u - 15.0) / 25.0)
    n, ok = depth_normals_t(flat, K)
    assert ok[1:-1, 1:-1].all() and torch.allclose(n[10, 15], torch.tensor([0.0, 0.0, -1.0]))
    conf = torch.ones(20, 30)
    assert float(normal_loss(flat, n, ok, conf, K)) < 1e-6
    assert float(normal_loss(tilted, n, ok, conf, K)) > 0.05
    d = tilted.clone().requires_grad_(True)
    normal_loss(d, n, ok, conf, K).backward()
    assert d.grad is not None and torch.isfinite(d.grad).all()


def test_assign_structure_band_and_normals():
    from recon3d.objects.assign import assign_structure
    from recon3d.objects.structure import Room

    room = Room(floor_y=0.0, ceiling_y=None, walls=[])
    p = np.array([[0, 0.07, 0], [0, 0.07, 1], [0, 0.03, 2], [0, 0.2, 3]], float)
    n = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]], float)  # floor-like, upright, unknown, floor-like but high
    ids = np.zeros(4, np.uint16)
    old, _ = assign_structure(p, room, ids, 1, [])
    assert old.tolist() == [0, 0, 1, 0]  # 5 cm band
    new, _ = assign_structure(p, room, ids, 1, [], plane_band_m=0.08, normals=n)
    assert new.tolist() == [1, 0, 1, 0]  # 8 cm band; the upright Gaussian (e.g. a chair leg) stays out
