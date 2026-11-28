"""Visible-surface point cloud: per-view reliability, multi-view consistency, fusion (v3.1)."""
import numpy as np
import pytest
import torch

from recon3d.objects import surface
from recon3d.objects.surface import SurfaceView, backproject, build_surface, consistent_views, fuse, mask_boundary, reliable_pixels

H, W = 30, 40
K = np.array([[40.0, 0, W / 2], [0, 40.0, H / 2], [0, 0, 1]])


def _view(idx, c2w, depth, feat_value=1.0, alpha=1.0, std=0.0):
    depth = np.asarray(depth, np.float32) * np.ones((H, W), np.float32)
    feat = np.full((H, W, 4), feat_value, np.float32)
    return SurfaceView(idx, feat, depth, np.full((H, W), std, np.float32), np.full((H, W), alpha, np.float32), K, c2w)


def _cam(x=0.0, y=0.0, z=0.0):
    c2w = np.eye(4)
    c2w[:3, 3] = [x, y, z]
    return c2w


def test_reliable_pixels_rules():
    v = _view(0, _cam(), 2.0)
    v.alpha[0, 0] = 0.5  # see-through pixel
    v.depth_std[1, 1] = 0.2  # edge: depth mixed between two surfaces
    v.depth[2, 2] = 0.0  # nothing rendered
    labels = np.zeros((H, W), np.uint8)
    labels[10:20, 10:20] = 1
    ok = reliable_pixels(v, labels)
    assert not ok[0, 0] and not ok[1, 1] and not ok[2, 2]
    assert ok[15, 15] and ok[5, 5]
    assert not ok[10, 15] and not ok[8, 15] and not ok[21, 15]  # within 2 cells of the mask boundary
    assert ok[13, 15]
    # the relative tolerance lets a far pixel carry more std
    v2 = _view(0, _cam(), 10.0, std=0.1)
    assert reliable_pixels(v2).all()


def test_mask_boundary_marks_both_sides():
    labels = np.zeros((H, W), np.uint8)
    labels[:, 20:] = 3
    b = mask_boundary(labels, cells=1)
    assert b[:, 19].all() and b[:, 20].all() and not b[:, 17].any() and not b[:, 22].any()


def test_backproject_roundtrip_through_a_pose():
    c2w = _cam(1.0, 2.0, 3.0)
    c2w[:3, :3] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)  # 90 degree yaw
    v = _view(0, c2w, 2.5)
    v.K = K.copy()
    v.K[0, 2], v.K[1, 2] = W / 2 + 0.5, H / 2 + 0.5  # principal point on the centre of pixel (W/2, H/2)
    valid = np.zeros((H, W), bool)
    valid[H // 2, W // 2] = True  # that pixel's ray is the camera z axis
    p = backproject(v, valid)[0]
    assert np.allclose(p, c2w[:3, 3] + c2w[:3, 2] * 2.5, atol=1e-6)
    # project back lands on the same pixel with the same depth
    u, vv, z, inside = surface.project_depth(p[None], v)
    assert inside[0] and (u[0], vv[0]) == (W // 2, H // 2) and abs(z[0] - 2.5) < 1e-6


def test_consistent_views_counts_agreeing_neighbours():
    a = _view(0, _cam(), 2.0)
    pts = backproject(a, np.ones((H, W), bool))
    same = _view(1, _cam(0.05, 0, 0), 2.0)  # a slightly shifted camera seeing the same plane at z = 2
    far = _view(2, _cam(0.05, 0, 0), 3.0)  # a view whose depth says the surface is 1 m farther: a floater in `a`
    blind = _view(3, _cam(0.05, 0, 0), 2.0, alpha=0.2)
    count = consistent_views(pts, [same, far, blind])
    assert (count[(pts[:, 0] > -0.6) & (pts[:, 0] < 0.6)] == 1).all()  # only `same` agrees (far: wrong depth, blind: alpha)
    behind = _view(4, _cam(0, 0, 5.0), 2.0)  # camera in front of the plane looking away: points behind it never count
    assert (consistent_views(pts, [behind]) == 0).all()


def test_fuse_averages_by_weight_and_drops_weak_voxels():
    pts = np.array([[0.001, 0, 0], [0.005, 0, 0], [0.009, 0, 0], [1.0, 0, 0]])
    feats = np.array([[1.0], [1.0], [4.0], [9.0]])
    w = np.array([1.0, 1.0, 2.0, 1.0])
    s = fuse(pts, feats, w, voxel_m=0.02, min_support=3)
    assert len(s.xyz) == 1 and s.support[0] == 3
    assert s.feat[0, 0] == pytest.approx((1 + 1 + 8) / 4)
    assert s.xyz[0, 0] == pytest.approx((0.001 + 0.005 + 0.018) / 4)
    empty = fuse(np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0))
    assert len(empty.xyz) == 0 and empty.feat.shape == (0, 2)


def test_build_surface_keeps_the_plane_and_rejects_the_floater():
    """Four cameras look at a wall at z = 2; one of them also 'sees' a floater at z = 1 in a patch.
    The patch fails multi-view consistency; the wall survives with support >= 3."""
    views = []
    for i, x in enumerate((0.0, 0.02, 0.04, 0.06)):
        v = _view(i, _cam(x, 0, 0), 2.0, feat_value=float(i))
        views.append(v)
    views[0].depth[5:10, 5:10] = 1.0  # floater only in view 0
    # pixels are 5 cm apart at 2 m with this toy focal length, so fuse on a 10 cm grid to reach support 3
    surf = build_surface(views, voxel_m=0.1)
    assert len(surf.xyz) > 50
    assert (np.abs(surf.xyz[:, 2] - 2.0) < 0.02).all()  # no point at z = 1
    assert (surf.support >= 3).all()
    assert 0.0 < surf.feat.mean() < 3.0  # features averaged across the views that agree


@pytest.mark.gpu
def test_render_surface_view_depth_matches_the_blob_and_edges_have_variance():
    from recon3d.objects.embed import EMBED_DIM, scaled_K
    from tests.test_objects_embed import _two_blob_scene

    splats, viewmats, Ks, W_, H_, blob = _two_blob_scene("cuda", n=800)
    feat = torch.zeros(len(splats.means), EMBED_DIM, device="cuda")
    feat[blob.cuda() == 1, 0] = 1.0
    f, depth, std, alpha, peak = surface.render_surface_view(splats, feat, viewmats[:1], Ks[:1], W_, H_)
    assert f.shape == (H_, W_, EMBED_DIM) and depth.shape == (H_, W_) and peak.shape == (H_, W_)
    assert (peak[alpha > 0.95] > 0.6).mean() > 0.8  # one dominant depth mode on a solid blob
    solid = alpha > 0.95
    assert solid.sum() > 50
    # the blobs sit about 2 m from the orbit camera; inside a blob the depth is unimodal
    inside = solid & (std < 0.03)
    assert inside.sum() > 20 and 1.5 < np.median(depth[inside]) < 2.5
    assert (f[inside, 0] > 0.9).any() or (f[inside, 0] < 0.1).any()  # alpha-normalised feature of the surface


def test_peak_rule_rejects_pixels_without_a_dominant_depth():
    v = _view(0, _cam(), 2.0)
    v.peak = np.ones((H, W), np.float32)
    v.peak[3, 3] = 0.4  # mass spread over several depths: fog / two surfaces
    ok = reliable_pixels(v)
    assert ok[4, 4] and not ok[3, 3]
