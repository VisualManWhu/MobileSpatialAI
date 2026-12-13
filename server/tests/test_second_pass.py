"""Pure parts of recon3d/objects/second_pass.py (two-step recognition, step 2)."""
import json
from pathlib import Path

import numpy as np
import pytest

from recon3d.objects import second_pass as sp


def test_voxel_keys_roundtrip_and_dilate():
    p = np.array([[0.011, -1.37, 5.99], [-3.2, 0.0, 0.001]])
    c = sp.centers_of(sp.keys_of(p))
    assert np.all(np.abs(c - p) <= sp.VOXEL / 2 + 1e-9)
    d = sp.dilate(sp.keys_of(p[:1]))
    assert len(d) == 27 and sp.keys_of(p[:1])[0] in d


def test_sizes_are_gravity_aligned():
    rng = np.random.default_rng(0)
    pts = rng.uniform([0, 0, 0], [1.0, 0.5, 0.2], (4000, 3))  # x 1 m, height 0.5 m, z 0.2 m
    th = np.deg2rad(30)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    pts = pts @ R.T
    l, w, h = sp.size_lwh(pts)
    assert l == pytest.approx(1.0 + sp.VOXEL, abs=0.03) and w == pytest.approx(0.2 + sp.VOXEL, abs=0.03)
    assert h == pytest.approx(0.5 + sp.VOXEL, abs=0.01)
    rl, rw, rh = sp.robust_lwh(pts)
    assert rl == pytest.approx(0.96, abs=0.03) and rw == pytest.approx(0.192, abs=0.02) and rh == pytest.approx(0.48, abs=0.02)


def test_box_overlap_gap_and_labels():
    assert sp.box_overlap([0, 0, 0], [1, 1, 1], [0.5, 0, 0], [1.5, 1, 1]) == pytest.approx(0.5)
    assert sp.box_overlap([0, 0, 0], [1, 1, 1], [0.2, 0.2, 0.2], [0.4, 0.4, 0.4]) == pytest.approx(1.0)
    assert sp.box_overlap([0, 0, 0], [1, 1, 1], [2, 0, 0], [3, 1, 1]) == 0.0
    a = {"bbox": {"min": [0, 0, 0], "max": [1, 1, 1]}}
    b = {"bbox": {"min": [1.3, 0, 0], "max": [2, 1, 1]}}
    c = {"bbox": {"min": [0.5, 0, 0], "max": [2, 1, 1]}}
    assert sp.box_gap(a, b) == pytest.approx(0.3) and sp.box_gap(a, c) == 0.0
    assert sp.same_label("tv", "monitor") and sp.same_label("desk", "table") and not sp.same_label("tv", "desk")


def _step1(pos, ids, objs):
    keys = sp.keys_of(pos[ids > 0])
    order = np.argsort(keys, kind="stable")
    uk = np.unique(keys[order])
    vid = np.array([np.bincount(ids[ids > 0][order][keys[order] == k]).argmax() for k in uk], np.int32)
    return sp.Step1(doc={}, objs=objs, by_id={o["id"]: o for o in objs}, ids=ids, pos=pos, removed=[],
                    vox_keys=uk, vox_id=vid, is_struct={o["id"]: False for o in objs})


def test_step1_lookup_uses_neighbours():
    pos = np.array([[0.01, 0.01, 0.01], [1.01, 1.01, 1.01]])
    s1 = _step1(pos, np.array([7, 0], np.uint16), [{"id": 7, "label": "chair"}])
    q = sp.keys_of(np.array([[0.01, 0.01, 0.01], [0.03, 0.01, 0.01], [0.09, 0.01, 0.01], [1.01, 1.01, 1.01]]))
    assert s1.lookup(q).tolist() == [7, 7, 0, 0]  # exact, 26-neighbour, too far, unoccupied


def test_group_observations_merges_overlapping_views():
    a = sp.keys_of(np.stack(np.meshgrid(*[np.arange(0, 0.2, 0.02)] * 3), -1).reshape(-1, 3) + 0.001)
    b = sp.keys_of(np.stack(np.meshgrid(*[np.arange(0.04, 0.24, 0.02)] * 3), -1).reshape(-1, 3) + 0.001)
    far = sp.keys_of(np.stack(np.meshgrid(*[np.arange(2, 2.2, 0.02)] * 3), -1).reshape(-1, 3) + 0.001)
    groups = sp.group_observations([{"keys": a}, {"keys": b}, {"keys": far}])
    assert sorted(sorted(g) for g in groups) == [[0, 1], [2]]


def _write_objects(d: Path, objs, ids):
    (d / "thumbs").mkdir(parents=True)
    (d / "objects.json").write_text(json.dumps({"objects": objs}))
    np.asarray(ids, "<u2").tofile(d / "objects.bin")


def _obj(i, label, lo, hi, views=5, level="item"):
    lo, hi = np.array(lo, float), np.array(hi, float)
    return {"id": i, "label": label, "label_zh": label, "level": level, "views": views,
            "bbox": {"min": lo.tolist(), "max": hi.tolist()}, "center": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist()}


def test_fix_boxes_trims_outliers_and_merges_split_object(tmp_path):
    rng = np.random.default_rng(1)
    bin_a = rng.uniform([0, 0, 0], [0.3, 0.4, 0.3], (300, 3))
    stray = np.array([[1.8, 0.2, 0.1]] * 5)  # far-off Gaussians claimed by mistake
    bin_b = rng.uniform([0.1, 0, 0], [0.35, 0.4, 0.3], (200, 3))  # second half of the same bin
    pos = np.concatenate([bin_a, stray, bin_b])
    ids = np.array([2] * 305 + [3] * 200)
    prev = np.zeros_like(ids)
    objs = [_obj(1, "wall", [-1, 0, -1], [3, 2, -0.9], level="structure"),
            _obj(2, "trash can", [0, 0, 0], [1.8, 0.4, 0.3]), _obj(3, "trash can", [0.1, 0, 0], [0.35, 0.4, 0.3])]
    _write_objects(tmp_path, objs, ids)
    log = sp.fix_boxes(tmp_path, pos, prev, max1=1)
    doc = json.loads((tmp_path / "objects.json").read_text())
    new_ids = np.fromfile(tmp_path / "objects.bin", "<u2")
    assert [o["id"] for o in doc["objects"]] == [1, 2]
    assert {"id": 3, "label": "trash can", "fix": "merged_into", "into": 2} in log
    assert any(f["fix"] == "box" and f["id"] == 2 for f in log)
    assert (new_ids[300:305] == 0).all() and (new_ids[305:] == 2).all()
    assert max(doc["objects"][1]["size"]) < 0.5


def test_composite_fix_plants(tmp_path):
    rng = np.random.default_rng(2)
    p1 = rng.uniform([0, 0, 0], [0.4, 1.0, 0.4], (200, 3))
    p2 = rng.uniform([0.45, 0, 0], [0.8, 0.8, 0.4], (200, 3))  # touching piece (gap 0.05 m)
    pic = rng.uniform([2, 1, 0], [2.8, 1.6, 0.03], (100, 3))  # flat "plant" on the wall
    pos = np.concatenate([p1, p2, pic])
    ids = np.array([10] * 200 + [11] * 200 + [12] * 100)
    objs = [_obj(10, "potted plant", [0, 0, 0], [0.4, 1.0, 0.4], views=9),
            _obj(11, "plant", [0.45, 0, 0], [0.8, 0.8, 0.4], views=3),
            {**_obj(12, "plant", [2, 1, 0], [2.8, 1.6, 0.03]), "size": [0.8, 0.03, 0.6]}]
    _write_objects(tmp_path, objs, ids)
    log = sp.composite_fix(tmp_path, pos, cap=None, c2w_all=None, client=None, tmp=tmp_path)
    doc = json.loads((tmp_path / "objects.json").read_text())
    new_ids = np.fromfile(tmp_path / "objects.bin", "<u2")
    assert [o["id"] for o in doc["objects"]] == [10]
    assert {f["fix"] for f in log} == {"flat_plant_removed", "plant_merged_into"}
    assert (new_ids[:400] == 10).all() and (new_ids[400:] == 0).all()
    assert doc["objects"][0]["bbox"]["max"][0] == pytest.approx(0.8)


def test_capture_is_lidar(tmp_path):
    from tests.fixtures.make_capture import make_capture

    lidar = make_capture(tmp_path, format_version=2, depth_kind="lidar", name="a.zip")
    raw = make_capture(tmp_path, format_version=2, depth_kind="raw", name="b.zip")
    none = make_capture(tmp_path, with_depth=False, name="c.zip")
    assert sp.capture_is_lidar(lidar) and not sp.capture_is_lidar(raw) and not sp.capture_is_lidar(none)


def test_run_two_step_routes_by_capture(tmp_path, monkeypatch):
    import dataclasses

    from recon3d.config import PROFILES
    from tests.fixtures.make_capture import make_capture

    calls = []

    def step1(job_dir, profile, on_progress):
        calls.append("step1")
        on_progress(1.0, "s1")
        (job_dir / "objects").mkdir(exist_ok=True)
        return 5

    def fake_pass(job, out, profile, **kw):
        calls.append(("step2", kw["rules"], kw["n_frames"]))
        kw["on_progress"](1.0)
        (out / "objects").mkdir(parents=True)
        (out / "objects" / "objects.json").write_text("{}")
        (out / "objects.zip").write_bytes(b"z")
        return 9

    monkeypatch.setattr(sp, "run_second_pass", fake_pass)
    prof = PROFILES["laptop"]
    prog = []

    job = tmp_path / "lidar"
    job.mkdir()
    make_capture(job, format_version=2, depth_kind="lidar").rename(job / "capture.zip")
    assert sp.run_two_step(job, prof, lambda p, m=None: prog.append(p), step1) == 9
    assert calls == ["step1", ("step2", "v44", 600)]
    assert (job / "objects" / "objects.json").read_text() == "{}" and (job / "objects_step1").is_dir()
    assert (job / "objects.zip").read_bytes() == b"z" and max(prog) == 1.0 and prog[0] <= 0.3

    calls.clear()
    job2 = tmp_path / "raw"
    job2.mkdir()
    make_capture(job2, format_version=2, depth_kind="raw").rename(job2 / "capture.zip")
    assert sp.run_two_step(job2, prof, lambda p, m=None: None, step1) == 5 and calls == ["step1"]
    calls.clear()
    assert sp.run_two_step(job, dataclasses.replace(prof, objects_second_pass=False), lambda p, m=None: None, step1) == 5
    assert calls == ["step1"]


def test_export_spz_roundtrip(tmp_path):
    import gzip
    import struct

    import torch

    from recon3d.recon.export_spz import SPZ_MAGIC, export_spz
    from recon3d.recon.export_splat import splat_order
    from recon3d.recon.trainer import Splats

    n = 50
    g = torch.Generator().manual_seed(0)
    s = Splats(means=torch.rand(n, 3, generator=g) * 4 - 2, scales=torch.rand(n, 3, generator=g) * -3,
               quats=torch.randn(n, 4, generator=g), opacities=torch.randn(n, generator=g) * 3,
               sh0=torch.randn(n, 1, 3, generator=g), shN=torch.randn(n, 15, 3, generator=g) * 0.2)
    out = tmp_path / "s.spz"
    k = export_spz(s, out)
    order = splat_order(s)
    assert k == len(order)
    raw = gzip.decompress(out.read_bytes())
    magic, ver, cnt, deg, fb, _, _ = struct.unpack("<IIIBBBB", raw[:16])
    assert (magic, ver, cnt, deg, fb) == (SPZ_MAGIC, 2, k, 3, 12)
    assert len(raw) == 16 + k * (9 + 1 + 3 + 3 + 3 + 45)
    pos = np.frombuffer(raw[16:16 + 9 * k], np.uint8).reshape(k, 3, 3).astype(np.int64)
    v = pos[..., 0] | (pos[..., 1] << 8) | (pos[..., 2] << 16)
    v = np.where(v >= 1 << 23, v - (1 << 24), v) / 4096.0
    assert np.abs(v - s.means.numpy()[order]).max() < 1e-3
