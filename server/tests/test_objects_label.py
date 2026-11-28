"""Labelling layer (spec 2026-11-28 §3.5) with a fake VLM."""
import numpy as np
import pytest
from PIL import Image

from recon3d.objects import label
from recon3d.objects.cluster import Instance
from recon3d.objects.label import Labeled, Vote, candidates_for, harmony_filter, label_instances, parse_answer, vote
from recon3d.objects.masks import KeyframeMasks
from recon3d.objects.structure import Room, Wall
from recon3d.objects.vision_client import MaskInfo
from recon3d.objects.vocab import entry

LH, LW = 60, 80


def _inst(cid, lo, hi, n=400, seed=0) -> tuple[Instance, np.ndarray]:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(lo, hi, (n, 3))
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    size = (float(max(hi[0] - lo[0], hi[2] - lo[2])), float(min(hi[0] - lo[0], hi[2] - lo[2])), float(hi[1] - lo[1]))
    return Instance(cid=cid, gaussian_idx=np.zeros(0, np.int64), center=(lo + hi) / 2, bbox_min=lo, bbox_max=hi, size_lwh=size), pts


def _kf(i, boxes):
    """boxes: list of (mask_id, (y0, y1, x0, x1), concepts)."""
    labels = np.zeros((LH, LW), np.uint8)
    infos = []
    for mid, (y0, y1, x0, x1), concepts in boxes:
        labels[y0:y1, x0:x1] = mid
        infos.append(MaskInfo(id=mid, concepts=concepts, box=(x0 * 4.0, y0 * 4.0, x1 * 4.0, y1 * 4.0), area=(y1 - y0) * (x1 - x0) * 16))
    return KeyframeMasks(i, (LH * 4, LW * 4), labels, infos)


def _rect(y0, y1, x0, x1):
    m = np.zeros((LH, LW), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_vote_accumulates_matching_masks_and_counts_views():
    kfs = [
        _kf(0, [(1, (10, 30, 10, 30), {"chair": 0.9}), (2, (40, 50, 40, 70), {"table": 0.8, "desk": 0.6})]),
        _kf(1, [(1, (10, 30, 10, 30), {"chair": 0.7})]),
        _kf(2, [(1, (10, 30, 10, 30), {"armchair": 0.5})]),
    ]
    inst, _ = _inst(1, [0, 0, 0], [0.5, 0.8, 0.5])
    inst.frame_masks = {0: _rect(10, 30, 10, 30), 1: _rect(11, 30, 10, 30), 2: _rect(10, 20, 10, 15)}  # frame 2: IoU far below 0.5
    v = vote(inst, kfs)
    assert v.views == 2
    assert v.concept_scores == pytest.approx({"chair": 1.6})
    options = candidates_for(inst, v)
    assert [e.en for e in options] == ["chair"]


def test_candidates_size_gate_rejects_wall_shaped_cluster_and_keeps_order():
    inst, _ = _inst(1, [0, 0, 0], [2.5, 2.6, 0.1])  # a wall slab
    v = Vote({"cabinet": 3.0, "door": 1.0}, 5)
    assert candidates_for(inst, v) == []
    chair, _ = _inst(2, [0, 0, 0], [0.5, 0.9, 0.45])
    v = Vote({"table": 0.5, "chair": 2.0, "armchair": 1.0, "stool": 0.2, "potted plant": 0.1}, 5)
    names = [e.en for e in candidates_for(chair, v)]
    # with the 0.1 m tolerance armchair and table (longest side >= 0.6) scrape in; stool (h <= 0.8) does not; top 3 by score
    assert names == ["chair", "armchair", "table"]


def test_parse_answer_strips_punctuation_but_needs_an_exact_option():
    opts = [entry("chair"), entry("door")]
    assert parse_answer("「椅子」", opts).en == "chair"
    assert parse_answer("椅子。", opts).en == "chair"
    assert parse_answer("这是椅子", opts) is None
    assert parse_answer(label.UNSURE, opts) is None


def _room(walls=True, floor=0.0):
    ws = []
    if walls:
        # 4 x 5 m box, inward normals
        ws = [
            Wall(1, np.array([0.0, 0.0, 1.0]), 2.5, np.array([1.0, 0.0, 0.0]), (-2.0, 2.0, 0.0, 2.6)),
            Wall(2, np.array([0.0, 0.0, -1.0]), 2.5, np.array([1.0, 0.0, 0.0]), (-2.0, 2.0, 0.0, 2.6)),
            Wall(3, np.array([1.0, 0.0, 0.0]), 2.0, np.array([0.0, 0.0, 1.0]), (-2.5, 2.5, 0.0, 2.6)),
            Wall(4, np.array([-1.0, 0.0, 0.0]), 2.0, np.array([0.0, 0.0, 1.0]), (-2.5, 2.5, 0.0, 2.6)),
        ]
    return Room(floor, 2.6 if floor is not None else None, ws)


def _scene(instances_pts):
    """Stack instance point sets into one means array and fill gaussian_idx."""
    means, start = [], 0
    for inst, pts in instances_pts:
        inst.gaussian_idx = np.arange(start, start + len(pts))
        means.append(pts)
        start += len(pts)
    return np.concatenate(means)


def test_harmony_keeps_touching_chairs_and_drops_a_table_chunk():
    chair_a, pa = _inst(1, [0.0, 0.0, 0.0], [0.5, 0.9, 0.5])
    chair_b, pb = _inst(2, [0.5, 0.0, 0.0], [1.0, 0.9, 0.5], seed=1)  # touching, IoU 0
    desk, pd = _inst(3, [-1.5, 0.0, 1.0], [0.0, 0.75, 1.8], n=3000, seed=2)
    chunk, pc = _inst(4, [-1.0, 0.70, 1.2], [-0.5, 0.75, 1.5], n=200, seed=3)  # a piece of the desk top
    pc = pd[(pd[:, 1] > 0.70) & (pd[:, 0] > -1.0) & (pd[:, 0] < -0.5) & (pd[:, 2] > 1.2) & (pd[:, 2] < 1.5)]
    book, pk = _inst(5, [-1.0, 0.76, 1.2], [-0.7, 0.80, 1.4], n=100, seed=4)  # lies on the desk, shares nothing
    means = _scene([(chair_a, pa), (chair_b, pb), (desk, pd), (chunk, pc), (book, pk)])
    labeled = [
        Labeled(chair_a, entry("chair"), "floor", 1.0, Vote()),
        Labeled(chair_b, entry("chair"), "floor", 1.0, Vote()),
        Labeled(desk, entry("desk"), "floor", 1.0, Vote()),
        Labeled(chunk, entry("book"), "on:3", 1.0, Vote()),
        Labeled(book, entry("book"), "on:3", 1.0, Vote()),
    ]
    kept = harmony_filter(labeled, means, _room())
    assert [k.inst.cid for k in kept] == [1, 2, 3, 5]


def test_harmony_furniture_overlap_keeps_the_larger_and_outside_walls_are_dropped():
    big, pbig = _inst(1, [0.0, 0.0, 0.0], [1.6, 0.75, 0.8], n=1000)
    small, psmall = _inst(2, [0.2, 0.0, 0.1], [1.4, 0.7, 0.7], n=500, seed=1)  # inside the big one
    outside, pout = _inst(3, [3.0, 0.0, 0.0], [3.5, 0.9, 0.5], seed=2)  # beyond wall 3 (x = 2)
    means = _scene([(big, pbig), (small, psmall), (outside, pout)])
    labeled = [Labeled(big, entry("table"), "floor", 1.0, Vote()), Labeled(small, entry("desk"), "floor", 1.0, Vote()),
               Labeled(outside, entry("chair"), "floor", 1.0, Vote())]
    assert [k.inst.cid for k in harmony_filter(labeled, means, _room())] == [1]
    # without walls nothing is "outside"
    assert [k.inst.cid for k in harmony_filter(labeled, means, _room(walls=False))] == [1, 3]


def test_harmony_drops_a_tall_wall_flush_slab_unless_door_or_window():
    slab, ps = _inst(1, [-1.0, 0.0, -2.5 + 0.0], [0.0, 2.0, -2.5 + 0.05], n=800)  # flush with wall 1 (z = -2.5)
    means = _scene([(slab, ps)])
    assert harmony_filter([Labeled(slab, entry("cabinet"), "wall:1", 1.0, Vote())], means, _room()) == []
    assert len(harmony_filter([Labeled(slab, entry("door"), "wall:1", 1.0, Vote())], means, _room())) == 1


def _frames(tmp_path, n):
    out = []
    for i in range(n):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (LW * 4, LH * 4), (120, 120, 120)).save(p)
        out.append(p)
    return out


def _viewmats(n):
    vms = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        t = i * 0.5
        vms[i, 0, 0] = vms[i, 2, 2] = np.cos(t)
        vms[i, 0, 2] = np.sin(t)
        vms[i, 2, 0] = -np.sin(t)
    return vms


def test_label_instances_end_to_end_with_fake_vlm(tmp_path):
    kfs = [_kf(i, [(1, (10, 30, 10, 30), {"chair": 0.9}), (2, (40, 55, 40, 75), {"table": 0.8, "desk": 0.6})]) for i in range(4)]
    chair, pc = _inst(1, [0.0, 0.0, 0.0], [0.5, 0.9, 0.45])
    table, pt = _inst(2, [-1.5, 0.0, 1.0], [-0.1, 0.75, 1.8], n=2000, seed=1)
    ghost, pg = _inst(3, [1.0, 0.0, 1.0], [1.4, 0.4, 1.4], seed=2)  # masks match in only 2 frames
    chair.frame_masks = {i: _rect(10, 30, 10, 30) for i in range(4)}
    table.frame_masks = {i: _rect(40, 55, 40, 75) for i in range(4)}
    ghost.frame_masks = {0: _rect(10, 30, 10, 30), 1: _rect(10, 30, 10, 30), 2: _rect(0, 2, 0, 2)}
    means = _scene([(chair, pc), (table, pt), (ghost, pg)])
    asked = []

    def ask(img, prompt):
        asked.append((img.size, prompt))
        return "桌子" if "桌子" in prompt else "椅子"

    kept, asks = label_instances([chair, table, ghost], kfs, _room(), means, _frames(tmp_path, 4), _viewmats(4), ask)
    assert asks == 2 and len(asked) == 2
    assert {k.inst.cid: k.entry.en for k in kept} == {1: "chair", 2: "table"}
    by = {k.inst.cid: k for k in kept}
    assert by[1].support == "floor" and by[2].support == "floor"
    assert 0 < by[1].confidence <= 1.0
    assert "高约 0.90 米" in asked[1][1] or "高约 0.90 米" in asked[0][1]
    assert asked[0][0] == (768, 768)  # 2 x 2 grid of 4 views


def test_label_instances_without_floor_still_labels_and_reports_support_none(tmp_path):
    kfs = [_kf(i, [(1, (10, 30, 10, 30), {"chair": 0.9})]) for i in range(3)]
    chair, pc = _inst(1, [0.0, 0.0, 0.0], [0.5, 0.9, 0.45])
    chair.frame_masks = {i: _rect(10, 30, 10, 30) for i in range(3)}
    means = _scene([(chair, pc)])
    kept, _ = label_instances([chair], kfs, Room(None, None, []), means, _frames(tmp_path, 3), _viewmats(3), lambda img, p: "椅子")
    assert len(kept) == 1 and kept[0].support == "none"


def test_unsure_answer_drops_the_instance(tmp_path):
    kfs = [_kf(i, [(1, (10, 30, 10, 30), {"chair": 0.9})]) for i in range(3)]
    chair, pc = _inst(1, [0.0, 0.0, 0.0], [0.5, 0.9, 0.45])
    chair.frame_masks = {i: _rect(10, 30, 10, 30) for i in range(3)}
    means = _scene([(chair, pc)])
    kept, asks = label_instances([chair], kfs, _room(), means, _frames(tmp_path, 3), _viewmats(3), lambda img, p: label.UNSURE)
    assert kept == [] and asks == 1


def test_door_window_geometry_gate():
    room = _room()
    door, pd = _inst(1, [-0.5, 0.0, -2.5], [0.4, 2.0, -2.45], n=600)
    assert label.door_window_ok(door, pd, entry("door"), room)
    floating, pf = _inst(2, [-0.5, 0.5, -2.5], [0.4, 2.5, -2.45], n=600)
    assert not label.door_window_ok(floating, pf, entry("door"), room)
    assert label.door_window_ok(floating, pf, entry("window"), room)
    inside, pi = _inst(3, [-0.5, 0.0, 0.0], [0.4, 2.0, 0.05], n=600)  # not in any wall
    assert not label.door_window_ok(inside, pi, entry("door"), room)


def test_outside_walls_rule_is_skipped_when_walls_are_not_trusted():
    outside, pout = _inst(3, [3.0, 0.0, 0.0], [3.5, 0.9, 0.5], seed=2)
    means = _scene([(outside, pout)])
    labeled = [Labeled(outside, entry("chair"), "floor", 1.0, Vote())]
    assert harmony_filter(labeled, means, _room()) == []
    assert len(harmony_filter(labeled, means, _room(), enforce_walls=False)) == 1


def test_backpack_resting_on_a_sofa_cushion_is_not_part_of_the_sofa():
    rng = np.random.default_rng(7)
    sofa, ps = _inst(1, [0.0, 0.0, 0.0], [2.3, 0.75, 0.8], n=6000)
    seat_top = 0.45
    ps[:, 1] = np.where(rng.random(len(ps)) < 0.4, seat_top + rng.normal(0, 0.004, len(ps)), ps[:, 1])  # a dense seat surface
    pack, pp = _inst(2, [0.8, seat_top, 0.2], [1.15, seat_top + 0.36, 0.55], n=800, seed=8)  # 35 cm backpack standing on the seat
    pp[:, 1] = np.maximum(pp[:, 1], seat_top + 0.002)
    means = _scene([(sofa, ps), (pack, pp)])
    labeled = [Labeled(sofa, entry("sofa"), "floor", 1.0, Vote()), Labeled(pack, entry("backpack"), "on:1", 1.0, Vote())]
    assert [k.inst.cid for k in harmony_filter(labeled, means, _room())] == [1, 2]


def test_mask_match_accepts_sparse_projection_of_a_dense_surface_and_rejects_the_rest():
    from recon3d.objects.label import mask_match

    sam = _rect(10, 30, 10, 40)  # 20 x 30 cells
    sparse = np.zeros((LH, LW), bool)
    sparse[10:30:2, 10:40:2] = True  # every other cell: IoU with sam is only 0.25
    assert mask_match(sparse, sam)
    assert not mask_match(_rect(10, 20, 10, 20), sam)  # a quarter of the mask: coverage too low
    assert not mask_match(_rect(25, 45, 30, 60), sam)  # mostly outside: precision too low
    assert mask_match(sam, sam)


def test_flat_desk_top_is_judged_at_its_height_above_the_floor():
    top, _ = _inst(1, [0.0, 0.70, 0.0], [1.2, 0.75, 0.6])  # a 1.2 x 0.6 m slab 5 cm thick at 0.75 m
    v = Vote({"desk": 10.0, "table": 8.0}, 12)
    assert candidates_for(top, v) == []  # 5 cm tall: no desk
    names = [e.en for e in candidates_for(top, v, floor_y=0.0)]
    assert names[:2] == ["desk", "table"]
    # an item-level slab is not promoted (a book is not a desk)
    book, _ = _inst(2, [0.0, 0.73, 0.0], [0.3, 0.76, 0.2])
    assert candidates_for(book, Vote({"book": 3.0}, 5), floor_y=0.0)[0].en == "book"
    assert [e.en for e in candidates_for(book, Vote({"desk": 3.0}, 5), floor_y=0.0)] == []  # 0.3 m slab: desk needs l >= 0.8


def test_window_gate_falls_back_to_slab_shape_when_walls_are_not_trusted():
    room = _room()
    win, pw = _inst(1, [0.0, 0.9, 0.0], [1.2, 2.0, 0.08], n=600)  # thin vertical slab, sill at 0.9 m, not on any fitted wall
    assert not label.door_window_ok(win, pw, entry("window"), room)  # trusted walls: must be in one
    assert label.door_window_ok(win, pw, entry("window"), room, walls_trusted=False)
    box, pb = _inst(2, [0.0, 0.9, 0.0], [1.2, 2.0, 0.6], n=600)  # 0.6 m thick: a cabinet, not a window
    assert not label.door_window_ok(box, pb, entry("window"), room, walls_trusted=False)
    low, pl = _inst(3, [0.0, 0.0, 0.0], [1.2, 1.1, 0.08], n=600)  # on the floor: not a window
    assert not label.door_window_ok(low, pl, entry("window"), room, walls_trusted=False)
