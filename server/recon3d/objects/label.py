"""Labels for the 3D instances (spec 2026-11-28 §3.5): concept votes from the SAM 3 masks each
instance overlaps, the vocabulary size gate, one VLM confirmation on a grid of the best views, the
door / window geometry gate and the v2 harmony rules. Pure numpy apart from the injected `ask`."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from recon3d.objects import vocab
from recon3d.objects.cluster import Instance
from recon3d.objects.structure import Room
from recon3d.objects.vocab import VocabEntry

log = logging.getLogger(__name__)

UNSURE = "不确定"
PROMPT = (
    "这是同一个室内物体的几张照片。它高约 {h:.2f} 米、最长边约 {l:.2f} 米，{where}。"
    "它是下列哪一个：{options}？只回答其中一个名称；都不是或看不清就回答「不确定」。"
)
WHERE = {"floor": "放在地面上", "on": "放在家具上", "wall": "贴墙", "ceiling": "装在天花板上", "none": "位置不明"}
_STRIP = " \t\r\n「」『』\"'“”‘’。.!！,，、:：;；"

VOTE_MIN_PRECISION = 0.6  # of the instance's projected cells inside the SAM mask
VOTE_MIN_COVERAGE = 0.4  # of the SAM mask's cells within 2 cells of a projected point
MIN_VIEWS = 3
TOP_K = 3
SIZE_TOL_M = 0.1  # heights from Gaussian percentiles run short (thin tops): a 1.75 m door, a 0.46 m bench
BEST_VIEWS = 4
CROP_PAD = 0.2
SUPPORT_GAP_M = 0.1
WALL_BAND_M = 0.15
WALL_FRACTION = 0.6
# harmony rules (v2 §4.3)
FURNITURE_IOU = 0.3
# an item is a piece of a furniture surface when most of its Gaussians sit *in* that surface (1 cm);
# a backpack on a sofa cushion only touches it along a thin contact layer (lab run 11-28)
ITEM_SHARED_FRACTION = 0.6
SHARED_RADIUS_M = 0.01
OUTSIDE_MARGIN_M = 0.3
WALL_SLAB_FRACTION = 0.8
WALL_SLAB_MIN_H = 1.5
DOOR_FLOOR_GAP_M = 0.15
WINDOW_MIN_SILL_M = 0.3

Ask = Callable[[Image.Image, str], str]


@dataclass
class Vote:
    concept_scores: dict[str, float] = field(default_factory=dict)
    views: int = 0


@dataclass
class Labeled:
    inst: Instance
    entry: VocabEntry
    support: str
    confidence: float
    vote: Vote


# ---- votes --------------------------------------------------------------------------------------


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    return inter / int(np.logical_or(a, b).sum())


def mask_match(inst_mask: np.ndarray, sam_mask: np.ndarray, min_precision: float = VOTE_MIN_PRECISION, min_coverage: float = VOTE_MIN_COVERAGE) -> bool:
    """The instance's projected points (a possibly sparse set of cells) belong to this SAM mask when most
    of them fall inside it (precision) and they reach over enough of it (coverage, measured after a
    2-cell dilation so sparse projections of a dense surface still count)."""
    from scipy.ndimage import binary_dilation

    n = int(inst_mask.sum())
    if n == 0 or not sam_mask.any():
        return False
    # one cell of slack on the SAM side: projected points of a small object straddle its mask's edge
    sam_grown = binary_dilation(sam_mask, structure=np.ones((3, 3), bool))
    precision = int((inst_mask & sam_grown).sum()) / n
    if precision < min_precision:
        return False
    grown = binary_dilation(inst_mask, structure=np.ones((3, 3), bool), iterations=2)
    coverage = int((grown & sam_mask).sum()) / int(sam_mask.sum())
    return coverage >= min_coverage


def vote(inst: Instance, keyframes: list, min_iou: float | None = None) -> Vote:
    """Accumulates the concept scores of every SAM 3 mask the instance's projected mask matches
    (mask_match); views = number of keyframes with at least one such mask."""
    v = Vote()
    for i, m in inst.frame_masks.items():
        if not m.any():
            continue
        kf = keyframes[i]
        matched = False
        for info in kf.infos:
            if mask_match(m, kf.labels == info.id):
                matched = True
                for concept, score in info.concepts.items():
                    v.concept_scores[concept] = v.concept_scores.get(concept, 0.0) + float(score)
        if matched:
            v.views += 1
    return v


def size_ok(entry: VocabEntry, size_lwh: tuple[float, float, float], tol: float = SIZE_TOL_M) -> bool:
    l, w, h = size_lwh
    longest = max(l, w)
    return entry.h_min - tol <= h <= entry.h_max + tol and entry.l_min - tol <= longest <= entry.l_max + tol


SLAB_MAX_H = 0.2  # an instance this flat is a top surface seen from above (desk, table, bed)


def candidates_for(inst: Instance, v: Vote, top: int = TOP_K, size_tol_m: float = SIZE_TOL_M, floor_y: float | None = None) -> list[VocabEntry]:
    """Voted vocabulary entries, best score first, that pass the size gate; at most `top`.

    A flat instance (height < SLAB_MAX_H) is usually the visible top of a piece of furniture whose
    legs and sides never became surface points (lab run 11-28: every desk came out as a 1.06 x 0.5 x
    0.05 m slab). With the floor known it is also judged at its height above the floor."""
    l, w, h = inst.size_lwh
    alt = None
    if floor_y is not None and h < SLAB_MAX_H:
        above = float(inst.bbox_max[1]) - floor_y
        if above > h + 0.1:
            alt = (l, w, above)
    scored: list[tuple[float, VocabEntry]] = []
    seen: set[str] = set()
    for concept, score in sorted(v.concept_scores.items(), key=lambda kv: -kv[1]):
        for e in vocab.entries_for_concept(concept):
            if e.en in seen:
                continue
            seen.add(e.en)
            if size_ok(e, inst.size_lwh, size_tol_m) or (alt is not None and e.level == "furniture" and size_ok(e, alt, size_tol_m)):
                scored.append((score, e))
    scored.sort(key=lambda t: -t[0])
    return [e for _, e in scored[:top]]


def confidence(v: Vote, chosen: VocabEntry, options: list[VocabEntry]) -> float:
    def score(e: VocabEntry) -> float:
        return v.concept_scores.get(e.concept, 0.0)

    total = sum(score(e) for e in options)
    return float(score(chosen) / total) if total > 0 else 0.0


# ---- views and crops ----------------------------------------------------------------------------


def best_views(inst: Instance, viewmats, n: int = BEST_VIEWS) -> list[int]:
    """Keyframes with the largest instance mask, picked greedily so the camera directions spread."""
    vm = np.asarray(viewmats.detach().cpu().numpy() if hasattr(viewmats, "detach") else viewmats, dtype=np.float64)
    areas = {i: int(m.sum()) for i, m in inst.frame_masks.items() if m.any()}
    if not areas:
        return []
    ranked = sorted(areas, key=lambda i: -areas[i])
    pool = ranked[: max(n * 4, n)]
    fwd = {i: vm[i][2, :3] / (np.linalg.norm(vm[i][2, :3]) + 1e-9) for i in pool}  # camera z axis in world (row of R)
    chosen = [pool[0]]
    while len(chosen) < n and len(chosen) < len(pool):
        best, best_gap = None, -1.0
        for i in pool:
            if i in chosen:
                continue
            gap = min(1.0 - float(fwd[i] @ fwd[j]) for j in chosen)  # 1 - cos: bigger = more different
            score = gap * areas[i] / areas[pool[0]]
            if score > best_gap:
                best, best_gap = i, score
        chosen.append(best)
    return chosen


def mask_box_full(inst: Instance, keyframes: list, i: int) -> tuple[float, float, float, float] | None:
    m = inst.frame_masks.get(i)
    if m is None or not m.any():
        return None
    ys, xs = np.nonzero(m)
    sy, sx = keyframes[i].label_scale
    return (float(xs.min() * sx), float(ys.min() * sy), float((xs.max() + 1) * sx), float((ys.max() + 1) * sy))


def crop(img: Image.Image, box: tuple[float, float, float, float], pad: float = CROP_PAD) -> Image.Image:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, y0 = max(0, x0 - pad * w), max(0, y0 - pad * h)
    x1, y1 = min(img.width, x1 + pad * w), min(img.height, y1 + pad * h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return img.copy()
    return img.crop((int(x0), int(y0), int(x1), int(y1)))


def crops_for(inst: Instance, frames: list[Path], keyframes: list, view_idxs: list[int], pad: float = CROP_PAD) -> list[Image.Image]:
    out = []
    for i in view_idxs:
        box = mask_box_full(inst, keyframes, i)
        if box is None:
            continue
        with Image.open(frames[i]) as img:
            out.append(crop(img.convert("RGB"), box, pad))
    return out


def grid(images: list[Image.Image], cell: int = 384) -> Image.Image:
    """Up to four crops in a 2 x 2 grid (one row when <= 2), each letterboxed into a cell x cell square."""
    images = list(images)[:4] or [Image.new("RGB", (cell, cell), "white")]
    cols = 1 if len(images) == 1 else 2
    rows = (len(images) + cols - 1) // cols
    out = Image.new("RGB", (cell * cols, cell * rows), "white")
    for k, im in enumerate(images):
        im = im.convert("RGB")
        scale = min(cell / im.width, cell / im.height)
        w, h = max(1, round(im.width * scale)), max(1, round(im.height * scale))
        thumb = im.resize((w, h), Image.BILINEAR)
        out.paste(thumb, ((k % cols) * cell + (cell - w) // 2, (k // cols) * cell + (cell - h) // 2))
    return out


# ---- VLM ----------------------------------------------------------------------------------------


def parse_answer(text: str, options: list[VocabEntry]) -> VocabEntry | None:
    """Exact match on one option's Chinese name after stripping quotes/punctuation; anything else is None."""
    name = (text or "").strip(_STRIP)
    for e in options:
        if name == e.zh:
            return e
    return None


def build_prompt(inst: Instance, support: str, options: list[VocabEntry]) -> str:
    l, w, h = inst.size_lwh
    return PROMPT.format(h=h, l=max(l, w), where=WHERE[vocab.support_kind(support)], options="、".join(e.zh for e in options))


def confirm_once(ask: Ask, inst: Instance, support: str, options: list[VocabEntry], crops: list[Image.Image]) -> VocabEntry | None:
    if not options or not crops:
        return None
    return parse_answer(ask(grid(crops), build_prompt(inst, support, options)), options)


# ---- geometry: support, walls, overlap ----------------------------------------------------------


def wall_fraction(pts: np.ndarray, room: Room) -> tuple[float, int | None]:
    """Largest fraction of the points within WALL_BAND_M of a single wall plane, and that wall's id."""
    best, best_id = 0.0, None
    for w in room.walls:
        frac = float((np.abs(room.wall_distance(pts, w)) < WALL_BAND_M).mean())
        if frac > best:
            best, best_id = frac, w.id
    return best, best_id


def support_of(inst: Instance, pts: np.ndarray, room: Room, furniture: list[Instance]) -> str:
    """floor | ceiling | on:<cid> | wall:<id> | none, in that priority (information only in v3)."""
    bottom, top = float(inst.bbox_min[1]), float(inst.bbox_max[1])
    here = inst.center[None]
    if room.floor_y is not None and abs(bottom - float(room.floor_at(here)[0])) < SUPPORT_GAP_M:
        return "floor"
    if room.ceiling_y is not None and abs(top - float(room.ceiling_at(here)[0])) < SUPPORT_GAP_M:
        return "ceiling"
    cx, cz = inst.center[0], inst.center[2]
    best = None
    for o in furniture:
        if o is inst:
            continue
        gap = bottom - float(o.bbox_max[1])
        if -SUPPORT_GAP_M / 2 <= gap < SUPPORT_GAP_M and o.bbox_min[0] <= cx <= o.bbox_max[0] and o.bbox_min[2] <= cz <= o.bbox_max[2]:
            if best is None or gap < best[0]:
                best = (gap, o.cid)
    if best is not None:
        return f"on:{best[1]}"
    frac, wid = wall_fraction(pts, room)
    if frac >= WALL_FRACTION and wid is not None:
        return f"wall:{wid}"
    return "none"


SLAB_MAX_THICKNESS_M = 0.25


def door_window_ok(inst: Instance, pts: np.ndarray, entry: VocabEntry, room: Room, walls_trusted: bool = True) -> bool:
    """Geometric gate for the structure classes: in a wall, door on the floor, window off the floor.
    When the fitted walls are not trusted (an office whose partitions fooled the fit) "in a wall" is
    replaced by the slab's own shape: a thin vertical surface (lab run 11-28: four VLM-confirmed
    windows were dropped only because the room had one trusted wall)."""
    l, w, h = inst.size_lwh
    if walls_trusted:
        frac, _ = wall_fraction(pts, room)
        if frac < WALL_SLAB_FRACTION:
            return False
    elif w > SLAB_MAX_THICKNESS_M or h < 0.4:
        return False
    l, w, h = inst.size_lwh
    bottom = float(inst.bbox_min[1])
    floor = None if room.floor_y is None else float(room.floor_at(inst.center[None])[0])
    if entry.en == "door":
        if floor is None or bottom - floor >= DOOR_FLOOR_GAP_M:
            return False
        return 1.8 <= h <= 2.4 and 0.6 <= max(l, w) <= 1.2
    if entry.en == "window":
        if floor is not None and bottom - floor < WINDOW_MIN_SILL_M:
            return False
        return 0.4 <= h <= 2.2
    return False


def bbox_iou(a: Instance, b: Instance) -> float:
    lo = np.maximum(a.bbox_min, b.bbox_min)
    hi = np.minimum(a.bbox_max, b.bbox_max)
    inter = float(np.prod(np.clip(hi - lo, 0, None)))
    va = float(np.prod(a.bbox_max - a.bbox_min))
    vb = float(np.prod(b.bbox_max - b.bbox_min))
    union = va + vb - inter
    return inter / union if union > 0 else 0.0


def volume(a: Instance) -> float:
    return float(np.prod(np.clip(a.bbox_max - a.bbox_min, 0, None)))


def shared_fraction(item_pts: np.ndarray, furn_pts: np.ndarray, radius: float = SHARED_RADIUS_M) -> float:
    """Fraction of the item's Gaussians within `radius` of a furniture Gaussian: a chunk of a table's
    own surface shares them, a book lying on the table does not."""
    from scipy.spatial import cKDTree

    if len(item_pts) == 0 or len(furn_pts) == 0:
        return 0.0
    d, _ = cKDTree(furn_pts).query(item_pts, k=1, distance_upper_bound=radius)
    return float(np.isfinite(d).mean())


def harmony_filter(labeled: list[Labeled], means: np.ndarray, room: Room, enforce_walls: bool = True) -> list[Labeled]:
    """v2 §4.3 last gate: furniture IoU > 0.3 keeps the larger; an item sharing most of its Gaussians
    with a furniture piece is part of it; nothing outside the walls (two or more); a tall wall-flush
    slab is a door / window or nothing."""
    keep = list(labeled)
    furniture = sorted([v for v in keep if v.entry.level == "furniture"], key=lambda v: -volume(v.inst))
    dropped: set[int] = set()
    for i, a in enumerate(furniture):
        if id(a) in dropped:
            continue
        for b in furniture[i + 1 :]:
            if id(b) not in dropped and bbox_iou(a.inst, b.inst) > FURNITURE_IOU:
                dropped.add(id(b))
    keep = [v for v in keep if id(v) not in dropped]
    furniture = [v for v in keep if v.entry.level == "furniture"]
    out = []
    for v in keep:
        if v.entry.level == "item":
            pts = means[v.inst.gaussian_idx]
            if any(bbox_iou(v.inst, f.inst) > 0 and shared_fraction(pts, means[f.inst.gaussian_idx]) > ITEM_SHARED_FRACTION for f in furniture):
                continue
        out.append(v)
    keep = out
    if enforce_walls and len(room.walls) >= 2:
        keep = [v for v in keep if bool(room.inside_xz(v.inst.center[None], OUTSIDE_MARGIN_M)[0])]
    keep = [
        v for v in keep
        if v.entry.en in ("door", "window")
        or not (wall_fraction(means[v.inst.gaussian_idx], room)[0] >= WALL_SLAB_FRACTION and v.inst.size_lwh[2] > WALL_SLAB_MIN_H)
    ]
    return keep


# ---- the whole layer -----------------------------------------------------------------------------


def label_instances(
    instances: list[Instance],
    keyframes: list,
    room: Room,
    means: np.ndarray,
    frames: list[Path],
    viewmats,
    ask: Ask,
    *,
    log_fn: Callable[[str], None] | None = None,
    enforce_walls: bool = True,
) -> tuple[list[Labeled], int]:
    """Votes, size gate, one VLM ask per instance (furniture-sized first), door/window geometry,
    supports, harmony. Returns (kept, asks)."""
    say = log_fn or (lambda s: log.info("%s", s))
    asks = 0
    chosen: list[Labeled] = []
    # Debug: RECON3D_OBJECTS_DEBUG=<dir> writes a crop grid and a JSON line for every dropped instance.
    import os as _os

    debug_dir = _os.environ.get("RECON3D_OBJECTS_DEBUG")

    def dump(inst, reason: str, info: dict) -> None:
        if not debug_dir:
            return
        import json as _json

        d = Path(debug_dir)
        d.mkdir(parents=True, exist_ok=True)
        try:
            crops_ = crops_for(inst, frames, keyframes, best_views(inst, viewmats))
        except Exception:  # noqa: BLE001 - debug output only
            crops_ = []
        name = f"{reason}_{inst.cid}.jpg"
        if crops_:
            grid(crops_).save(d / name, quality=85)
        rec = {"cid": int(inst.cid), "reason": reason, "size_lwh": [round(float(x), 2) for x in inst.size_lwh],
               "image": name if crops_ else None, **info}
        with open(d / "dropped.jsonl", "a", encoding="utf-8") as f:
            f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
    order = sorted(instances, key=lambda it: -volume(it))
    for inst in order:
        v = vote(inst, keyframes)
        if v.views < MIN_VIEWS:
            say(f"inst {inst.cid}: {v.views} matched views, dropped")
            dump(inst, "views", {"views": int(v.views), "votes": {k: round(float(s), 2) for k, s in sorted(v.concept_scores.items(), key=lambda kv: -kv[1])[:3]}})
            continue
        options = candidates_for(inst, v, floor_y=None if room.floor_y is None else float(room.floor_at(inst.center[None])[0]))
        l, w, h = inst.size_lwh
        if not options:
            say(f"inst {inst.cid} ({l:.2f}x{w:.2f}x{h:.2f} m, {v.views} views): no candidate passes the size gate; votes {dict(sorted(v.concept_scores.items(), key=lambda kv: -kv[1])[:3])}")
            dump(inst, "sizegate", {"views": int(v.views), "votes": {k: round(float(s), 2) for k, s in sorted(v.concept_scores.items(), key=lambda kv: -kv[1])[:3]}})
            continue
        views = best_views(inst, viewmats)
        crops = crops_for(inst, frames, keyframes, views)
        entry = confirm_once(ask, inst, "none", options, crops)
        asks += 1
        if entry is None:
            say(f"inst {inst.cid} ({l:.2f}x{w:.2f}x{h:.2f} m, {v.views} views, options {[e.zh for e in options]}) -> rejected")
            dump(inst, "vlm", {"views": int(v.views), "options": [e.zh for e in options]})
            continue
        chosen.append(Labeled(inst, entry, "none", confidence(v, entry, options), v))
        say(f"inst {inst.cid} ({l:.2f}x{w:.2f}x{h:.2f} m, {v.views} views, options {[e.zh for e in options]}) -> {entry.zh}")
    # supports need the furniture set; door / window need the walls
    furniture = [c.inst for c in chosen if c.entry.level == "furniture"]
    kept: list[Labeled] = []
    for c in chosen:
        pts = means[c.inst.gaussian_idx]
        if c.entry.level == "structure":
            if not door_window_ok(c.inst, pts, c.entry, room, walls_trusted=enforce_walls):
                say(f"inst {c.inst.cid}: {c.entry.zh} fails the wall geometry, dropped")
                continue
            frac, wid = wall_fraction(pts, room)
            c.support = f"wall:{wid}" if wid is not None else "none"
        else:
            c.support = support_of(c.inst, pts, room, furniture)
        kept.append(c)
    before = len(kept)
    kept = harmony_filter(kept, means, room, enforce_walls=enforce_walls)
    say(f"label: {len(instances)} instances -> {len(chosen)} confirmed, {before - len(kept)} dropped by harmony, {asks} asks")
    return kept, asks
