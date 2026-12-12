"""Two-step object recognition, step 2 (spec: I0 two-step segmentation, 2026-12-12).

Step 1 (the v3.1 pipeline's objects/) is locked. Its Gaussians are turned into a 2 cm voxel occupancy
(voxel -> object / structure id). Step 2 trains nothing: on `--frames` evenly spaced frames SAM 3 is run
with the vocabulary concepts and with class-agnostic prompts ("small object", ...). Every mask is shrunk
by one label cell, pixels at depth jumps of the rendered depth and pixels whose rendered depth disagrees
with the LiDAR depth by more than 5 cm are dropped, and the rest is back-projected with the scene's
rendered expected depth into voxels:
  * mostly on one step-1 object -> an extra view / concept vote for it (a vote for another class is a
    *conflict*, recorded, the label is not changed);
  * mostly on step-1 structure or occupied -> ignored;
  * mostly on free voxels -> an observation of a new candidate.
Observations are merged across frames by voxel overlap. A candidate is accepted when it was seen in at
least 3 frames, its size is plausible, and the VLM confirms it: one of its voted vocabulary classes, or,
with no concept votes, an open-vocabulary name. Each candidate also counts the frames where it was in
view, unoccluded, and not segmented (negative evidence). New objects take the still unassigned Gaussians
within 3 cm of their voxels.

Usage (Recon3D venv; the job dir holds capture.zip, scene.ply, scene.splat, objects/ and, for precise
scenes, poses_cv.npy):
  python scripts/objects_second_pass.py <job_dir> <out_dir> [--frames 600] [--agnostic "small object"]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from recon3d.capture.format import load_capture
from recon3d.capture.poses import gl_to_cv_c2w
from recon3d.config import PROFILES
from recon3d.objects import vocab
from recon3d.objects.label import crop, grid
from recon3d.objects.masks import run_masks, select_keyframes
from recon3d.objects.table import ObjectRecord, write_objects
from recon3d.objects.vision_client import VisionClient
from recon3d.recon.export_splat import SPLAT_DTYPE, load_ply
from recon3d.recon.trainer import _rasterize

VOXEL = 0.02
LIDAR_TOL_M = 0.05
EDGE_REL = 0.05
OWN_FRAC = 0.5  # share of a mask's voxels on one step-1 object to count as a view of it
FREE_FRAC = 0.5  # share on free voxels to count as a new observation
MERGE_OVERLAP = 0.3  # |A n B| / min(|A|, |B|) of dilated voxel sets
MIN_FRAMES = 3
MIN_SIDE_M, MAX_SIDE_M = 0.04, 3.0
ASSIGN_M = 0.03
# Off: on the reviewed 12-05 office it removed 6 wrong but also 3 right objects (a plant, a strip light);
# objects without Gaussians of their own still have their box and evidence photos.
DROP_WITHOUT_GAUSSIANS = False
CLAIM_MARGIN_M = 0.03  # new objects take unassigned or structure Gaussians inside their box grown by this
DUP_OVERLAP = 0.3  # same-label box overlap (of the smaller box) that makes a new object a partial duplicate
LAMP_BELOW_CEILING_M = 0.2  # a lamp this far below the ceiling is a reflection (reviewed 12-05 office: 22 of 31 lamps, all wrong; the 9 right ones sit within 0.11 m)
SYNONYMS = [{"monitor", "tv"}, {"table", "desk"}]
# Easily confused labels: the VLM must pick the label against these alternatives (and 其他 / 杂物).
CONFUSABLE = {"speaker": ["电脑机箱"], "monitor": ["电脑机箱", "杂物"], "tv": ["显示器", "杂物"], "box": ["杂物", "纸袋"],
              "bag": ["杂物"], "keyboard": ["杂物"]}
OPEN_EN = {"电脑机箱": "computer case", "纸袋": "paper bag"}
CHECK_PROMPT = (
    "这是同一个室内物体的几张照片，最长边约 {l:.2f} 米、高约 {h:.2f} 米。它最可能是下列哪一个：{options}？"
    "只回答其中一个名称。"
)
OPEN_PROMPT = (
    "这是同一个室内物体的几张照片，它的最长边约 {l:.2f} 米、高约 {h:.2f} 米。这是什么物体？"
    "用「中文名/english name」的格式回答（名称不超过 6 个汉字）；如果这不是一个独立的物体"
    "（比如是墙面、地面、天花板或某件家具的一部分），或者看不清，就只回答「不确定」。"
)
CONFIRM_PROMPT = (
    "这是同一个室内物体的几张照片。它高约 {h:.2f} 米、最长边约 {l:.2f} 米。"
    "它是下列哪一个：{options}？只回答其中一个名称；都不是或看不清就回答「不确定」。"
)
_STRIP = " \t\r\n「」『』\"'“”‘’。.!！,，、:：;；"


def keys_of(p: np.ndarray) -> np.ndarray:
    ijk = np.floor(p / VOXEL).astype(np.int64) + (1 << 20)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def centers_of(keys: np.ndarray) -> np.ndarray:
    i = (keys >> 42) & ((1 << 21) - 1)
    j = (keys >> 21) & ((1 << 21) - 1)
    k = keys & ((1 << 21) - 1)
    return (np.stack([i, j, k], 1) - (1 << 20) + 0.5) * VOXEL


def dilate(keys: np.ndarray) -> np.ndarray:
    c = centers_of(keys)
    off = np.array([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]) * VOXEL
    return np.unique(keys_of((c[:, None, :] + off[None]).reshape(-1, 3)))


def size_lwh(pts: np.ndarray) -> tuple[float, float, float]:
    """Gravity-aligned box: PCA in the x-z plane for length / width, y extent for height."""
    xz = pts[:, [0, 2]] - pts[:, [0, 2]].mean(0)
    if len(pts) >= 3:
        _, _, vt = np.linalg.svd(xz, full_matrices=False)
        proj = xz @ vt.T
    else:
        proj = xz
    ext = proj.max(0) - proj.min(0) + VOXEL
    h = float(pts[:, 1].max() - pts[:, 1].min() + VOXEL)
    return float(max(ext)), float(min(ext)), h


def fix_boxes(obj_dir: Path, pos: np.ndarray, prev: np.ndarray, max1: int) -> list[dict]:
    """Second-step objects only, ids kept (reviewed 12-05 office: radiator / bin boxes 1-2 m too large, one bin
    split in two).
    1. Robust extent: the object's Gaussians on a 4 cm grid, largest 26-connected component, 2-98 percentile
       box; Gaussians outside it (+2 cm) go back to their pre-claim owner (structure or none).
    2. Same-object merge: same label (or synonym), boxes intersect, and overlap >= 30% of the smaller box or
       centres within 0.3 m -> merged into the earlier object. Touching is not enough (side-by-side desks /
       monitors / radiators; back-to-back monitors 0.24 m apart do not intersect)."""
    from scipy import ndimage

    doc = json.loads((obj_dir / "objects.json").read_text())
    ids = np.fromfile(obj_dir / "objects.bin", "<u2").copy()
    alive = {o["id"] for o in doc["objects"]}
    log: list[dict] = []

    def lwh(p):
        xz = p[:, [0, 2]] - p[:, [0, 2]].mean(0)
        _, _, vt = np.linalg.svd(xz, full_matrices=False)
        pr = xz @ vt.T
        e = np.percentile(pr, 98, 0) - np.percentile(pr, 2, 0)
        return [float(max(e)), float(min(e)), float(np.percentile(p[:, 1], 98) - np.percentile(p[:, 1], 2))]

    objs = sorted(doc["objects"], key=lambda o: o["id"])
    for o in objs:
        if o["id"] <= max1 or o.get("level") == "structure":
            continue
        m = ids == o["id"]
        p = pos[m]
        if len(p) < 10:
            continue
        k = np.floor((p - p.min(0)) / 0.04).astype(int)
        grid = np.zeros(k.max(0) + 1, bool)
        grid[tuple(k.T)] = True
        lab, _ = ndimage.label(grid, structure=np.ones((3, 3, 3)))
        pl = lab[tuple(k.T)]
        q = p[pl == Counter(pl.tolist()).most_common(1)[0][0]]
        lo, hi = np.percentile(q, 2, 0), np.percentile(q, 98, 0)
        inside = np.all((p >= lo - 0.02) & (p <= hi + 0.02), 1)
        out_idx = np.nonzero(m)[0][~inside]
        back = prev[out_idx]
        ids[out_idx] = np.where(np.isin(back, list(alive)) & (back != o["id"]), back, 0)
        old = [round(x, 2) for x in o["size"]]
        o["bbox"] = {"min": [float(x) for x in lo], "max": [float(x) for x in hi]}
        o["center"] = [float(x) for x in q.mean(0)]
        o["size"] = lwh(q)
        o["gaussian_count"] = int((ids == o["id"]).sum())
        if max(old) > 1.2 * max(o["size"]) + 0.05:
            log.append({"id": o["id"], "label": o["label"], "fix": "box", "old_size": old, "new_size": [round(x, 2) for x in o["size"]]})

    def ovl(x, y):
        lo = np.maximum(x["bbox"]["min"], y["bbox"]["min"]); hi = np.minimum(x["bbox"]["max"], y["bbox"]["max"])
        inter = float(np.prod(np.clip(hi - lo, 0, None)))
        vx = float(np.prod(np.subtract(x["bbox"]["max"], x["bbox"]["min"]))); vy = float(np.prod(np.subtract(y["bbox"]["max"], y["bbox"]["min"])))
        return inter / max(min(vx, vy), 1e-12)

    keep: list[dict] = []
    for o in objs:
        if o["id"] > max1 and o.get("level") != "structure":
            tgt = next((t for t in keep if t.get("level") != "structure"
                        and (t["label"] == o["label"] or any({t["label"], o["label"]} <= s_ for s_ in SYNONYMS))
                        and ovl(t, o) > 0
                        and (ovl(t, o) >= 0.3 or float(np.linalg.norm(np.subtract(t["center"], o["center"]))) < 0.3)), None)
            if tgt is not None:
                ids[ids == o["id"]] = tgt["id"]
                tgt["views"] = int(tgt.get("views", 0) + o.get("views", 0))
                tgt["bbox"] = {"min": [float(x) for x in np.minimum(tgt["bbox"]["min"], o["bbox"]["min"])],
                               "max": [float(x) for x in np.maximum(tgt["bbox"]["max"], o["bbox"]["max"])]}
                q = pos[ids == tgt["id"]]
                if len(q) >= 10:
                    tgt["center"] = [float(x) for x in q.mean(0)]
                    tgt["size"] = lwh(q)
                tgt["gaussian_count"] = int(len(q))
                (obj_dir / "thumbs" / f"{o['id']}.jpg").unlink(missing_ok=True)
                log.append({"id": o["id"], "label": o["label"], "fix": "merged_into", "into": tgt["id"]})
                continue
        keep.append(o)
    doc["objects"] = keep
    (obj_dir / "objects.json").write_text(json.dumps(doc, ensure_ascii=False))
    ids.astype("<u2").tofile(obj_dir / "objects.bin")
    zp = obj_dir.parent / "objects.zip"  # write_objects zipped the table before these fixes
    if zp.exists():
        zp.unlink()
        shutil.make_archive(str(zp.with_suffix("")), "zip", obj_dir)
    return log


PLANT_GROUP = {"plant", "potted plant"}
SEAT_GROUP = {"sofa", "armchair", "coffee table", "stool", "bench"}
SOFA_PROMPT = (
    "这几张照片里，红框标出的是同一片区域（长约 {l:.1f} 米、宽约 {w:.1f} 米）。框里是一张完整的沙发（包括 L 型、转角沙发），"
    "还是几件独立的家具（比如扶手椅、茶几、凳子）？只回答「一张沙发」或「几件家具」。"
)


def _project_box(lo, hi, w2c, f, W, H):
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    q = corners @ w2c[:3, :3].T + w2c[:3, 3]
    if (q[:, 2] <= 0.2).any():
        return None
    u = f.fx * q[:, 0] / q[:, 2] + f.cx
    v = f.fy * q[:, 1] / q[:, 2] + f.cy
    x0, y0, x1, y1 = u.min(), v.min(), u.max(), v.max()
    vis = (min(x1, W) - max(x0, 0)) * (min(y1, H) - max(y0, 0)) / max((x1 - x0) * (y1 - y0), 1e-9)
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H or vis < 0.85:
        return None
    return float(x0), float(y0), float(x1), float(y1)


def composite_fix(obj_dir: Path, pos: np.ndarray, cap, c2w_all: np.ndarray, client, tmp: Path) -> list[dict]:
    """Amorphous / composite objects (reviewed 1811 scene: plants cut into pieces, an L-shaped sofa split into
    an 'armchair' and a 'coffee table'). Ids kept.
    1. Flat 'plant' (longest side > 0.5 m, thinner than 0.1 m): a picture or a reflection -> removed.
    2. Plant pieces whose boxes touch (gap < 0.1 m) -> merged into the one seen in more views.
    3. Seating pieces (sofa / armchair / coffee table / stool / bench) touching each other (gap < 0.15 m) whose
       union is longer than 1.2 m and lower than 1.1 m: the VLM sees the union boxed on up to 4 frames and is
       asked whether it is one sofa; if so they merge into one sofa."""
    from PIL import ImageDraw

    doc = json.loads((obj_dir / "objects.json").read_text())
    ids = np.fromfile(obj_dir / "objects.bin", "<u2").copy()
    log: list[dict] = []
    W, H = cap.manifest.image_width, cap.manifest.image_height

    def lwh(p):
        xz = p[:, [0, 2]] - p[:, [0, 2]].mean(0)
        _, _, vt = np.linalg.svd(xz, full_matrices=False)
        pr = xz @ vt.T
        e = np.percentile(pr, 98, 0) - np.percentile(pr, 2, 0)
        return [float(max(e)), float(min(e)), float(np.percentile(p[:, 1], 98) - np.percentile(p[:, 1], 2))]

    def gap(x, y):
        return max(0.0, float(max(np.subtract(x["bbox"]["min"], y["bbox"]["max"]).max(), np.subtract(y["bbox"]["min"], x["bbox"]["max"]).max())))

    def merge(keep_o, drops, label=None):
        for d in drops:
            ids[ids == d["id"]] = keep_o["id"]
            keep_o["views"] = int(keep_o.get("views", 0) + d.get("views", 0))
            keep_o["bbox"] = {"min": [float(x) for x in np.minimum(keep_o["bbox"]["min"], d["bbox"]["min"])],
                              "max": [float(x) for x in np.maximum(keep_o["bbox"]["max"], d["bbox"]["max"])]}
            (obj_dir / "thumbs" / f"{d['id']}.jpg").unlink(missing_ok=True)
        q = pos[ids == keep_o["id"]]
        if len(q) >= 10:
            keep_o["center"] = [float(x) for x in q.mean(0)]
            keep_o["size"] = lwh(q)
        keep_o["gaussian_count"] = int(len(q))
        if label:
            keep_o["label"], keep_o["label_zh"], keep_o["level"] = label[0], label[1], "furniture"

    objs = [o for o in doc["objects"]]
    keep = []
    for o in objs:
        if o.get("level") != "structure" and o["label"] in PLANT_GROUP and max(o["size"]) > 0.5 and sorted(o["size"][:2])[0] < 0.1:
            ids[ids == o["id"]] = 0
            log.append({"id": o["id"], "label": o["label"], "fix": "flat_plant_removed"})
            continue
        keep.append(o)
    objs = keep
    changed = True
    while changed:
        changed = False
        for x in objs:
            if x.get("level") == "structure" or x["label"] not in PLANT_GROUP:
                continue
            y = next((y for y in objs if y is not x and y.get("level") != "structure" and y["label"] in PLANT_GROUP and gap(x, y) < 0.1), None)
            if y is None:
                continue
            k, d = (x, y) if x.get("views", 0) >= y.get("views", 0) else (y, x)
            merge(k, [d])
            objs.remove(d)
            log.append({"id": d["id"], "label": d["label"], "fix": "plant_merged_into", "into": k["id"]})
            changed = True
            break
    # seating groups: connected components of touching seating pieces
    seats = [o for o in objs if o.get("level") != "structure" and o["label"] in SEAT_GROUP]
    seen: set[int] = set()
    for o in seats:
        if o["id"] in seen:
            continue
        comp, stack = [], [o]
        while stack:
            c = stack.pop()
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            comp.append(c)
            stack += [s_ for s_ in seats if s_["id"] not in seen and gap(c, s_) < 0.15]
        if len(comp) < 2:
            continue
        lo = np.min([c["bbox"]["min"] for c in comp], 0); hi = np.max([c["bbox"]["max"] for c in comp], 0)
        ext = hi - lo
        if max(ext[0], ext[2]) < 1.2 or ext[1] > 1.1:
            continue
        views = []
        for i in range(0, len(cap.frames), 3):
            f = cap.frames[i]
            b = _project_box(lo, hi, np.linalg.inv(c2w_all[i]), f, W, H)
            if b is not None:
                views.append(((b[2] - b[0]) * (b[3] - b[1]), i, b))
        views.sort(reverse=True)
        picks, used = [], []
        for area, i, b in views:
            if all(abs(i - j) > 40 for j in used):
                picks.append((i, b)); used.append(i)
            if len(picks) == 4:
                break
        if not picks:
            continue
        crops = []
        for i, b in picks:
            with Image.open(cap.root / cap.frames[i].image) as im:
                im = im.convert("RGB")
                ImageDraw.Draw(im).rectangle(b, outline=(255, 0, 0), width=5)
                crops.append(crop(im, b, 0.25))
        gp = tmp / f"sofa_{o['id']}.jpg"
        grid(crops).save(gp, quality=90)
        ans = client.ask(gp, SOFA_PROMPT.format(l=max(ext[0], ext[2]), w=min(ext[0], ext[2]))).strip(_STRIP)
        members = [c["id"] for c in comp]
        if "一张沙发" in ans:
            k = max(comp, key=lambda c: c.get("views", 0))
            rest = [c for c in comp if c is not k]
            merge(k, rest, ("sofa", "沙发"))
            for d in rest:
                objs.remove(d)
            log.append({"id": k["id"], "fix": "sofa_group_merged", "members": members, "vlm": ans})
        else:
            log.append({"id": o["id"], "fix": "sofa_group_kept", "members": members, "vlm": ans})
    doc["objects"] = objs
    (obj_dir / "objects.json").write_text(json.dumps(doc, ensure_ascii=False))
    ids.astype("<u2").tofile(obj_dir / "objects.bin")
    return log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--agnostic", nargs="*", default=["small object"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--rules", choices=["v4", "v41", "v43", "v44"], default="v44",
                    help="v44 (default): v43 plus plant fragment merging / flat-plant removal and the sofa-group VLM "
                         "check (splitting over-sized candidates per concept was tried for an L-shaped sofa and dropped: "
                         "1811 scene, 11 reviewed-right objects lost, 42 unreviewed fragments added, sofa still missing); v43 (reviewed 12-05 office): step-1 R1/R2, lamp height, duplicates, structure "
                         "claiming, then robust boxes and same-object merging; v41: v43 without the box step plus "
                         "the confusable-label VLM check; v4: none")
    ap.add_argument("--cache", help="pickle of the masks / observations stage: written after a full run, read instead of "
                                     "running SAM 3 again when it exists (for tuning the later stages)")
    ap.add_argument("--post-only", action="store_true",
                    help="skip SAM 3 / candidates: copy job_dir/objects to out_dir/objects and run only the v44 "
                         "composite steps (plants, sofa groups) on it")
    a = ap.parse_args()
    t_all = time.monotonic()
    job, out = a.job_dir, a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    prof = PROFILES["server"]
    ck = str(prof.objects_sam3_checkpoint).replace("/Recon3D-iphone-lidar/", "/Recon3D/")
    timings = {}
    log_lines: list[str] = []

    def say(s: str) -> None:
        print(s, flush=True)
        log_lines.append(s)

    # ---- step 1, locked ------------------------------------------------------------------------
    doc = json.loads((job / "objects" / "objects.json").read_text())
    objs1 = doc["objects"]
    by_id = {o["id"]: o for o in objs1}
    ids1 = np.fromfile(job / "objects" / "objects.bin", "<u2").copy()
    spl = np.frombuffer((job / "scene.splat").read_bytes(), dtype=SPLAT_DTYPE)
    spos = spl["pos"].astype(np.float64)
    assert len(spos) == len(ids1)
    removed1 = []
    if a.rules in ("v41", "v43", "v44"):
        # R1 / R2 (reviewed 12-05 office: 6 of 14 wrong objects, 0 of 45 right ones): a monitor / tv on the
        # floor, or thicker than 0.3 m and seen in fewer than 20 views, is not a screen.
        keep1 = []
        for o in objs1:
            if o.get("level") != "structure" and o["label"] in ("monitor", "tv"):
                th = sorted(o.get("size", [0, 0, 0])[:2])[0]
                if o.get("support") == "floor" or (th > 0.3 and o.get("views", 0) < 20):
                    removed1.append({"id": o["id"], "label": o["label"], "rule": "R1 floor" if o.get("support") == "floor" else "R2 thick"})
                    ids1[ids1 == o["id"]] = 0
                    continue
            keep1.append(o)
        objs1 = keep1
        by_id = {o["id"]: o for o in objs1}
        print(f"step-1 rules removed {len(removed1)}: {removed1}")
    occ_keys = keys_of(spos[ids1 > 0])
    occ_ids = ids1[ids1 > 0]
    order = np.argsort(occ_keys, kind="stable")
    occ_keys, occ_ids = occ_keys[order], occ_ids[order]
    uk, start = np.unique(occ_keys, return_index=True)
    # majority id per voxel
    vox_id = np.empty(len(uk), np.int32)
    for n, (s0, s1) in enumerate(zip(start, list(start[1:]) + [len(occ_keys)])):
        vox_id[n] = np.bincount(occ_ids[s0:s1]).argmax()
    is_struct = {o["id"]: o.get("level") == "structure" for o in objs1}
    say(f"step 1: {len(objs1)} records, {len(uk)} occupied 2 cm voxels")

    def lookup1(keys: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(uk, keys).clip(0, len(uk) - 1)
        hit = uk[pos] == keys
        return np.where(hit, vox_id[pos], 0)

    offs = [(0, 0, 0)] + [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]

    def lookup(keys: np.ndarray) -> np.ndarray:
        """Step-1 id of the voxel or, failing that, of a 26-neighbour: Gaussian centres sit a voxel or so
        off the rendered surface, so an exact-voxel test would call most of a step-1 object free."""
        out = np.zeros(len(keys), np.int32)
        for dx, dy, dz in offs:
            todo = out == 0
            if not todo.any():
                break
            kk = keys[todo] + (dx << 42) + (dy << 21) + dz
            out[todo] = lookup1(kk)
        return out

    # ---- frames, depth, masks ------------------------------------------------------------------
    t0 = time.monotonic()
    td = tempfile.mkdtemp(prefix="pass2-")
    try:
        cap = load_capture(job / "capture.zip", Path(td) / "cap")
        n_all = len(cap.frames)
        pp = job / "poses_cv.npy"
        c2w_all = np.load(pp) if pp.is_file() else np.stack([gl_to_cv_c2w(f.pose) for f in cap.frames])
        fidx = select_keyframes(n_all, a.frames)
        frames = [cap.root / cap.frames[i].image for i in fidx]
        W, H = cap.manifest.image_width, cap.manifest.image_height
        client = VisionClient()
        free_gb = client.load(Path(ck), prof.objects_vlm, prof.objects_vlm_4bit)
        say(f"vision sidecar up ({free_gb:.1f} GB free)")
        if a.post_only:
            if (out / "objects").exists():
                shutil.rmtree(out / "objects")
            shutil.copytree(job / "objects", out / "objects")
            comp = composite_fix(out / "objects", spos, cap, c2w_all, client, Path(td))
            (out / "composite_fixes.json").write_text(json.dumps(comp, ensure_ascii=False, indent=1))
            say(f"post-only composite fixes: {comp}")
            return
        cache = Path(a.cache) if a.cache else None
        if cache is not None and cache.is_file():
            import pickle

            with open(cache, "rb") as fh:
                st = pickle.load(fh)
            obs, votes1, views1, conflicts, frame_depth = st["obs"], st["votes1"], st["views1"], st["conflicts"], st["frame_depth"]
            n_struct, n_occ, n_small = st["counts"]
            timings.update(st["timings"])
            say(f"loaded masks / observations from {cache}: {len(obs)} new observations")
        else:
            km_c = run_masks(client, frames, Path(td) / "c", vocab.concepts(), threshold=a.threshold)
            timings["masks_concepts_s"] = round(time.monotonic() - t0, 1)
            t1 = time.monotonic()
            km_a = {p: run_masks(client, frames, Path(td) / ("a_" + p.replace(" ", "_")), [p], threshold=a.threshold) for p in a.agnostic}
            timings["masks_agnostic_s"] = round(time.monotonic() - t1, 1)
            say(f"masks: {len(frames)} frames, {sum(len(k.infos) for k in km_c)} concept masks, "
                + ", ".join(f"{sum(len(k.infos) for k in v)} '{p}'" for p, v in km_a.items()))

            t1 = time.monotonic()
            splats = load_ply(job / "scene.ply", "cuda")
            params = {k: getattr(splats, k) for k in ("means", "quats", "scales", "opacities", "sh0", "shN")}
            obs: list[dict] = []  # new-candidate observations
            votes1: dict[int, Counter] = defaultdict(Counter)
            views1: dict[int, set] = defaultdict(set)
            conflicts: list[dict] = []
            n_struct = n_occ = n_small = 0
            frame_depth: dict[int, tuple] = {}
            for k, i in enumerate(fidx):
                lh, lw = km_c[k].labels.shape
                sx, sy = lw / W, lh / H
                fr = cap.frames[i]
                K = torch.tensor([[fr.fx * sx, 0, fr.cx * sx], [0, fr.fy * sy, fr.cy * sy], [0, 0, 1]], dtype=torch.float32, device="cuda")
                vm = torch.linalg.inv(torch.from_numpy(c2w_all[i]).float().cuda())[None]
                with torch.no_grad():
                    ed = _rasterize(params, vm, K[None], lw, lh, 0, "ED")[0][0, ..., 0].cpu().numpy()
                # LiDAR at the label grid (nearest)
                lid = None
                if fr.depth is not None:
                    with Image.open(cap.root / fr.depth) as im:
                        d = np.asarray(im, dtype=np.float32) / 1000.0
                    dh, dw = d.shape
                    vs = np.minimum(((np.arange(lh) + 0.5) * dh / lh).astype(int), dh - 1)
                    us = np.minimum(((np.arange(lw) + 0.5) * dw / lw).astype(int), dw - 1)
                    lid = d[vs][:, us]
                ok = ed > 0.1
                pad = np.pad(ed, 1, mode="edge")
                jump = np.max(np.abs(np.stack([pad[1:-1, 2:], pad[1:-1, :-2], pad[2:, 1:-1], pad[:-2, 1:-1]]) - ed), 0)
                ok &= jump <= EDGE_REL * ed
                if lid is not None:
                    ok &= ~((lid > 0) & (np.abs(lid - ed) > LIDAR_TOL_M))
                Kn = K.cpu().numpy()
                frame_depth[k] = (ed, Kn, lh, lw)
                vv, uu = np.mgrid[0:lh, 0:lw]
                for src, km in [("concept", km_c[k])] + [(p, v[k]) for p, v in km_a.items()]:
                    for m in km.infos:
                        mk = km.labels == m.id
                        if mk.sum() < 4:
                            continue
                        # Shrink by one label cell (boundary cells mix two surfaces) unless that leaves too little:
                        # small items are only a few cells at the label resolution.
                        er = mk & np.roll(mk, 1, 0) & np.roll(mk, -1, 0) & np.roll(mk, 1, 1) & np.roll(mk, -1, 1)
                        if er.sum() < 6:
                            er = mk
                        sel = er & ok
                        if sel.sum() < 3:
                            sel = er & (ed > 0.1)  # keep the depth-jump cells of tiny masks
                        if sel.sum() < 3:
                            n_small += 1
                            continue
                        z = ed[sel].astype(np.float64)
                        x = (uu[sel] + 0.5 - Kn[0, 2]) / Kn[0, 0] * z
                        y = (vv[sel] + 0.5 - Kn[1, 2]) / Kn[1, 1] * z
                        pw = np.stack([x, y, z], 1) @ c2w_all[i][:3, :3].T + c2w_all[i][:3, 3]
                        keys = np.unique(keys_of(pw))
                        hit = lookup(keys)
                        concepts = {c: s for c, s in m.concepts.items()} if src == "concept" else {}
                        nz = hit[hit > 0]
                        if len(nz):
                            top, cnt = Counter(nz.tolist()).most_common(1)[0]
                        else:
                            top, cnt = 0, 0
                        if top and cnt >= OWN_FRAC * len(keys):
                            if is_struct.get(top):
                                n_struct += 1
                                continue
                            views1[top].add(int(i))
                            for c in concepts:
                                ents = [e.en for e in vocab.entries_for_concept(c)]
                                votes1[top][c] += 1
                                if by_id[top]["label"] not in ents:
                                    syn = {by_id[top]["label"], c} in ({"monitor", "tv"}, {"table", "desk"})
                                    conflicts.append({"object": top, "label": by_id[top]["label"], "frame": int(i), "concept": c, "synonym": syn})
                            continue
                        free = keys[hit == 0]
                        if len(free) < FREE_FRAC * len(keys):
                            n_occ += 1
                            continue
                        obs.append({"frame": int(i), "k": k, "src": src, "concepts": concepts, "keys": free,
                                    "box": tuple(float(v) for v in m.box), "area": int(m.area)})
            timings["backproject_s"] = round(time.monotonic() - t1, 1)
            say(f"masks -> {sum(len(v) for v in views1.values())} extra views of step-1 objects, {len(conflicts)} conflicting votes, "
                f"{n_struct} on structure, {n_occ} on occupied voxels, {n_small} too small, {len(obs)} new observations")
            if cache is not None:
                import pickle

                with open(cache, "wb") as fh:
                    pickle.dump({"obs": obs, "votes1": dict(votes1), "views1": dict(views1), "conflicts": conflicts,
                                 "frame_depth": frame_depth, "counts": (n_struct, n_occ, n_small), "timings": dict(timings)}, fh)

        # ---- merge observations --------------------------------------------------------------
        t1 = time.monotonic()
        dil = [dilate(o["keys"]) for o in obs]
        parent = list(range(len(obs)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        owner: dict[int, list[int]] = defaultdict(list)
        for n, d in enumerate(dil):
            for kk in d.tolist():
                owner[kk].append(n)
        pair = Counter()
        for lst in owner.values():
            if 1 < len(lst) < 200:
                for x in range(len(lst)):
                    for y in range(x + 1, len(lst)):
                        pair[(lst[x], lst[y])] += 1
        for (x, y), c in pair.items():
            if c >= MERGE_OVERLAP * min(len(dil[x]), len(dil[y])):
                rx, ry = find(x), find(y)
                if rx != ry:
                    parent[rx] = ry
        groups: dict[int, list[int]] = defaultdict(list)
        for n in range(len(obs)):
            groups[find(n)].append(n)
        timings["merge_s"] = round(time.monotonic() - t1, 1)

        # ---- candidates ----------------------------------------------------------------------
        cands = []
        for g in groups.values():
            fr_set = {obs[n]["frame"] for n in g}
            kc = Counter()
            for n in g:
                kc.update(obs[n]["keys"].tolist())
            keys = np.array([kk for kk, c in kc.items() if c >= 2] if len(g) >= 2 else list(kc), dtype=np.int64)
            if len(keys) == 0:
                keys = np.array(list(kc), dtype=np.int64)
            pts = centers_of(keys)
            l, w, h = size_lwh(pts)
            cv = Counter()
            for n in g:
                for c, s in obs[n]["concepts"].items():
                    cv[c] += s
            cands.append({"obs": g, "frames": sorted(fr_set), "keys": keys, "center": pts.mean(0), "size": (l, w, h),
                          "bmin": pts.min(0) - VOXEL / 2, "bmax": pts.max(0) + VOXEL / 2, "concepts": cv,
                          "srcs": Counter(obs[n]["src"] for n in g)})
        say(f"{len(obs)} observations -> {len(cands)} candidates; {sum(len(c['frames']) >= MIN_FRAMES for c in cands)} seen in >= {MIN_FRAMES} frames")

        # negative evidence: in view, centre unoccluded, not observed
        for c in cands:
            seen = set(c["frames"])
            neg = 0
            for k, i in enumerate(fidx):
                if int(i) in seen:
                    continue
                ed, Kn, lh, lw = frame_depth[k]
                w2c = np.linalg.inv(c2w_all[i])
                q = c["center"] @ w2c[:3, :3].T + w2c[:3, 3]
                if q[2] < 0.2:
                    continue
                u, v = Kn[0, 0] * q[0] / q[2] + Kn[0, 2], Kn[1, 1] * q[1] / q[2] + Kn[1, 2]
                if not (0 <= u < lw and 0 <= v < lh):
                    continue
                if ed[int(v), int(u)] + 0.05 >= q[2]:
                    neg += 1
            c["negatives"] = neg

        # ---- accept: frames, size, VLM -----------------------------------------------------
        t1 = time.monotonic()
        accepted, rejected = [], []
        asks = 0
        for c in sorted(cands, key=lambda c: -len(c["frames"])):
            l, w, h = c["size"]
            why = None
            if len(c["frames"]) < MIN_FRAMES:
                why = "frames"
            elif max(l, w, h) > MAX_SIDE_M or max(l, w, h) < MIN_SIDE_M:
                why = "size"
            if why:
                rejected.append((c, why, None))
                continue
            best = sorted(c["obs"], key=lambda n: -obs[n]["area"])
            picks, used = [], set()
            for n in best:
                if obs[n]["frame"] in used:
                    continue
                used.add(obs[n]["frame"])
                picks.append(n)
                if len(picks) == 4:
                    break
            crops = []
            for n in picks:
                with Image.open(frames[obs[n]["k"]]) as im:
                    crops.append(crop(im.convert("RGB"), obs[n]["box"]))
            gimg = grid(crops)
            gp = Path(td) / f"cand_{len(accepted) + len(rejected)}.jpg"
            gimg.save(gp, quality=90)
            c["grid"] = gimg
            ents = []
            for con, _ in c["concepts"].most_common(3):
                ents += vocab.entries_for_concept(con)
            if ents and all(e.level == "structure" for e in ents):
                # doors / windows belong to step 1's structure (glass also defeats the rendered depth)
                rejected.append((c, "structure", None))
                continue
            ents = [e for e in ents if e.level != "structure"]
            sized = [e for e in ents if e in vocab.candidates((l, w, h), "none", e.level)]
            if sized:
                prompt = CONFIRM_PROMPT.format(h=h, l=max(l, w), options="、".join(e.zh for e in sized))
                ans = client.ask(gp, prompt).strip(_STRIP)
                asks += 1
                hit = next((e for e in sized if e.zh == ans), None)
                if hit:
                    accepted.append((c, hit.en, hit.zh, hit.level, ans))
                    continue
                # fall through to the open question when the vocabulary answer fails
            ans = client.ask(gp, OPEN_PROMPT.format(h=h, l=max(l, w))).strip(_STRIP)
            asks += 1
            known = next((e for e in vocab.VOCAB if e.zh == ans and e.level != "structure"), None)
            if known is not None:  # answered with a bare vocabulary name
                accepted.append((c, known.en, known.zh, known.level, ans))
                continue
            if "不确定" in ans or "/" not in ans:
                rejected.append((c, "vlm", ans))
                continue
            zh, en = [s.strip(_STRIP) for s in ans.split("/", 1)]
            if not zh or not en:
                rejected.append((c, "vlm", ans))
                continue
            level = "furniture" if max(l, w, h) > 0.6 else "item"
            accepted.append((c, en.lower(), zh, level, ans))
        if a.rules in ("v41", "v43", "v44"):
            ceil_y = (doc.get("structure") or {}).get("ceiling_y")
            checked = []
            for c, en, zh, level, ans in accepted:
                l, w, h = c["size"]
                is_lamp = ("灯" in zh) or ("light" in en) or ("lamp" in en)
                if is_lamp and ceil_y is not None and float(c["center"][1]) < ceil_y - LAMP_BELOW_CEILING_M:
                    rejected.append((c, "reflection", ans))
                    continue
                if en in CONFUSABLE and a.rules == "v41":
                    opts = [zh] + CONFUSABLE[en] + ["其他"]
                    gp = Path(td) / f"chk_{len(checked)}.jpg"
                    c["grid"].save(gp, quality=90)
                    ans2 = client.ask(gp, CHECK_PROMPT.format(l=max(l, w), h=h, options="、".join(opts))).strip(_STRIP)
                    asks += 1
                    c["check"] = ans2
                    if ans2 == zh:
                        pass
                    elif ans2 in OPEN_EN:
                        en, zh, ans = OPEN_EN[ans2], ans2, f"{ans} -> {ans2}"
                    else:
                        rejected.append((c, "confusable", f"{ans} -> {ans2}"))
                        continue
                checked.append((c, en, zh, level, ans))
            accepted = checked
        timings["vlm_s"] = round(time.monotonic() - t1, 1)
        say(f"accepted {len(accepted)}, rejected {len(rejected)} ({dict(Counter(r[1] for r in rejected))}), {asks} VLM asks")

        # ---- write objects_v4 ---------------------------------------------------------------
        ids2 = ids1.copy()
        pre_claim = ids1.copy()
        free_g = np.nonzero(ids1 == 0)[0]
        fk = keys_of(spos[free_g])
        next_id = max(o["id"] for o in objs1) + 1
        recs = []
        for o in objs1:
            recs.append(ObjectRecord(
                id=o["id"], label=o["label"], label_zh=o.get("label_zh", ""), score=o.get("score", 1.0),
                views=o.get("views", 0), center=tuple(o["center"]), bbox_min=tuple(o["bbox"]["min"]), bbox_max=tuple(o["bbox"]["max"]),
                gaussian_count=o.get("gaussian_count", 0), level=o.get("level", "item"), size=tuple(o.get("size", (0, 0, 0))),
                support=o.get("support", "none"), confidence=o.get("confidence", 0.0)))
        (out / "objects" / "thumbs").mkdir(parents=True, exist_ok=True)
        for t in (job / "objects" / "thumbs").glob("*.jpg"):
            shutil.copy(t, out / "objects" / "thumbs" / t.name)
        new_meta = []
        struct_ids = [o["id"] for o in objs1 if o.get("level") == "structure"]
        placed: list[dict] = [{"label": o["label"], "bmin": np.array(o["bbox"]["min"]), "bmax": np.array(o["bbox"]["max"])}
                              for o in objs1 if o.get("level") != "structure"]

        def overlap(a0, a1, b0, b1):
            lo, hi = np.maximum(a0, b0), np.minimum(a1, b1)
            inter = np.prod(np.clip(hi - lo, 0, None))
            return float(inter / max(min(np.prod(a1 - a0), np.prod(b1 - b0)), 1e-12))

        for c, en, zh, level, ans in sorted(accepted, key=lambda t: np.prod(t[0]["bmax"] - t[0]["bmin"])):
            if a.rules in ("v41", "v43", "v44"):
                dup = next((p for p in placed if (p["label"] == en or any({p["label"], en} <= s_ for s_ in SYNONYMS))
                            and overlap(c["bmin"], c["bmax"], p["bmin"], p["bmax"]) > DUP_OVERLAP), None)
                if dup is not None:
                    rejected.append((c, "duplicate", ans))
                    continue
            near = np.isin(fk, dilate(c["keys"]))
            take = free_g[near]
            if a.rules in ("v41", "v43", "v44"):
                # flat things on walls / ceiling (lamps, radiators, thermostats): their Gaussians went to structure
                inbox = np.all((spos >= c["bmin"] - CLAIM_MARGIN_M) & (spos <= c["bmax"] + CLAIM_MARGIN_M), axis=1)
                from_struct = np.nonzero(inbox & np.isin(ids2, struct_ids))[0]
                take = np.union1d(take, from_struct)
                if len(take) == 0 and DROP_WITHOUT_GAUSSIANS:
                    rejected.append((c, "no_gaussians", ans))
                    continue
            oid = next_id
            next_id += 1
            ids2[take] = oid
            keepf = ~np.isin(free_g, take)
            free_g, fk = free_g[keepf], fk[keepf]
            placed.append({"label": en, "bmin": c["bmin"], "bmax": c["bmax"]})
            near = np.zeros(len(take), bool) | True  # gaussian_count below
            c["grid"].save(out / "objects" / "thumbs" / f"{oid}.jpg", quality=85)
            l, w, h = c["size"]
            recs.append(ObjectRecord(
                id=oid, label=en, label_zh=zh, score=1.0, views=len(c["frames"]), center=tuple(map(float, c["center"])),
                bbox_min=tuple(map(float, c["bmin"])), bbox_max=tuple(map(float, c["bmax"])), gaussian_count=int(len(take)),
                level=level, size=(l, w, h), support="none", confidence=round(len(c["frames"]) / (len(c["frames"]) + c["negatives"]), 3)))
            new_meta.append({"id": oid, "label": en, "label_zh": zh, "vlm_answer": ans, "frames": len(c["frames"]),
                             "negatives": c["negatives"], "size": [round(v, 2) for v in c["size"]], "gaussians": int(len(take)), "check": c.get("check"),
                             "concept_votes": dict(c["concepts"].most_common(3)), "sources": dict(c["srcs"])})
        write_objects(out / "objects", job.name, len(fidx), ids2, recs, [], structure=doc.get("structure"))
        fixes = []
        if a.rules in ("v43", "v44"):
            fixes = fix_boxes(out / "objects", spos, pre_claim, max(o["id"] for o in objs1) if objs1 else 0)
            say(f"box fixes: {sum(f['fix'] == 'box' for f in fixes)} refitted, {sum(f['fix'] == 'merged_into' for f in fixes)} merged")
        if a.rules == "v44":
            comp = composite_fix(out / "objects", spos, cap, c2w_all, client, Path(td))
            fixes += comp
            say(f"composite fixes: {dict(Counter(f['fix'] for f in comp))}")
        rej_dir = out / "rejected"
        rej_dir.mkdir(exist_ok=True)
        rej_meta = []
        for n, (c, why, ans) in enumerate(rejected):
            if "grid" in c:
                c["grid"].save(rej_dir / f"{n}.jpg", quality=80)
            rej_meta.append({"n": n, "why": why, "vlm_answer": ans, "frames": len(c["frames"]), "negatives": c.get("negatives"),
                             "size": [round(v, 2) for v in c["size"]], "concepts": dict(c["concepts"].most_common(3)),
                             "image": f"rejected/{n}.jpg" if "grid" in c else None})
        step1_extra = [{"id": oid, "label": by_id[oid]["label"], "extra_views": len(v), "votes": dict(votes1[oid].most_common(4))}
                       for oid, v in sorted(views1.items())]
        timings["total_s"] = round(time.monotonic() - t_all, 1)
        (out / "pass2.json").write_text(json.dumps({
            "frames": len(fidx), "agnostic_prompts": a.agnostic, "rules": a.rules, "step1_removed": removed1,
            "timings": timings, "new_objects": new_meta,
            "rejected": rej_meta, "conflicts": conflicts, "box_fixes": fixes, "step1_extra_views": step1_extra, "log": log_lines,
        }, ensure_ascii=False, indent=1))
        say(f"wrote {out / 'objects'}: {len(recs)} records ({len(new_meta)} new); timings {timings}")
    finally:
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    main()
