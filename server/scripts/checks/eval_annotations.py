"""Score an objects table against a reviewed one (annotations exported by objects.html / photos.html).

Objects are matched in 3D: a candidate matches a reviewed object when their centres are within
max(0.3 m, half the reviewed object's longest side) and the axis-aligned boxes have IoU >= 0.1; the best
(highest IoU) unique match wins. For the candidate table this reports:
  * reviewed correct objects still found, and with the same label;
  * reviewed wrong objects still present (false positives kept) and their labels now;
  * objects not matched to any reviewed one (new: unverified, need review);
  * misses (photo clicks) found: a candidate whose 3D box, projected into that frame, contains the click
    (needs --capture and --poses).
Usage: eval_annotations.py <candidate objects.json> <reviewed objects.json> <annotations.json>
         [--capture capture.zip --poses poses_cv.npy] [--out report.json]"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np


def box(o):
    return np.array(o["bbox"]["min"], float), np.array(o["bbox"]["max"], float)


def iou(a, b):
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    va, vb = np.prod(a[1] - a[0]), np.prod(b[1] - b[0])
    return float(inter / max(va + vb - inter, 1e-12))


def match(cands, refs):
    pairs = []
    for r in refs:
        rb = box(r)
        rad = max(0.3, 0.5 * max(r.get("size", [0])))
        for c in cands:
            if np.linalg.norm(np.array(c["center"]) - np.array(r["center"])) > rad:
                continue
            v = iou(box(c), rb)
            if v >= 0.1:
                pairs.append((v, c["id"], r["id"]))
    pairs.sort(reverse=True)
    used_c, used_r, m = set(), set(), {}
    for v, ci, ri in pairs:
        if ci in used_c or ri in used_r:
            continue
        used_c.add(ci); used_r.add(ri); m[ri] = (ci, v)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate"); ap.add_argument("reviewed"); ap.add_argument("annotations")
    ap.add_argument("--capture"); ap.add_argument("--poses"); ap.add_argument("--out")
    a = ap.parse_args()
    cand = [o for o in json.loads(Path(a.candidate).read_text())["objects"] if o.get("level") != "structure"]
    ref = {o["id"]: o for o in json.loads(Path(a.reviewed).read_text())["objects"] if o.get("level") != "structure"}
    ann = json.loads(Path(a.annotations).read_text())
    verd = {int(k): v for k, v in ann["objects"].items() if int(k) in ref}
    m = match(cand, [ref[i] for i in verd])
    cby = {o["id"]: o for o in cand}
    ok_ids = [i for i, v in verd.items() if v["verdict"] == "ok"]
    wrong_ids = [i for i, v in verd.items() if v["verdict"] == "wrong"]
    ok_found = [i for i in ok_ids if i in m]
    ok_same = [i for i in ok_found if cby[m[i][0]]["label"] == ref[i]["label"]]
    wrong_kept = [i for i in wrong_ids if i in m]
    def agrees(zh, want):
        return bool(want) and bool(zh) and (want in zh or zh in want)
    wrong_fixed = [i for i in wrong_kept if agrees(cby[m[i][0]].get("label_zh", ""), verd[i].get("correct", ""))]
    wrong_same = [i for i in wrong_kept if cby[m[i][0]]["label"] == ref[i]["label"]]
    matched_c = {c for c, _ in m.values()}
    unmatched = [o for o in cand if o["id"] not in matched_c]
    rep = {
        "reviewed": {"ok": len(ok_ids), "wrong": len(wrong_ids), "misses": len(ann.get("misses", []))},
        "candidate_objects": len(cand),
        "reviewed_ok_found": len(ok_found), "reviewed_ok_same_label": len(ok_same),
        "reviewed_ok_lost": sorted(set(ok_ids) - set(ok_found)),
        "reviewed_wrong_still_present": [{"id": i, "was": ref[i]["label"], "now": cby[m[i][0]]["label"]} for i in sorted(wrong_kept)],
        "reviewed_wrong_now_correct": wrong_fixed,
        "reviewed_wrong_same_label_kept": len(wrong_same),
        "reviewed_wrong_removed": sorted(set(wrong_ids) - set(wrong_kept)),
        "unreviewed_candidates": [{"id": o["id"], "label": o["label"], "label_zh": o.get("label_zh"), "size": [round(v, 2) for v in o.get("size", [])]} for o in unmatched],
        # on the reviewed part: right labels / objects there (a wrong object relabelled to the reviewer's
        # correction counts as right; relabelled to something else stays unknown and counts as wrong)
        "precision_on_reviewed": round((len(ok_same) + len(wrong_fixed)) / max(len(ok_found) + len(wrong_kept), 1), 3),
    }
    if ann.get("misses") and a.capture and a.poses:
        z = zipfile.ZipFile(a.capture)
        frames = [json.loads(l) for l in z.read("frames.jsonl").decode().splitlines()]
        man = json.loads(z.read("manifest.json"))
        W, H = man["image_width"], man["image_height"]
        c2w = np.load(a.poses)
        found = []
        for mi, ms in enumerate(ann["misses"]):
            f = frames[ms["frame"]]
            w2c = np.linalg.inv(c2w[ms["frame"]])
            px, py = ms["x"] * W, ms["y"] * H
            hit = None
            for o in cand:
                lo, hi = box(o)
                corners = np.array([[x, y, zz] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for zz in (lo[2], hi[2])])
                q = corners @ w2c[:3, :3].T + w2c[:3, 3]
                if (q[:, 2] <= 0.05).any():
                    continue
                u = f["fx"] * q[:, 0] / q[:, 2] + f["cx"]; v = f["fy"] * q[:, 1] / q[:, 2] + f["cy"]
                if u.min() <= px <= u.max() and v.min() <= py <= v.max() and o["id"] not in {cby[c]["id"] for c, _ in m.values()}:
                    hit = o["id"]; break
            found.append({"miss": mi, "name": ms.get("name", ""), "found_by": hit})
        rep["misses_found"] = sum(1 for f in found if f["found_by"] is not None)
        rep["misses_detail"] = found
    txt = json.dumps(rep, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
