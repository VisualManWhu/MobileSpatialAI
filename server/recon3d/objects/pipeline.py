"""capture.zip + scene.ply -> objects.zip, v3 (spec 2026-11-28 §3):
structure on the Gaussian centres -> SAM 3 keyframe masks (vision sidecar) -> per-Gaussian instance
embedding -> HDBSCAN instances -> concept votes + size gate + one VLM ask -> structure assignment."""
from __future__ import annotations

import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from recon3d.capture.poses import gl_to_cv_c2w
from recon3d.config import Profile
from recon3d.jobs.pipeline import OnProgress, _log
from recon3d.objects import assign as assign_mod
from recon3d.objects import cluster as cluster_mod
from recon3d.objects import embed as embed_mod
from recon3d.objects import label as label_mod
from recon3d.objects import surface as surface_mod
from recon3d.objects import vocab
from recon3d.objects.masks import KeyframeMasks, run_masks, select_keyframes
from recon3d.objects.relations import compute_relations
from recon3d.objects.structure import Room, Wall, fit_room, gaussian_points
from recon3d.objects.table import ObjectRecord, write_objects
from recon3d.objects.thumbs import crop_thumbnail
from recon3d.objects.vision_client import VisionClient

STAGE_STRUCTURE = "识别物体 (结构)"
STAGE_MASKS = "识别物体 (分割)"
STAGE_EMBED = "识别物体 (嵌入)"
STAGE_CLUSTER = "识别物体 (归类)"
STAGE_LABEL = "识别物体 (确认)"
STRUCTURE_ZH = {"floor": "地面", "ceiling": "天花板", "wall": "墙面"}
LEVEL_ORDER = {"structure": 0, "furniture": 1, "item": 2}
CLUSTER_MIN_SIZE = cluster_mod.MIN_CLUSTER_SIZE
CLUSTER_MAX_FIT = 100_000  # HDBSCAN on 172k x 16 took 190 s (lab run 11-28); the rest joins by nearest centre
DUMP_ENV = "RECON3D_DUMP_OBJECTS"

# Injection points for tests (the real ones need the GPU and the sidecar).
vision_factory = None  # (profile) -> object with load / masks / ask / close like VisionClient
embed_fn = None  # same signature as embed.train_embedding
surface_fn = None  # (splats, feat, keyframes, viewmats, Ks, c2w_kf) -> surface.SurfacePoints


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _vision(profile: Profile):
    if vision_factory is not None:
        return vision_factory(profile)
    return VisionClient()


def _surface(splats, feat: torch.Tensor, keyframes: list[KeyframeMasks], viewmats: torch.Tensor, Ks: torch.Tensor, c2w_kf: np.ndarray,
             lidar: list | None = None) -> surface_mod.SurfacePoints:
    """Render every keyframe at label resolution (feature, depth, depth std, alpha) and fuse the
    reliable, multi-view-consistent pixels into the surface point cloud.

    lidar: optional per-keyframe (depth_m, conf_u8) sensor maps (LiDAR captures): the surface depth then
    comes from the sensor (upsampled to the label grid, edges dropped) and only the feature from the render."""
    if surface_fn is not None:
        return surface_fn(splats, feat, keyframes, viewmats, Ks, c2w_kf)
    views = []
    for i, kf in enumerate(keyframes):
        lh, lw = kf.labels.shape
        K_small = embed_mod.scaled_K(Ks[i : i + 1], lw / kf.size[1], lh / kf.size[0])
        f, depth, std, alpha, peak = surface_mod.render_surface_view(splats, feat, viewmats[i : i + 1], K_small, lw, lh)
        view = surface_mod.SurfaceView(kf.frame_idx, f, depth, std, alpha, K_small[0].cpu().numpy().astype(np.float64), c2w_kf[i], peak)
        if lidar is not None and lidar[i] is not None:
            view = surface_mod.with_lidar_depth(view, surface_mod.lidar_depth_on_grid(lidar[i][0], lidar[i][1], lh, lw))
        views.append(view)
    return surface_mod.build_surface(views, keyframes)


LIDAR_PLANE_BAND_M = 0.08  # structure band for LiDAR captures (with the normal test)
FLAT_RATIO = 0.3  # a Gaussian whose shortest axis is < this x its longest has a usable normal


def _gaussian_normals(splats) -> np.ndarray:
    """[N,3] world normal (shortest axis) of flat Gaussians, zero for round ones."""
    q = torch.nn.functional.normalize(splats.quats.detach().float(), dim=-1).cpu().numpy()
    s = np.exp(splats.scales.detach().float().cpu().numpy())
    w, x, y, z = q.T
    R = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)  # [N,3,3], columns = local axes
    k = s.argmin(1)
    n = R[np.arange(len(k)), :, k]
    flat = s.min(1) < FLAT_RATIO * s.max(1)
    return np.where(flat[:, None], n, 0.0)


def _lidar_points(cap, c2w: np.ndarray, step: int = 3, conf_min: int = 200, max_depth_m: float = 5.0,
                  voxel_m: float = 0.03, max_points: int = 300_000, seed: int = 0) -> np.ndarray:
    """High-confidence LiDAR samples of every step-th frame in world coordinates (c2w: the poses the scene
    was trained with), voxel-deduplicated like gaussian_points so fit_room's area estimate holds."""
    from recon3d.objects.structure import _voxel_dedup

    W, H = cap.manifest.image_width, cap.manifest.image_height
    out = []
    for i in range(0, len(cap.frames), step):
        fr = cap.frames[i]
        if fr.depth is None or fr.confidence is None:
            continue
        with Image.open(cap.root / fr.depth) as im:
            d = np.asarray(im, dtype=np.float64) / 1000.0
        with Image.open(cap.root / fr.confidence) as im:
            c = np.asarray(im.convert("L"))
        dh, dw = d.shape
        fx, fy, cx, cy = fr.fx * dw / W, fr.fy * dh / H, fr.cx * dw / W, fr.cy * dh / H
        v, u = np.nonzero((c >= conf_min) & (d > 0.1) & (d <= max_depth_m))
        z = d[v, u]
        P = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], 1)
        out.append(P @ c2w[i][:3, :3].T + c2w[i][:3, 3])
    if not out:
        return np.zeros((0, 3), dtype=np.float32)
    pts = _voxel_dedup(np.concatenate(out), voxel_m).astype(np.float32)
    if len(pts) > max_points:
        pts = pts[np.sort(np.random.default_rng(seed).choice(len(pts), max_points, replace=False))]
    return pts


def _lidar_maps(cap, idx: list[int]) -> list | None:
    """(depth_m, conf_u8 or None) per keyframe for a LiDAR capture, None for frames without depth."""
    out = []
    for i in idx:
        fr = cap.frames[i]
        if fr.depth is None:
            out.append(None)
            continue
        with Image.open(cap.root / fr.depth) as im:
            d = np.asarray(im, dtype=np.float32) / 1000.0
        c = None
        if fr.confidence is not None:
            with Image.open(cap.root / fr.confidence) as im:
                c = np.asarray(im.convert("L"), dtype=np.uint8)
        out.append((d, c))
    return out


def _wall_bbox(wall: Wall, pad: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    u0, u1, y0, y1 = wall.extent
    base = -wall.d * wall.normal
    corners = np.array([base + wall.u * u + np.array([0.0, y, 0.0]) for u in (u0, u1) for y in (y0, y1)])
    return corners.min(axis=0) - pad, corners.max(axis=0) + pad


def run_objects(job_dir: Path, profile: Profile, on_progress: OnProgress) -> int:
    """Builds the v3 object table for a finished job; returns the number of records (structure included)."""
    from recon3d.capture.format import load_capture
    from recon3d.recon.export_splat import load_ply, splat_order

    job_dir = Path(job_dir)
    workdir = job_dir / "capture"
    out_dir = job_dir / "objects"
    device = _device()
    client = None
    t_start = time.monotonic()
    log = lambda text: _log(job_dir, "objects: " + text)  # noqa: E731
    try:
        # --- inputs ---
        on_progress(0.0, STAGE_STRUCTURE)
        cap = load_capture(job_dir / "capture.zip", workdir)
        frames = cap.frames
        n = len(frames)
        poses_path = job_dir / "poses_cv.npy"
        if poses_path.is_file():
            c2w = np.asarray(np.load(poses_path), dtype=np.float64)[:n]
        else:
            c2w = np.stack([gl_to_cv_c2w(f.pose) for f in frames])
        Ks = np.array([[[f.fx, 0, f.cx], [0, f.fy, f.cy], [0, 0, 1]] for f in frames], dtype=np.float64)
        splats = load_ply(job_dir / "scene.ply", device)
        means = splats.means.detach().cpu().numpy().astype(np.float64)
        opac = torch.sigmoid(splats.opacities.detach()).cpu().numpy().reshape(-1)

        # --- structure (0 -> 0.10) ---
        t0 = time.monotonic()
        lidar_structure = cap.is_lidar and profile.lidar_auto and profile.objects_lidar_structure
        lidar_band = cap.is_lidar and profile.lidar_auto and profile.objects_lidar_structure_band
        if lidar_structure:
            # LiDAR captures: fit the room on the fused sensor cloud (metric, no floaters, ~1 cm noise).
            pts = _lidar_points(cap, c2w)
        else:
            pts = gaussian_points(means, opac)
        room = fit_room(pts, c2w[:, :3, 3])
        on_progress(0.10, STAGE_STRUCTURE)
        walls_ok = room.encloses(c2w[:, :3, 3])
        log(f"structure {len(pts)} points, floor={room.floor_y}, ceiling={room.ceiling_y}, {len(room.walls)} walls"
            f"{'' if walls_ok or not room.walls else ' (cameras not enclosed: walls not used as a boundary)'}, {time.monotonic() - t0:.1f}s")

        # --- SAM 3 masks on keyframes (0.10 -> 0.40) ---
        t0 = time.monotonic()
        on_progress(0.10, STAGE_MASKS)
        kf_idx = select_keyframes(n, profile.objects_keyframes)
        kf_frames = [cap.root / frames[i].image for i in kf_idx]
        viewmats = torch.linalg.inv(torch.from_numpy(c2w[kf_idx]).float()).to(device)
        Ks_t = torch.from_numpy(Ks[kf_idx]).float().to(device)
        client = _vision(profile)
        free_gb = client.load(Path(profile.objects_sam3_checkpoint), profile.objects_vlm, profile.objects_vlm_4bit)
        log(f"vision sidecar up ({free_gb:.1f} GB free after loading SAM 3 + {profile.objects_vlm})")
        keyframes: list[KeyframeMasks] = run_masks(
            client, kf_frames, workdir, vocab.concepts(),
            on_progress=lambda p: on_progress(0.10 + 0.30 * p, STAGE_MASKS),
        )
        n_masks = sum(len(k.infos) for k in keyframes)
        log(f"masks: {len(keyframes)} keyframes, {n_masks} masks, {time.monotonic() - t0:.1f}s")

        # --- instance embedding (0.40 -> 0.70) ---
        t0 = time.monotonic()
        on_progress(0.40, STAGE_EMBED)
        train = embed_fn or embed_mod.train_embedding
        feat = train(
            splats, keyframes, viewmats, Ks_t, steps=profile.objects_embed_steps, device=device,
            on_progress=lambda p: on_progress(0.40 + 0.30 * p, STAGE_EMBED),
        )
        feat_np = feat.detach().cpu().numpy()
        peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
        log(f"embed: {profile.objects_embed_steps} steps, peak {peak:.2f} GB, {time.monotonic() - t0:.1f}s")

        # --- surface and clustering (0.70 -> 0.90) ---
        t0 = time.monotonic()
        on_progress(0.70, STAGE_CLUSTER)
        lidar = _lidar_maps(cap, kf_idx) if cap.is_lidar and profile.lidar_auto and profile.objects_lidar_surface else None
        surf = _surface(splats, feat, keyframes, viewmats, Ks_t, c2w[kf_idx], lidar)
        if lidar is not None:
            log("surface: LiDAR depth on the keyframes (rendered depth only for the features)")
        on_progress(0.80, STAGE_CLUSTER)
        xyz = surf.xyz.astype(np.float64)
        labels = cluster_mod.cluster_embeddings(
            surf.feat, np.ones(len(xyz), bool), positions=xyz, min_cluster_size=CLUSTER_MIN_SIZE, max_fit=CLUSTER_MAX_FIT,
        )
        n_raw = int(labels.max())
        labels = cluster_mod.split_disconnected(xyz, labels, min_part=CLUSTER_MIN_SIZE)
        instances = cluster_mod.instances_from_labels(xyz, labels)
        cluster_mod.instance_masks_by_projection(instances, xyz, keyframes, viewmats, Ks_t)
        on_progress(0.90, STAGE_CLUSTER)
        log(f"cluster: {len(xyz)} surface points, {n_raw} clusters, {len(instances)} after split, {time.monotonic() - t0:.1f}s")
        if os.environ.get(DUMP_ENV) == "1":
            np.save(job_dir / "feat.npy", feat_np)
            np.save(job_dir / "surface_xyz.npy", surf.xyz)
            np.save(job_dir / "surface_feat.npy", surf.feat)
            np.save(job_dir / "clusters.npy", labels)

        # --- labels (0.90 -> 0.97) ---
        t0 = time.monotonic()
        on_progress(0.90, STAGE_LABEL)
        ask_img = workdir / "ask.jpg"

        def ask(img: Image.Image, prompt: str) -> str:
            img.save(ask_img, quality=90)
            return client.ask(ask_img, prompt)

        kept, asks = label_mod.label_instances(instances, keyframes, room, xyz, kf_frames, viewmats, ask, log_fn=log, enforce_walls=walls_ok)
        client.close()
        client = None
        kept.sort(key=lambda lb: (LEVEL_ORDER[lb.entry.level], -label_mod.volume(lb.inst)))
        counts = {lv: sum(lb.entry.level == lv for lb in kept) for lv in LEVEL_ORDER}
        log(f"label: {len(instances)} instances -> {len(kept)} kept {counts}, {asks} asks, {time.monotonic() - t0:.1f}s")
        on_progress(0.97, STAGE_LABEL)

        # --- assignment and table (0.97 -> 1.0) ---
        t0 = time.monotonic()
        point_ids = np.zeros(len(xyz), dtype=np.int64)
        for k, lb in enumerate(kept, start=1):
            point_ids[lb.inst.gaussian_idx] = k
        ids = cluster_mod.assign_gaussians(means, xyz, point_ids)
        openings = [(k, lb.inst) for k, lb in enumerate(kept, start=1) if lb.entry.en in ("door", "window")]
        if lidar_band:
            ids, structure_ids = assign_mod.assign_structure(
                means, room, ids, first_id=len(kept) + 1, openings=openings,
                plane_band_m=LIDAR_PLANE_BAND_M, normals=_gaussian_normals(splats),
            )
        else:
            ids, structure_ids = assign_mod.assign_structure(means, room, ids, first_id=len(kept) + 1, openings=openings)
        structure_kinds: list[tuple[str, Wall | None]] = []
        if room.floor_y is not None:
            structure_kinds.append(("floor", None))
        if room.ceiling_y is not None:
            structure_kinds.append(("ceiling", None))
        structure_kinds += [("wall", wl) for wl in room.walls]
        assert len(structure_kinds) == len(structure_ids)

        counts_g = np.bincount(ids, minlength=len(kept) + len(structure_ids) + 1)
        keep_obj = [i for i in range(len(kept)) if counts_g[i + 1] > 0]
        keep_struct = [k for k, sid in enumerate(structure_ids) if counts_g[sid] > 0]
        remap = np.zeros(len(counts_g), dtype=np.uint16)
        new_id = 1
        obj_new: dict[int, int] = {}
        for i in keep_obj:
            remap[i + 1] = new_id
            obj_new[i] = new_id
            new_id += 1
        for k in keep_struct:
            remap[structure_ids[k]] = new_id
            new_id += 1
        ids = remap[ids]
        cid_to_new = {kept[i].inst.cid: obj_new[i] for i in keep_obj}

        if out_dir.exists():
            shutil.rmtree(out_dir)
        (out_dir / "thumbs").mkdir(parents=True)
        records: list[ObjectRecord] = []
        for i in keep_obj:
            lb = kept[i]
            oid = obj_new[i]
            support = lb.support
            if support.startswith("on:"):
                support = f"on:{cid_to_new[int(support[3:])]}" if int(support[3:]) in cid_to_new else "none"
            views = label_mod.best_views(lb.inst, viewmats, n=1)
            box = label_mod.mask_box_full(lb.inst, keyframes, views[0]) if views else None
            if box is not None:
                with Image.open(kf_frames[views[0]]) as img:
                    crop_thumbnail(img.convert("RGB"), box).save(out_dir / "thumbs" / f"{oid}.jpg", quality=85)
            else:
                Image.new("RGB", (256, 144), "white").save(out_dir / "thumbs" / f"{oid}.jpg", quality=85)
            lo, hi = lb.inst.bbox_min, lb.inst.bbox_max
            records.append(
                ObjectRecord(
                    id=oid, label=lb.entry.en, label_zh=lb.entry.zh, score=float(lb.confidence), views=int(lb.vote.views),
                    center=tuple(float(x) for x in (lo + hi) / 2), bbox_min=tuple(float(x) for x in lo),
                    bbox_max=tuple(float(x) for x in hi), gaussian_count=int((ids == oid).sum()), level=lb.entry.level,
                    size=tuple(float(x) for x in lb.inst.size_lwh), support=support, confidence=float(lb.confidence),
                )
            )
        with Image.open(kf_frames[0]) as first_img:
            first_img = first_img.convert("RGB")
        xz = pts[:, [0, 2]] if len(pts) else np.zeros((1, 2))
        for k in keep_struct:
            kind, wall = structure_kinds[k]
            oid = int(remap[structure_ids[k]])
            if kind == "wall":
                lo, hi = _wall_bbox(wall)
            else:
                y = room.floor_y if kind == "floor" else room.ceiling_y
                lo = np.array([xz[:, 0].min(), y - 0.05, xz[:, 1].min()])
                hi = np.array([xz[:, 0].max(), y + 0.05, xz[:, 1].max()])
            crop_thumbnail(first_img, (0, 0, first_img.width, first_img.height)).save(out_dir / "thumbs" / f"{oid}.jpg", quality=85)
            records.append(
                ObjectRecord(
                    id=oid, label=kind, label_zh=STRUCTURE_ZH[kind], score=1.0, views=len(keyframes),
                    center=tuple(float(x) for x in (lo + hi) / 2), bbox_min=tuple(float(x) for x in lo),
                    bbox_max=tuple(float(x) for x in hi), gaussian_count=int((ids == oid).sum()), level="structure",
                    size=(float(hi[0] - lo[0]), float(hi[2] - lo[2]), float(hi[1] - lo[1])), support="none", confidence=1.0,
                )
            )
        records.sort(key=lambda r: r.id)
        home_look = c2w[0][:3, 2] if len(c2w) else None  # OpenCV +Z = view direction
        relations = compute_relations([r for r in records if r.level != "structure"], home_look)
        # objects.bin follows scene.splat, which is a sorted subset of scene.ply
        ids_splat = ids[splat_order(splats)]
        write_objects(out_dir, job_dir.name, len(keyframes), ids_splat, records, relations, structure=room.to_json())
        dropped = (len(kept) - len(keep_obj)) + (len(structure_ids) - len(keep_struct))
        log(
            f"table {len(records)} records ({len(keep_obj)} objects + {len(keep_struct)} structure), {dropped} without gaussians dropped, "
            f"{int((ids > 0).sum())}/{len(ids)} gaussians assigned, {time.monotonic() - t0:.1f}s; total {time.monotonic() - t_start:.1f}s"
        )
        on_progress(1.0, None)
        return len(records)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:  # pragma: no cover
                traceback.print_exc()
        shutil.rmtree(workdir, ignore_errors=True)
        if device == "cuda":
            torch.cuda.empty_cache()
