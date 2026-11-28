"""End-to-end pipeline v3 on a synthetic room: a box room with a chair-sized block, a phone-sized
slab on it and a door-like slab flush with a wall. Fakes: a vision client whose masks come from the
analytic object-id map, an embedding that is a one-hot of the true object, a visibility of "all",
and an instance-mask renderer that projects the instance's Gaussians."""
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import recon3d.objects.pipeline as op
from recon3d.capture.poses import gl_to_cv_c2w
from recon3d.config import PROFILES
from recon3d.objects.masks import select_keyframes
from recon3d.objects.pipeline import run_objects
from recon3d.objects.vision_client import MaskInfo, VisionError
from recon3d.recon.export_splat import export_ply, export_splat
from recon3d.recon.trainer import Splats
from tests.fixtures.make_capture import make_capture

W, H, FX = 384, 216, 160.0
N_FRAMES = 48
ROOM_LO, ROOM_HI = np.array([-2.0, 0.0, -2.5]), np.array([2.0, 2.6, 2.5])
CHAIR_LO, CHAIR_HI = np.array([0.75, 0.0, -1.25]), np.array([1.25, 0.9, -0.75])
PHONE_LO, PHONE_HI = np.array([0.9, 0.9, -1.05]), np.array([1.08, 0.92, -0.96])  # 18 x 9 x 2 cm on the chair
TALL_LO, TALL_HI = np.array([-2.0, 0.0, 0.0]), np.array([-1.9, 2.0, 0.9])  # a door-like slab flush with the x = -2 wall
OBJECTS = [(CHAIR_LO, CHAIR_HI), (PHONE_LO, PHONE_HI), (TALL_LO, TALL_HI)]
N_ROOM, N_WALL, N_CHAIR, N_PHONE, N_TALL = 3000, 500, 400, 120, 300
N_ALL = N_ROOM + 5 * N_WALL + N_CHAIR + N_PHONE + N_TALL


def gl_pose(yaw_deg, pitch_deg, eye=(0.0, 1.4, 0.0)):
    """OpenGL camera-to-world (column-major 16 floats) at `eye` looking along yaw/pitch."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    fwd = np.array([np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)])  # -Z forward at yaw 0
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, cam_up, -fwd, eye
    return m.T.ravel().tolist()  # column-major


POSES = [gl_pose((45 if i % 2 == 0 else -90) + 6 * ((i // 2) % 5 - 2), (5, -25, 10)[i % 3]) for i in range(N_FRAMES)]


def _ray_box(eye, dirs, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (lo - eye) / dirs
        t1 = (hi - eye) / dirs
    tmin = np.max(np.minimum(t0, t1), axis=-1)
    tmax = np.min(np.maximum(t0, t1), axis=-1)
    return tmin, tmax


def id_map(c2w_cv, K, w, h, objects=OBJECTS):
    """Analytic object-id map: 0 = room shell, 1.. = objects in order."""
    vs, us = np.mgrid[0:h, 0:w]
    dirs_cam = np.stack([(us + 0.5 - K[0, 2]) / K[0, 0], (vs + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(us, float)], -1)
    dirs = dirs_cam @ c2w_cv[:3, :3].T
    eye = c2w_cv[:3, 3]
    _, t_exit = _ray_box(eye, dirs, ROOM_LO, ROOM_HI)
    t = t_exit.copy()
    ids = np.zeros((h, w), np.int32)
    for i, (lo, hi) in enumerate(objects, start=1):
        tmin, tmax = _ray_box(eye, dirs, lo, hi)
        hit = (tmax >= tmin) & (tmin > 0) & (tmin < t)
        t[hit] = tmin[hit]
        ids[hit] = i
    return ids


def _geometry():
    c2w = np.stack([gl_to_cv_c2w(np.array(p).reshape(4, 4).T) for p in POSES])
    Ks = np.array([[[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]]] * N_FRAMES, dtype=np.float64)
    return c2w, Ks


def _job(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    shutil.copy(make_capture(tmp_path, n_frames=N_FRAMES, image_width=W, image_height=H, fx=FX, fy=FX, poses=POSES), job / "capture.zip")
    g = torch.Generator().manual_seed(0)
    room_pts = torch.rand(N_ROOM, 3, generator=g) * torch.tensor(ROOM_HI - ROOM_LO) + torch.tensor(ROOM_LO)
    for lo, hi in OBJECTS:  # a solid object has no stray Gaussians inside it
        inside = ((room_pts >= torch.tensor(lo) - 0.03) & (room_pts <= torch.tensor(hi) + 0.03)).all(dim=1)
        room_pts[inside, 1] = 2.5
    pts = [room_pts]
    pts[0][:, 1] = torch.where(torch.rand(N_ROOM, generator=g) < 0.8, torch.full((N_ROOM,), 0.01), pts[0][:, 1])  # mostly on the floor, a fifth floating
    for x0 in (ROOM_LO[0], ROOM_HI[0]):  # wall surfaces, so the structure layer finds four walls
        w = torch.rand(N_WALL, 3, generator=g) * torch.tensor(ROOM_HI - ROOM_LO) + torch.tensor(ROOM_LO)
        w[:, 0] = x0
        pts.append(w)
    for z0 in (ROOM_LO[2], ROOM_HI[2]):
        w = torch.rand(N_WALL, 3, generator=g) * torch.tensor(ROOM_HI - ROOM_LO) + torch.tensor(ROOM_LO)
        w[:, 2] = z0
        pts.append(w)
    ceil = torch.rand(N_WALL, 3, generator=g) * torch.tensor(ROOM_HI - ROOM_LO) + torch.tensor(ROOM_LO)
    ceil[:, 1] = ROOM_HI[1]
    pts.append(ceil)
    for (lo, hi), n in zip(OBJECTS, (N_CHAIR, N_PHONE, N_TALL)):
        # Gaussians of a real object sit on its surface; push each sample onto a face of the box
        p = (torch.rand(n, 3, generator=g) * torch.tensor(hi - lo) + torch.tensor(lo)).float()
        axis = torch.randint(0, 3, (n,), generator=g)
        side = torch.rand(n, generator=g) < 0.5
        side[axis == 1] = False  # no Gaussians on the never-seen bottom face either
        bounds = torch.where(side[:, None], torch.tensor(lo), torch.tensor(hi)).float()
        p[torch.arange(n), axis] = bounds[torch.arange(n), axis]
        pts.append(p)
    means = torch.cat(pts).float()
    n = len(means)
    s = Splats(
        means=means, scales=torch.full((n, 3), float(np.log(0.05))), quats=torch.tensor([[1.0, 0, 0, 0]] * n),
        opacities=torch.full((n,), 3.0), sh0=torch.zeros(n, 1, 3), shN=torch.zeros(n, 0, 3),
    )
    export_splat(s, job / "scene.splat")
    export_ply(s, job / "scene.ply")
    return job


TRUE_OBJ = np.r_[np.zeros(N_ROOM + 5 * N_WALL, int), np.full(N_CHAIR, 1), np.full(N_PHONE, 2), np.full(N_TALL, 3)]


class FakeVision:
    """Masks from the analytic id map of the keyframe the image file stands for; canned VLM answers."""

    def __init__(self, concepts_by_obj: dict[int, dict[str, float]], answers: list[str], keyframes: list[int], fail_load: VisionError | None = None):
        self.concepts_by_obj = concepts_by_obj
        self.answers = list(answers)
        self.keyframes = keyframes
        self.fail_load = fail_load
        self.prompts: list[str] = []
        self.loaded = None
        self.closed = False
        c2w, Ks = _geometry()
        self.c2w, self.Ks = c2w, Ks

    def load(self, ckpt, vlm, vlm_4bit):
        if self.fail_load is not None:
            raise self.fail_load
        self.loaded = (Path(ckpt), vlm, vlm_4bit)
        return 40.0

    def masks(self, image: Path, concepts, threshold, out: Path):
        k = int(Path(image).stem)
        fi = self.keyframes[k]
        with Image.open(image) as im:
            w, h = im.size
        lw, lh = w // 4, h // 4
        K = self.Ks[fi].copy()
        K[0] *= lw / W
        K[1] *= lh / H
        ids = id_map(self.c2w[fi], K, lw, lh)
        labels = np.zeros((lh, lw), np.uint8)
        infos = []
        mid = 0
        for oi, concept_scores in self.concepts_by_obj.items():
            m = ids == oi
            if m.sum() < 4:
                continue
            mid += 1
            labels[m] = mid
            ys, xs = np.nonzero(m)
            infos.append({"id": mid, "concepts": concept_scores, "box": [xs.min() * 4.0, ys.min() * 4.0, (xs.max() + 1) * 4.0, (ys.max() + 1) * 4.0], "area": int(m.sum()) * 16})
        np.savez(out, labels=labels, size=np.array([h, w]))
        return [MaskInfo(id=i["id"], concepts=i["concepts"], box=tuple(i["box"]), area=i["area"]) for i in infos]

    def ask(self, image: Path, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else "不确定"

    def close(self):
        self.closed = True


def fake_embed(splats, keyframes, viewmats, Ks, *, steps, device, on_progress=None, **_):
    """One-hot of the true object (x3) plus noise; room Gaussians spread out so they never cluster."""
    g = torch.Generator().manual_seed(1)
    n = len(splats.means)
    feat = torch.rand(n, 16, generator=g) * 6 - 3
    for oi in (1, 2, 3):
        sel = torch.from_numpy(TRUE_OBJ == oi)
        base = torch.zeros(16)
        base[oi] = 3.0
        feat[sel] = base + 0.05 * torch.randn(int(sel.sum()), 16, generator=g)
    if on_progress:
        on_progress(1.0)
    return feat.to(device)


def fake_surface(splats, feat, keyframes, viewmats, Ks, c2w_kf):
    """Surface points sampled on the faces of the objects and on the floor, features one-hot by object
    (the real builder renders depth and features; it has its own tests)."""
    from recon3d.objects.surface import SurfacePoints

    rng = np.random.default_rng(3)
    pts, obj = [], []
    for oi, (lo, hi) in enumerate(OBJECTS, start=1):
        n = 6000 if oi != 2 else 800  # about one point per 2 cm voxel of the faces, like the real fusion
        p = rng.uniform(lo, hi, (n, 3))
        axis = rng.integers(0, 3, n)
        side = rng.random(n) < 0.5
        side[axis == 1] = False  # bottom faces are never seen: only the top is a visible surface
        p[np.arange(n), axis] = np.where(side, lo[axis], hi[axis])  # push each point onto a face
        pts.append(p)
        obj.append(np.full(n, oi))
    floor = rng.uniform(ROOM_LO, [ROOM_HI[0], 0.0, ROOM_HI[2]], (3000, 3))
    pts.append(floor)
    obj.append(np.zeros(3000, int))
    xyz = np.concatenate(pts).astype(np.float32)
    obj = np.concatenate(obj)
    f = rng.uniform(-3, 3, (len(xyz), 16)).astype(np.float32)
    for oi in (1, 2, 3):
        base = np.zeros(16, np.float32)
        base[oi] = 3.0
        f[obj == oi] = base + 0.05 * rng.standard_normal((int((obj == oi).sum()), 16))
    return SurfacePoints(xyz, f, np.full(len(xyz), 5, np.int32))


def _install(monkeypatch, concepts_by_obj, answers, fail_load=None):
    kf = select_keyframes(N_FRAMES, PROFILES["laptop"].objects_keyframes)
    vision = FakeVision(concepts_by_obj, answers, kf, fail_load)
    monkeypatch.setattr(op, "vision_factory", lambda profile: vision, raising=False)
    monkeypatch.setattr(op, "embed_fn", fake_embed, raising=False)
    monkeypatch.setattr(op, "surface_fn", fake_surface, raising=False)
    monkeypatch.setattr(op, "CLUSTER_MIN_SIZE", 60, raising=False)
    return vision


def _run(job, profile="laptop"):
    progress = []
    count = run_objects(job, PROFILES[profile], lambda p, m=None: progress.append((p, m)))
    with zipfile.ZipFile(job / "objects.zip") as z:
        j = json.loads(z.read("objects.json"))
        ids = np.frombuffer(z.read("objects.bin"), dtype="<u2")
    return count, j, ids, progress


def test_pipeline_builds_structure_furniture_and_items(tmp_path, monkeypatch):
    job = _job(tmp_path)
    # instances are asked largest first: chair (0.2 m3), door slab (0.15 m3), phone
    vision = _install(monkeypatch, {1: {"chair": 0.9}, 2: {"phone": 0.8}, 3: {"door": 0.9}}, answers=["椅子", "门", "手机"])
    count, j, ids, progress = _run(job)
    assert j["version"] == 3 and j["frames_used"] == min(N_FRAMES, PROFILES["laptop"].objects_keyframes)
    by_label = {o["label"]: o for o in j["objects"]}
    assert {"chair", "phone", "door", "floor", "ceiling"} <= set(by_label)
    assert sum(o["label"] == "wall" for o in j["objects"]) >= 4
    assert count == len(j["objects"])
    chair, phone, door = by_label["chair"], by_label["phone"], by_label["door"]
    assert chair["level"] == "furniture" and phone["level"] == "item" and door["level"] == "structure"
    assert chair["support"] == "floor" and phone["support"] == f"on:{chair['id']}" and door["support"].startswith("wall:")
    assert abs(chair["size"][2] - 0.9) < 0.1 and chair["views"] >= 3 and 0 < chair["confidence"] <= 1
    # highlight sets: the chair's Gaussians carry the chair id in scene.splat order, nothing else does
    assert len(ids) == N_ALL
    from recon3d.recon.export_splat import load_ply, splat_order

    order = splat_order(load_ply(job / "scene.ply"))
    true_in_splat = TRUE_OBJ[order]
    assert (ids[true_in_splat == 1] == chair["id"]).mean() > 0.95
    assert (ids[true_in_splat == 2] == phone["id"]).mean() > 0.9
    assert (ids[true_in_splat == 0] == chair["id"]).sum() <= 30  # only floor Gaussians within 3 cm of the chair base (< 1 % of the room)
    assert chair["gaussian_count"] == int((ids == chair["id"]).sum())
    # stages in order, progress monotone, sidecar loaded with the profile's models and closed
    stages = [m for _, m in progress if m]
    assert [stages.index(s) for s in (op.STAGE_STRUCTURE, op.STAGE_MASKS, op.STAGE_EMBED, op.STAGE_CLUSTER, op.STAGE_LABEL)] == sorted(
        stages.index(s) for s in (op.STAGE_STRUCTURE, op.STAGE_MASKS, op.STAGE_EMBED, op.STAGE_CLUSTER, op.STAGE_LABEL))
    ps = [p for p, _ in progress]
    assert ps == sorted(ps) and ps[-1] == 1.0
    assert vision.loaded == (Path(PROFILES["laptop"].objects_sam3_checkpoint), PROFILES["laptop"].objects_vlm, True) and vision.closed
    assert len(vision.prompts) == 3 and all("它是下列哪一个" in p for p in vision.prompts)
    log = (job / "log.txt").read_text(encoding="utf-8")
    for key in ("objects: structure", "objects: masks", "objects: embed", "objects: cluster", "objects: label", "objects: table"):
        assert key in log
    assert not (job / "capture").exists()
    assert (job / "objects" / "thumbs" / f"{chair['id']}.jpg").is_file()


def test_white_door_labelled_cabinet_is_not_in_the_table(tmp_path, monkeypatch):
    job = _job(tmp_path)
    _install(monkeypatch, {3: {"cabinet": 3.0}}, answers=["柜子"])
    _, j, _, _ = _run(job)
    assert "cabinet" not in {o["label"] for o in j["objects"]}  # a tall wall-flush slab is a door or nothing


def test_unsure_vlm_drops_the_object(tmp_path, monkeypatch):
    job = _job(tmp_path)
    _install(monkeypatch, {1: {"chair": 1.0}}, answers=["不确定"])
    _, j, _, _ = _run(job)
    assert {o["level"] for o in j["objects"]} == {"structure"}


def test_dump_env_writes_features_and_clusters(tmp_path, monkeypatch):
    job = _job(tmp_path)
    _install(monkeypatch, {1: {"chair": 1.0}}, answers=["椅子"])
    monkeypatch.setenv(op.DUMP_ENV, "1")
    _run(job)
    assert np.load(job / "feat.npy").shape == (N_ALL, 16)
    xyz = np.load(job / "surface_xyz.npy")
    assert xyz.shape[1] == 3 and np.load(job / "clusters.npy").shape == (len(xyz),)


def test_sidecar_checkpoint_error_propagates_and_closes(tmp_path, monkeypatch):
    from recon3d.jobs.worker import SAM3_CHECKPOINT_MESSAGE, objects_failure_message

    job = _job(tmp_path)
    vision = _install(monkeypatch, {1: {"chair": 1.0}}, answers=[], fail_load=VisionError("checkpoint", "CheckpointMissing: /x/sam3.pt"))
    with pytest.raises(VisionError) as exc:
        run_objects(job, PROFILES["laptop"], lambda p, m=None: None)
    assert vision.closed
    assert objects_failure_message(exc.value, "j") == SAM3_CHECKPOINT_MESSAGE
    assert objects_failure_message(VisionError("download", "x"), "j") == "模型下载失败，请检查网络"
    assert objects_failure_message(VisionError("oom", "x"), "j") == "显存不足，请降低分辨率或改用服务器"
    assert "log.txt" in objects_failure_message(VisionError("timeout", "x"), "j")


def test_profiles_carry_v3_objects_settings():
    lap, srv = PROFILES["laptop"], PROFILES["server"]
    assert lap.objects_vlm == "Qwen/Qwen3-VL-4B-Instruct" and lap.objects_vlm_4bit and lap.objects_keyframes == 80 and lap.objects_embed_steps == 1500
    assert srv.objects_vlm == "Qwen/Qwen3-VL-8B-Instruct" and not srv.objects_vlm_4bit and srv.objects_keyframes == 200 and srv.objects_embed_steps == 3000
    assert srv.objects_sam3_checkpoint.endswith("sam3.pt")
    for name in ("objects_detector", "objects_sam", "objects_resident_min_free_gb"):
        assert not hasattr(srv, name)


def test_v2_modules_are_gone():
    import importlib

    for mod in ("track", "segments", "detect", "render_depth", "verify", "vlm"):
        with pytest.raises(ImportError):
            importlib.import_module(f"recon3d.objects.{mod}")
