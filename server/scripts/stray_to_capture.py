"""Convert a Stray Scanner (iPhone LiDAR) recording into a Recon3D capture package (format v2).

Stray Scanner (https://github.com/strayrobots/scanner, docs/format.md) writes one folder per recording:
  rgb.mp4            HEVC video of ARFrame.capturedImage (sensor orientation, e.g. 1920x1440)
  odometry.csv       timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy[, ...] per saved frame
  depth/NNNNNN.png   16-bit millimetres, 256x192, ARKit sceneDepth (LiDAR), same instant as the frame
  confidence/*.png   8-bit 0/1/2 (ARConfidenceLevel low/medium/high)

The pose in odometry.csv is ARFrame.camera.transform (world_from_camera, OpenGL convention: camera looks
down -Z, Y up), rotated by 180 deg about the camera X axis (q = q_WA * q_AC) to give the OpenCV camera
convention. We undo that rotation, so the package carries exactly the convention ARCore uses and the
server needs no change. LiDAR depth is synchronous with the colour frame, so no depth_pose is written.

The package uses depth_kind "lidar" (metric sensor depth with a confidence map; the server then applies its
LiDAR training settings, config.LIDAR_OVERRIDES); --depth-kind raw writes the generic raw kind instead,
for servers that predate "lidar". Confidence is mapped
0/1/2 -> 0/127/255 so that the server's CONF_MIN = 0.5 seeds Gaussians from high-confidence pixels only;
--keep-medium maps medium to 191 instead.

Two adjustments for the server (found on the first real run, 2026-12-11):
- Images are resized to an integer multiple of the depth map (default 6 x 256x192 = 1536x1152), because the
  trainer skips the depth loss unless the training image size divides evenly by the depth size (the server
  profile would otherwise downscale 1920x1440 to 1600x1200, ratio 6.25). Intrinsics are scaled with it.
- One intrinsics set (the per-recording median) is written for every frame: ARKit reports slightly
  different focal lengths per frame (1331-1350 px), and precise mode builds one COLMAP camera per distinct
  intrinsics, which made feature extraction run frame by frame (29 min instead of a few).

Usage:
  python -I server/scripts/stray_to_capture.py <stray folder or .zip> <out.zip> [--room-id NAME]
      [--min-move 0.05] [--min-rot 5] [--max-gap 1.0] [--keep-medium] [--depth-multiple 6]
      [--per-frame-intrinsics]
Needs numpy, Pillow and the ffmpeg command-line tool.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

# Rotation of 180 deg about X: OpenCV camera axes <-> OpenGL camera axes (its own inverse).
FLIP_YZ = np.diag([1.0, -1.0, -1.0])


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def stray_pose_to_gl(x, y, z, qx, qy, qz, qw) -> np.ndarray:
    """4x4 world_from_camera in the OpenGL camera convention (what ARCore's Camera.getPose() gives)."""
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(qx, qy, qz, qw) @ FLIP_YZ
    T[:3, 3] = (x, y, z)
    return T


def read_odometry(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        for r in reader:
            if not r or not r[0].strip():
                continue
            d = dict(zip(header, (v.strip() for v in r)))
            rows.append({
                "t": float(d["timestamp"]),
                "frame": int(d["frame"]),
                "pose": stray_pose_to_gl(*(float(d[k]) for k in ("x", "y", "z", "qx", "qy", "qz", "qw"))),
                "K": tuple(float(d[k]) for k in ("fx", "fy", "cx", "cy")),
            })
    return rows


def select_keyframes(rows: list[dict], min_move: float, min_rot_deg: float, max_gap: float) -> list[int]:
    """Greedy: keep a frame once the camera moved min_move metres, turned min_rot_deg, or max_gap s passed."""
    keep = [0]
    cos_min = math.cos(math.radians(min_rot_deg))
    for i in range(1, len(rows)):
        a, b = rows[keep[-1]], rows[i]
        moved = np.linalg.norm(b["pose"][:3, 3] - a["pose"][:3, 3])
        # Angle between the two optical axes plus roll, via the relative rotation's trace.
        R = a["pose"][:3, :3].T @ b["pose"][:3, :3]
        cos_ang = (np.trace(R) - 1.0) / 2.0
        if moved >= min_move or cos_ang <= cos_min or b["t"] - a["t"] >= max_gap:
            keep.append(i)
    return keep


def decode_video(mp4: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(mp4), "-fps_mode", "passthrough",
           "-q:v", "2", str(out_dir / "%06d.jpg")]
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("*.jpg"))


def find_root(src: Path, tmp: Path) -> Path:
    if src.is_file() and src.suffix.lower() == ".zip":
        dest = tmp / "src"
        with zipfile.ZipFile(src) as zf:
            for name in zf.namelist():
                if not (dest / name).resolve().is_relative_to(dest.resolve()):
                    raise SystemExit(f"zip 里有非法路径: {name}")
            zf.extractall(dest)
        src = dest
    hits = [p.parent for p in src.rglob("odometry.csv") if "__MACOSX" not in p.parts]
    if len(hits) != 1:
        raise SystemExit(f"在 {src} 里找到 {len(hits)} 个 odometry.csv，需要正好 1 个（一次录制）")
    return hits[0]


def convert(src: Path, out_zip: Path, room_id: str | None, min_move: float, min_rot: float,
            max_gap: float, keep_medium: bool, depth_multiple: int = 6,
            per_frame_intrinsics: bool = False, depth_kind: str = "lidar", video_offset: int | None = None) -> dict:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        root = find_root(src, tmp)
        rows = read_odometry(root / "odometry.csv")
        if not rows:
            raise SystemExit("odometry.csv 是空的")
        video = decode_video(root / "rgb.mp4", tmp / "video")
        # Video frame k belongs to odometry row k + offset. Stray Scanner's encoder can drop the first
        # frame(s): the 12-05 office recording has 2648 video frames for 2649 rows, and pairing frame k with
        # row k put every image one frame (67 ms, ~3 deg of hand rotation) off its pose; COLMAP poses agree
        # with row k + 1 (median rotation 1.1 deg vs 2.9 deg). Auto: the missing frames are at the start.
        off = video_offset if video_offset is not None else len(rows) - len(video)
        if not 0 <= off <= 3:
            print(f"warning: 视频 {len(video)} 帧、odometry {len(rows)} 行，相差过大，按 offset 0 对应", file=sys.stderr)
            off = 0 if video_offset is None else off
        n = min(len(video), len(rows) - off)
        if off or len(rows) != len(video):
            print(f"视频 {len(video)} 帧，odometry {len(rows)} 行：视频第 k 帧对应 odometry 第 k+{off} 行，共 {n} 帧", file=sys.stderr)
        rows = rows[off : off + n]
        video = video[:n]
        src_w, src_h = Image.open(video[0]).size
        dpng = sorted((root / "depth").glob("*.png"))
        dw, dh = Image.open(dpng[0]).size if dpng else (src_w, src_h)
        if depth_multiple > 0 and dpng:
            img_w, img_h = dw * depth_multiple, dh * depth_multiple
        else:
            img_w, img_h = src_w, src_h
        sx, sy = img_w / src_w, img_h / src_h
        K_med = tuple(float(np.median([r["K"][k] for r in rows])) for k in range(4))

        pkg = tmp / "pkg"
        for sub in ("images", "depth", "conf"):
            (pkg / sub).mkdir(parents=True)
        conf_map = np.array([0, 191 if keep_medium else 127, 255] + [0] * 253, np.uint8)

        frames, depth_wh = [], None
        conf_hist = np.zeros(3, np.int64)
        depth_vals = []
        keep = select_keyframes(rows, min_move, min_rot, max_gap)
        t0 = rows[0]["t"]
        for out_i, i in enumerate(keep, start=1):
            r = rows[i]
            name = f"{out_i:06d}"
            if (img_w, img_h) == (src_w, src_h):
                shutil.copyfile(video[i], pkg / "images" / f"{name}.jpg")
            else:
                Image.open(video[i]).resize((img_w, img_h), Image.LANCZOS).save(
                    pkg / "images" / f"{name}.jpg", quality=95)
            fx, fy, cx, cy = r["K"] if per_frame_intrinsics else K_med
            # Pixel-centre convention: scaling by s maps centre (u + 0.5) to s (u + 0.5).
            fx, fy = fx * sx, fy * sy
            cx, cy = (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
            fr = {"index": out_i, "t_ns": int(round((r["t"] - t0) * 1e9)),
                  "image": f"images/{name}.jpg", "depth": None,
                  "pose": r["pose"].T.reshape(-1).tolist(),  # row-major matrix -> column-major list
                  "fx": fx, "fy": fy, "cx": cx, "cy": cy}
            dpath = root / "depth" / f"{r['frame']:06d}.png"
            cpath = root / "confidence" / f"{r['frame']:06d}.png"
            if dpath.is_file():
                d = np.asarray(Image.open(dpath))
                if d.dtype != np.uint16:
                    d = d.astype(np.uint16)
                depth_wh = (d.shape[1], d.shape[0])
                Image.fromarray(d).save(pkg / "depth" / f"{name}.png")
                fr["depth"] = f"depth/{name}.png"
                fr["depth_kind"] = depth_kind
                fr["confidence"] = None
                if cpath.is_file():
                    c = np.asarray(Image.open(cpath).convert("L"))
                    conf_hist += np.bincount(np.clip(c, 0, 2).ravel(), minlength=3)[:3]
                    Image.fromarray(conf_map[c]).save(pkg / "conf" / f"{name}.png")
                    fr["confidence"] = f"conf/{name}.png"
                v = d[d > 0]
                if v.size:
                    depth_vals.append(np.median(v) / 1000.0)
            frames.append(fr)

        manifest = {
            "format_version": 2, "capture_id": f"stray-{root.name}", "room_id": room_id or root.name,
            "kind": "model", "device": "iPhone (Stray Scanner, LiDAR)",
            "created_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "image_width": img_w, "image_height": img_h,
            "depth_width": depth_wh[0] if depth_wh else None,
            "depth_height": depth_wh[1] if depth_wh else None,
            "frame_count": len(frames),
        }
        (pkg / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        (pkg / "frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames), encoding="utf-8")

        out_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as zf:
            for p in sorted(pkg.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(pkg).as_posix())

        pos = np.array([r["pose"][:3, 3] for r in rows])
        path_len = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()) if len(pos) > 1 else 0.0
        total = conf_hist.sum()
        return {
            "recorded_frames": len(rows), "video_offset": off, "keyframes": len(frames),
            "with_depth": sum(f["depth"] is not None for f in frames),
            "image": f"{img_w}x{img_h} (source {src_w}x{src_h})",
            "intrinsics": "per-frame" if per_frame_intrinsics else [round(v, 2) for v in K_med], "depth": f"{depth_wh[0]}x{depth_wh[1]}" if depth_wh else None,
            "duration_s": round(rows[-1]["t"] - t0, 1), "path_m": round(path_len, 2),
            "confidence_low_med_high": [round(float(x) / total, 3) for x in conf_hist] if total else None,
            "median_depth_m": round(float(np.median(depth_vals)), 2) if depth_vals else None,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="Stray Scanner 录制文件夹或压缩后的 .zip")
    ap.add_argument("out", type=Path, help="输出拍摄包 .zip")
    ap.add_argument("--room-id")
    ap.add_argument("--min-move", type=float, default=0.05, help="关键帧最小位移（米）")
    ap.add_argument("--min-rot", type=float, default=5.0, help="关键帧最小转角（度）")
    ap.add_argument("--max-gap", type=float, default=1.0, help="关键帧最大时间间隔（秒）")
    ap.add_argument("--keep-medium", action="store_true", help="中等置信度也用于初始化点云")
    ap.add_argument("--depth-multiple", type=int, default=6,
                    help="彩色图缩放成深度图尺寸的整数倍（默认 6 倍 = 1536x1152；0 = 不缩放）")
    ap.add_argument("--depth-kind", default="lidar", choices=["lidar", "raw"],
                    help="帧的 depth_kind（默认 lidar；旧版服务端只认 raw）")
    ap.add_argument("--video-offset", type=int, default=None,
                    help="视频第 k 帧对应 odometry 第 k+offset 行（默认自动：odometry 行数 − 视频帧数，即开头丢帧）")
    ap.add_argument("--per-frame-intrinsics", action="store_true",
                    help="保留 ARKit 逐帧内参（默认整段用中位数内参，高精模式 COLMAP 只建 1 个相机）")
    a = ap.parse_args()
    stats = convert(a.src, a.out, a.room_id, a.min_move, a.min_rot, a.max_gap, a.keep_medium,
                    a.depth_multiple, a.per_frame_intrinsics, a.depth_kind, a.video_offset)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
