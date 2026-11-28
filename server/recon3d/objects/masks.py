"""SAM 3 concept masks on evenly spaced keyframes (spec 2026-11-28 §3.2).

The sidecar gets a copy of each keyframe with its long side at SAM3_SIDE px and returns a label map
at 1/4 of that image plus per-mask concept scores and boxes; boxes are scaled back to full-image
pixels here. Label maps live in RAM (200 frames x ~250 x 140 bytes) for the embedding stage.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from recon3d.objects.vision_client import MaskInfo, VisionClient

SAM3_SIDE = 1008
LABEL_SCALE = 4


@dataclass
class KeyframeMasks:
    frame_idx: int
    size: tuple[int, int]  # full image (h, w)
    labels: np.ndarray  # uint8 [h_s / 4, w_s / 4] where (h_s, w_s) is the image the sidecar saw
    infos: list[MaskInfo]  # boxes / areas in full-image pixels

    @property
    def label_scale(self) -> tuple[float, float]:
        """Full-image pixels per label cell, (sy, sx)."""
        return self.size[0] / self.labels.shape[0], self.size[1] / self.labels.shape[1]


def select_keyframes(n_frames: int, target: int) -> list[int]:
    """Evenly spaced frame indices (first and last included); all frames when n_frames <= target."""
    if n_frames <= 0:
        return []
    if n_frames <= target:
        return list(range(n_frames))
    return sorted({int(round(i)) for i in np.linspace(0, n_frames - 1, target)})


def mask_pixels(km: KeyframeMasks, mask_id: int) -> np.ndarray:
    return km.labels == mask_id


def _resized_copy(src: Path, dst: Path) -> tuple[tuple[int, int], float]:
    """Writes src resized to a long side of SAM3_SIDE (never upscaled); returns ((h, w) of src, scale)."""
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, SAM3_SIDE / max(w, h))
        if scale < 1.0:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
        im.save(dst, quality=92)
    return (h, w), scale


def run_masks(
    client: VisionClient,
    frames: list[Path],
    workdir: Path,
    concepts: list[str],
    *,
    threshold: float = 0.5,
    on_progress: Callable[[float], None] | None = None,
) -> list[KeyframeMasks]:
    """One sidecar `masks` call per keyframe; frames[i] becomes frame_idx i."""
    kf_dir = Path(workdir) / "kf"
    kf_dir.mkdir(parents=True, exist_ok=True)
    out: list[KeyframeMasks] = []
    for i, src in enumerate(frames):
        small = kf_dir / f"{i:06d}.jpg"
        (h, w), scale = _resized_copy(Path(src), small)
        npz = kf_dir / f"{i:06d}.npz"
        infos = client.masks(small, concepts, threshold, npz)
        with np.load(npz) as z:
            labels = np.asarray(z["labels"], dtype=np.uint8)
        inv = 1.0 / scale
        full = [
            MaskInfo(id=m.id, concepts=m.concepts, box=tuple(v * inv for v in m.box), area=int(round(m.area * inv * inv)))
            for m in infos
        ]
        out.append(KeyframeMasks(frame_idx=i, size=(h, w), labels=labels, infos=full))
        npz.unlink(missing_ok=True)
        if on_progress is not None:
            on_progress((i + 1) / len(frames))
    return out
