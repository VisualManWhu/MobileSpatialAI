"""SAM 3 concept masks through the official `sam3` package (spec 2026-11-28 §3.2).

One `set_image` per keyframe, then one `set_text_prompt` per vocabulary concept on the same
inference state. Masks from different concepts that overlap at IoU > DEDUPE_IOU are merged (the
higher-scoring mask's pixels, both concepts' scores kept) and masks below MIN_AREA_FRAC of the
image are dropped. The result is a uint8 label map at 1/4 resolution (0 = none, id = mask).
"""
from __future__ import annotations

import gc

import numpy as np
from PIL import Image

DEDUPE_IOU = 0.8
MIN_AREA_FRAC = 0.001
MAX_MASKS = 255
LABEL_SCALE = 4


def _to_numpy_masks(masks) -> np.ndarray:
    import torch

    if isinstance(masks, torch.Tensor):
        m = masks.detach().float().cpu().numpy()
    else:
        m = np.asarray(masks, dtype=np.float32)
    m = m.squeeze()
    if m.ndim == 2:
        m = m[None]
    return m > 0.5


def _to_numpy(x) -> np.ndarray:
    import torch

    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    return float(inter / np.logical_or(a, b).sum())


def merge_detections(dets: list[tuple[str, float, np.ndarray, np.ndarray]], image_hw: tuple[int, int]) -> list[dict]:
    """dets: (concept, score, mask bool [h,w], box xyxy) -> merged list of
    {"concepts": {c: s}, "mask": bool [h,w], "box": [x0,y0,x1,y1], "area": int}, best score first."""
    h, w = image_hw
    min_area = MIN_AREA_FRAC * h * w
    dets = sorted(dets, key=lambda d: -d[1])
    merged: list[dict] = []
    for concept, score, mask, box in dets:
        area = int(mask.sum())
        if area < min_area:
            continue
        for m in merged:
            if _iou(m["mask"], mask) > DEDUPE_IOU:
                m["concepts"][concept] = max(m["concepts"].get(concept, 0.0), float(score))
                break
        else:
            merged.append({"concepts": {concept: float(score)}, "mask": mask, "box": [float(v) for v in box], "area": area})
    return merged[:MAX_MASKS]


def label_map(merged: list[dict], image_hw: tuple[int, int], scale: int = LABEL_SCALE) -> np.ndarray:
    """uint8 [h/scale, w/scale]; later (lower-scoring) masks never overwrite earlier ones."""
    h, w = image_hw
    lh, lw = h // scale, w // scale
    labels = np.zeros((lh, lw), np.uint8)
    for i, m in enumerate(merged):
        small = m["mask"][: lh * scale, : lw * scale].reshape(lh, scale, lw, scale).mean(axis=(1, 3)) >= 0.5
        labels[(labels == 0) & small] = i + 1
    return labels


class Sam3Runner:
    def __init__(self, checkpoint: str, device: str):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.device = device
        self.model = build_sam3_image_model(checkpoint_path=checkpoint, device=device, load_from_HF=False)
        self.processor = Sam3Processor(self.model)

    def masks(self, image: str, concepts: list[str], threshold: float, out: str) -> list[dict]:
        import torch

        img = Image.open(image).convert("RGB")
        w, h = img.size
        dets: list[tuple[str, float, np.ndarray, np.ndarray]] = []
        # the sam3 package runs its ViT in bfloat16 (its notebooks wrap inference in autocast)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            state = self.processor.set_image(img)
            for concept in concepts:
                res = self.processor.set_text_prompt(state=state, prompt=concept)
                scores = _to_numpy(res["scores"]).reshape(-1)
                if len(scores) == 0:
                    continue
                masks = _to_numpy_masks(res["masks"])
                boxes = _to_numpy(res["boxes"]).reshape(-1, 4)
                for s, m, b in zip(scores, masks, boxes):
                    if s < threshold:
                        continue
                    b = np.array([min(max(b[0], 0.0), w), min(max(b[1], 0.0), h), min(max(b[2], 0.0), w), min(max(b[3], 0.0), h)])
                    if m.shape != (h, w):
                        m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
                    dets.append((concept, float(s), m, b))
        merged = merge_detections(dets, (h, w))
        np.savez(out, labels=label_map(merged, (h, w)), size=np.array([h, w]))
        return [{"id": i + 1, "concepts": m["concepts"], "box": m["box"], "area": m["area"]} for i, m in enumerate(merged)]

    def close(self) -> None:
        self.model = self.processor = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
