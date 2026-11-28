"""The real runners behind the protocol: SAM 3 (official package, local sam3.pt) and Qwen3-VL."""
from __future__ import annotations

import os

from recon3d_vision.protocol import CheckpointMissing


class ModelRunners:
    def __init__(self) -> None:
        self._sam3 = None
        self._qwen = None

    def load(self, sam3_checkpoint: str, vlm: str, vlm_4bit: bool) -> float:
        import torch

        from recon3d_vision.qwen import QwenRunner
        from recon3d_vision.sam3 import Sam3Runner

        if not os.path.isfile(sam3_checkpoint):
            raise CheckpointMissing(sam3_checkpoint)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._sam3 = Sam3Runner(sam3_checkpoint, device)
        self._qwen = QwenRunner(vlm, device, four_bit=vlm_4bit)
        if device == "cuda":
            free, _total = torch.cuda.mem_get_info()
            return free / 2**30
        return 0.0

    def masks(self, image: str, concepts: list[str], threshold: float, out: str) -> list[dict]:
        if self._sam3 is None:
            raise RuntimeError("load first")
        return self._sam3.masks(image, concepts, threshold, out)

    def ask(self, images: list[str], prompt: str) -> str:
        if self._qwen is None:
            raise RuntimeError("load first")
        return self._qwen.ask(images, prompt)

    def close(self) -> None:
        for r in (self._sam3, self._qwen):
            if r is not None:
                r.close()
        self._sam3 = self._qwen = None
