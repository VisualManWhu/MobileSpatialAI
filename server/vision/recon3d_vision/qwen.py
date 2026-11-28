"""Qwen3-VL label confirmation: one image (the caller builds the grid) plus a Chinese question,
greedy decoding, short answer."""
from __future__ import annotations

import gc

from PIL import Image

MAX_NEW_TOKENS = 16
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28


class QwenRunner:
    def __init__(self, model_id: str, device: str, four_bit: bool = False):
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import Qwen3VLForConditionalGeneration as Model
        except ImportError:  # transformers without Qwen3-VL: fall back to the generic multimodal loader
            from transformers import AutoModelForImageTextToText as Model

        kwargs: dict = {"device_map": device}
        if four_bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
        else:
            kwargs["dtype"] = torch.bfloat16
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        self.model = Model.from_pretrained(model_id, **kwargs).eval()

    def ask(self, images: list[str], prompt: str) -> str:
        import torch

        pil = [Image.open(p).convert("RGB") for p in images]
        content = [{"type": "image"} for _ in pil] + [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=pil, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.proc.batch_decode([new], skip_special_tokens=True)[0].strip()

    def close(self) -> None:
        self.model = self.proc = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
