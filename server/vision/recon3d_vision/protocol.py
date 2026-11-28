"""JSON-lines protocol of the vision sidecar.

One request object per stdin line, one response object per stdout line, in order. stdout carries
nothing else (model libraries that print go to stderr; see __main__). Errors are reported as
{"ok": false, "kind": ..., "error": "<Class>: <message>"} and never end the loop; only `quit` or
EOF does. Request shapes (spec 2026-11-28 §3.7, plan Task 1):

  {"op": "load", "sam3_checkpoint": str, "vlm": str, "vlm_4bit": bool}        -> {"ok": true, "free_gb": float}
  {"op": "masks", "image": str, "concepts": [str], "threshold": float, "out": str}
                                                                              -> {"ok": true, "masks": [MaskInfo...]}
  {"op": "ask", "images": [str], "prompt": str}                               -> {"ok": true, "answer": str}
  {"op": "quit"}                                                              -> {"ok": true}
"""
from __future__ import annotations

import json
import traceback
from typing import IO, Protocol


class CheckpointMissing(Exception):
    """The SAM 3 checkpoint path does not exist or cannot be read."""


class Runners(Protocol):
    def load(self, sam3_checkpoint: str, vlm: str, vlm_4bit: bool) -> float: ...
    def masks(self, image: str, concepts: list[str], threshold: float, out: str) -> list[dict]: ...
    def ask(self, images: list[str], prompt: str) -> str: ...
    def close(self) -> None: ...


KINDS = ("oom", "checkpoint", "download", "protocol", "other")


def classify_error(e: BaseException) -> str:
    """Error kind for the client: matched by class name / message so torch and huggingface_hub
    need not be imported here (and the tests need neither)."""
    names = {cls.__name__ for cls in type(e).__mro__}
    msg = str(e).lower()
    if "OutOfMemoryError" in names or "out of memory" in msg:
        return "oom"
    if "CheckpointMissing" in names or "FileNotFoundError" in names:
        return "checkpoint"
    if names & {"LocalEntryNotFoundError", "HfHubHTTPError", "GatedRepoError", "RepositoryNotFoundError", "EntryNotFoundError"}:
        return "download"
    return "other"


def _error(kind: str, e: BaseException | str) -> dict:
    text = e if isinstance(e, str) else f"{type(e).__name__}: {e}"
    return {"ok": False, "kind": kind, "error": text}


def handle(req: object, runners: Runners) -> tuple[dict, bool]:
    """(response, should_quit) for one decoded request."""
    if not isinstance(req, dict) or "op" not in req:
        return _error("protocol", "request must be an object with an 'op' field"), False
    op = req["op"]
    try:
        if op == "load":
            free = runners.load(str(req["sam3_checkpoint"]), str(req["vlm"]), bool(req.get("vlm_4bit", False)))
            return {"ok": True, "free_gb": float(free)}, False
        if op == "masks":
            masks = runners.masks(str(req["image"]), [str(c) for c in req["concepts"]], float(req.get("threshold", 0.5)), str(req["out"]))
            return {"ok": True, "masks": masks}, False
        if op == "ask":
            return {"ok": True, "answer": runners.ask([str(p) for p in req["images"]], str(req["prompt"]))}, False
        if op == "quit":
            return {"ok": True}, True
        return _error("protocol", f"unknown op {op!r}"), False
    except KeyError as e:
        return _error("protocol", f"missing field {e}"), False
    except Exception as e:  # noqa: BLE001 - every failure is reported to the client, the loop lives on
        traceback.print_exc()
        return _error(classify_error(e), e), False


def serve(stdin: IO[str], stdout: IO[str], runners: Runners) -> int:
    """Run the loop until `quit` or EOF; always closes the runners. Returns the process exit code."""
    try:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError as e:
                resp, quit_ = _error("protocol", f"bad json: {e}"), False
            else:
                resp, quit_ = handle(req, runners)
            stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            stdout.flush()
            if quit_:
                break
    finally:
        try:
            runners.close()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    return 0
