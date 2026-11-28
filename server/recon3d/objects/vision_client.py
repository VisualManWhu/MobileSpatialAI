"""Client of the vision sidecar (server/vision, a separate Python 3.12 environment).

The sidecar is spawned lazily on the first call and speaks one JSON object per line on stdin /
stdout (protocol in server/vision/recon3d_vision/protocol.py). Every call has a timeout; a dead or
silent sidecar raises VisionError with the tail of its stderr, and close() always reaps the process.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SIDECAR_PROJECT = Path(__file__).resolve().parents[2] / "vision"
STDERR_TAIL_LINES = 40
KILL_GRACE_S = 10.0


class VisionError(Exception):
    """kind: oom | checkpoint | download | protocol | timeout | other (see protocol.classify_error)."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class MaskInfo:
    id: int
    concepts: dict[str, float]
    box: tuple[float, float, float, float]  # full-image pixels, xyxy
    area: int  # full-image pixels


def default_command(project: Path = SIDECAR_PROJECT) -> list[str]:
    """The sidecar's own interpreter when its environment exists (server/vision/.venv), else `uv run`."""
    venv_python = project / ".venv" / "bin" / "python"
    if venv_python.is_file():
        return [str(venv_python), "-m", "recon3d_vision"]
    return ["uv", "run", "--project", str(project), "--no-sync", "python", "-m", "recon3d_vision"]


def sidecar_env() -> dict[str, str]:
    """The server runs under UV_PROJECT_ENVIRONMENT=<main venv>; that must not reach `uv run` for the sidecar."""
    env = dict(os.environ)
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env.pop("VIRTUAL_ENV", None)
    return env


class VisionClient:
    def __init__(self, cmd: list[str] | None = None, timeout_s: float = 600.0):
        self.cmd = list(cmd) if cmd is not None else default_command()
        self.timeout_s = timeout_s
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        self._lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------------------------------
    @property
    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.poll()

    def _start(self) -> None:
        if self._proc is not None:
            return
        log.info("vision sidecar: %s", " ".join(self.cmd))
        self._proc = subprocess.Popen(
            self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, env=sidecar_env(),
        )
        threading.Thread(target=self._pump, args=(self._proc.stdout, self._lines.put), daemon=True).start()
        threading.Thread(target=self._pump, args=(self._proc.stderr, self._stderr.append), daemon=True).start()

    @staticmethod
    def _pump(stream, sink) -> None:
        try:
            for line in stream:
                sink(line.rstrip("\n"))
        finally:
            sink(None)

    def close(self) -> None:
        p = self._proc
        if p is None:
            return
        try:
            if p.poll() is None:
                try:
                    p.stdin.write(json.dumps({"op": "quit"}) + "\n")
                    p.stdin.flush()
                except (OSError, ValueError):
                    pass
                try:
                    p.wait(timeout=KILL_GRACE_S)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        finally:
            for s in (p.stdin, p.stdout, p.stderr):
                try:
                    s.close()
                except OSError:
                    pass

    def stderr_tail(self) -> str:
        return "\n".join(l for l in self._stderr if l is not None)

    # -- protocol --------------------------------------------------------------------------------
    def _call(self, req: dict) -> dict:
        with self._lock:
            self._start()
            p = self._proc
            assert p is not None
            try:
                p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                p.stdin.flush()
            except (OSError, ValueError) as e:
                raise self._dead(f"cannot write to the vision sidecar ({e})") from e
            try:
                line = self._lines.get(timeout=self.timeout_s)
            except queue.Empty:
                p.kill()
                raise VisionError("timeout", f"vision sidecar did not answer {req.get('op')!r} within {self.timeout_s:.0f} s")
            if line is None:
                raise self._dead("vision sidecar exited")
            try:
                resp = json.loads(line)
            except ValueError as e:
                raise VisionError("protocol", f"vision sidecar sent a non-JSON line: {line[:200]!r}") from e
        if not resp.get("ok"):
            raise VisionError(str(resp.get("kind", "other")), str(resp.get("error", "vision sidecar error")))
        return resp

    def _dead(self, what: str) -> VisionError:
        p = self._proc
        code = p.poll() if p is not None else None
        tail = self.stderr_tail()
        return VisionError("other", f"{what} (exit code {code})" + (f":\n{tail}" if tail else ""))

    def load(self, sam3_checkpoint: Path, vlm: str, vlm_4bit: bool) -> float:
        resp = self._call({"op": "load", "sam3_checkpoint": str(sam3_checkpoint), "vlm": vlm, "vlm_4bit": bool(vlm_4bit)})
        return float(resp.get("free_gb", 0.0))

    def masks(self, image: Path, concepts: list[str], threshold: float, out: Path) -> list[MaskInfo]:
        resp = self._call({"op": "masks", "image": str(image), "concepts": list(concepts), "threshold": float(threshold), "out": str(out)})
        return [
            MaskInfo(id=int(m["id"]), concepts={str(k): float(v) for k, v in m["concepts"].items()},
                     box=tuple(float(v) for v in m["box"]), area=int(m["area"]))
            for m in resp["masks"]
        ]

    def ask(self, image: Path, prompt: str) -> str:
        return str(self._call({"op": "ask", "images": [str(image)], "prompt": prompt})["answer"])
