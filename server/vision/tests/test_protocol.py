"""The stdio loop: one JSON object per input line, one per output line, errors never kill the loop."""
import io
import json

from recon3d_vision.protocol import CheckpointMissing, classify_error, serve


class FakeRunners:
    def __init__(self, fail_load: Exception | None = None):
        self.calls: list[tuple] = []
        self.fail_load = fail_load
        self.closed = False

    def load(self, sam3_checkpoint: str, vlm: str, vlm_4bit: bool) -> float:
        self.calls.append(("load", sam3_checkpoint, vlm, vlm_4bit))
        if self.fail_load is not None:
            raise self.fail_load
        return 40.5

    def masks(self, image: str, concepts: list[str], threshold: float, out: str) -> list[dict]:
        self.calls.append(("masks", image, tuple(concepts), threshold, out))
        return [{"id": 1, "concepts": {concepts[0]: 0.9}, "box": [1.0, 2.0, 30.0, 40.0], "area": 1234}]

    def ask(self, images: list[str], prompt: str) -> str:
        self.calls.append(("ask", tuple(images), prompt))
        return "椅子"

    def close(self) -> None:
        self.closed = True


def run(lines: list[dict | str], runners: FakeRunners) -> tuple[list[dict], int]:
    stdin = io.StringIO("".join((json.dumps(l, ensure_ascii=False) if isinstance(l, dict) else l) + "\n" for l in lines))
    stdout = io.StringIO()
    code = serve(stdin, stdout, runners)
    out = [json.loads(l) for l in stdout.getvalue().splitlines() if l.strip()]
    return out, code


def test_one_response_per_request_and_quit_ends_loop(tmp_path):
    r = FakeRunners()
    out, code = run([
        {"op": "load", "sam3_checkpoint": "/x/sam3.pt", "vlm": "Qwen/Qwen3-VL-8B-Instruct", "vlm_4bit": False},
        {"op": "masks", "image": "/a.jpg", "concepts": ["chair", "table"], "threshold": 0.5, "out": "/a.npz"},
        {"op": "masks", "image": "/b.jpg", "concepts": ["door"], "threshold": 0.3, "out": "/b.npz"},
        {"op": "ask", "images": ["/g.jpg"], "prompt": "是哪一个？"},
        {"op": "quit"},
        {"op": "ask", "images": ["/never.jpg"], "prompt": "ignored after quit"},
    ], r)
    assert code == 0
    assert [o["ok"] for o in out] == [True] * 5
    assert out[0]["free_gb"] == 40.5
    assert out[1]["masks"][0]["concepts"] == {"chair": 0.9}
    assert out[3]["answer"] == "椅子"
    assert r.calls[-1][0] == "ask" and r.calls[-1][2] == "是哪一个？"
    assert r.closed


def test_malformed_and_unknown_requests_do_not_stop_the_loop():
    r = FakeRunners()
    out, code = run([
        "this is not json",
        {"op": "dance"},
        {"nope": 1},
        {"op": "ask", "images": ["/g.jpg"], "prompt": "p"},
        {"op": "quit"},
    ], r)
    assert code == 0
    assert [o["ok"] for o in out] == [False, False, False, True, True]
    assert all(o["kind"] == "protocol" for o in out[:3])
    assert "dance" in out[1]["error"]


def test_runner_errors_are_reported_with_a_kind():
    r = FakeRunners(fail_load=CheckpointMissing("/x/sam3.pt"))
    out, code = run([{"op": "load", "sam3_checkpoint": "/x/sam3.pt", "vlm": "q", "vlm_4bit": True}, {"op": "quit"}], r)
    assert out[0] == {"ok": False, "kind": "checkpoint", "error": "CheckpointMissing: /x/sam3.pt"}
    assert code == 0


def test_eof_without_quit_closes_runners_and_exits_zero():
    r = FakeRunners()
    out, code = run([{"op": "ask", "images": [], "prompt": "p"}], r)
    assert len(out) == 1 and code == 0 and r.closed


def test_classify_error_kinds():
    class OutOfMemoryError(Exception):  # torch's class, matched by name so the test needs no torch
        pass

    assert classify_error(OutOfMemoryError("CUDA out of memory")) == "oom"
    assert classify_error(RuntimeError("CUDA error: out of memory")) == "oom"
    assert classify_error(CheckpointMissing("x")) == "checkpoint"
    assert classify_error(FileNotFoundError("sam3.pt")) == "checkpoint"

    class LocalEntryNotFoundError(Exception):
        pass

    class HfHubHTTPError(Exception):
        pass

    assert classify_error(LocalEntryNotFoundError("no net")) == "download"
    assert classify_error(HfHubHTTPError("503")) == "download"
    assert classify_error(ValueError("x")) == "other"
