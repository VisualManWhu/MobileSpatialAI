"""VisionClient against the fake sidecar (tests/fixtures/fake_vision.py)."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from recon3d.objects.vision_client import MaskInfo, VisionClient, VisionError

FAKE = Path(__file__).parent / "fixtures" / "fake_vision.py"


def fake(*args: str, timeout_s: float = 10.0) -> VisionClient:
    return VisionClient(cmd=[sys.executable, str(FAKE), *args], timeout_s=timeout_s)


@pytest.fixture
def image(tmp_path) -> Path:
    p = tmp_path / "frame.jpg"
    Image.new("RGB", (160, 120), "gray").save(p)
    return p


def test_load_masks_ask_roundtrip(tmp_path, image):
    c = fake("--answer", "桌子")
    try:
        assert c.load(Path("/x/sam3.pt"), "Qwen/Qwen3-VL-8B-Instruct", False) == 40.0
        out = tmp_path / "frame.npz"
        infos = c.masks(image, ["chair", "table", "desk"], 0.5, out)
        assert [m.id for m in infos] == [1, 2]
        assert infos[0] == MaskInfo(id=1, concepts={"chair": 0.9}, box=infos[0].box, area=infos[0].area)
        assert infos[1].concepts == {"table": 0.8, "desk": 0.6}
        with np.load(out) as z:
            assert z["labels"].shape == (30, 40) and z["labels"].dtype == np.uint8
            assert tuple(z["size"]) == (120, 160)
            assert set(np.unique(z["labels"])) == {0, 1, 2}
        assert c.ask(image, "它是哪一个？") == "桌子"
    finally:
        c.close()
    assert c.returncode == 0


def test_client_is_lazy_and_close_is_idempotent():
    c = fake()
    assert c.returncode is None  # not started
    c.close()
    c.close()


def test_sidecar_death_raises_with_stderr_tail(image, tmp_path):
    c = fake("--die-after", "1")
    try:
        c.load(Path("/x/sam3.pt"), "q", False)
        with pytest.raises(VisionError) as exc:
            c.masks(image, ["chair"], 0.5, tmp_path / "o.npz")
        assert exc.value.kind == "other"
        assert "fake sidecar died" in str(exc.value)
    finally:
        c.close()


def test_missing_checkpoint_kind(image):
    c = fake("--missing-ckpt")
    try:
        with pytest.raises(VisionError) as exc:
            c.load(Path("/x/sam3.pt"), "q", False)
        assert exc.value.kind == "checkpoint"
        assert "/x/sam3.pt" in str(exc.value)
    finally:
        c.close()


def test_timeout_raises_and_close_kills(image):
    c = fake("--hang", timeout_s=1.0)
    t0 = time.monotonic()
    with pytest.raises(VisionError) as exc:
        c.load(Path("/x/sam3.pt"), "q", False)
    assert exc.value.kind == "timeout"
    assert time.monotonic() - t0 < 3.0
    c.close()
    assert c.returncode is not None


def test_default_command_prefers_the_sidecar_venv_and_strips_the_main_env(tmp_path, monkeypatch):
    from recon3d.objects.vision_client import default_command, sidecar_env

    assert default_command(tmp_path) == ["uv", "run", "--project", str(tmp_path), "--no-sync", "python", "-m", "recon3d_vision"]
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").write_text("")
    assert default_command(tmp_path) == [str(tmp_path / ".venv" / "bin" / "python"), "-m", "recon3d_vision"]
    # the server exports UV_PROJECT_ENVIRONMENT=<main venv> (run.sh); passing it on made `uv run` pick Python 3.10
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/x/main-venv")
    assert "UV_PROJECT_ENVIRONMENT" not in sidecar_env()
    assert VisionClient().cmd[-1] == "recon3d_vision"
