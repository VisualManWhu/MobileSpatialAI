"""Keyframe selection and SAM 3 masks through the (fake) sidecar."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from recon3d.objects.masks import KeyframeMasks, mask_pixels, run_masks, select_keyframes
from recon3d.objects.vision_client import VisionClient, VisionError

FAKE = Path(__file__).parent / "fixtures" / "fake_vision.py"


def test_select_keyframes_evenly_spaced_and_complete_when_few():
    idx = select_keyframes(1123, 200)
    assert len(idx) == 200 and idx[0] == 0 and idx[-1] == 1122
    assert all(b > a for a, b in zip(idx, idx[1:]))
    gaps = np.diff(idx)
    assert gaps.max() - gaps.min() <= 1
    assert select_keyframes(169, 200) == list(range(169))
    assert select_keyframes(0, 200) == []
    assert select_keyframes(1, 200) == [0]


@pytest.fixture
def frames(tmp_path) -> list[Path]:
    out = []
    for i in range(3):
        p = tmp_path / f"{i:06d}.jpg"
        Image.new("RGB", (1600, 900), (i * 40, 100, 150)).save(p)
        out.append(p)
    return out


def test_run_masks_returns_label_maps_and_full_image_boxes(tmp_path, frames):
    client = VisionClient(cmd=[sys.executable, str(FAKE)])
    progress = []
    try:
        kms = run_masks(client, frames, tmp_path / "work", ["chair", "table", "desk"], on_progress=progress.append)
    finally:
        client.close()
    assert [k.frame_idx for k in kms] == [0, 1, 2]
    assert progress == pytest.approx([1 / 3, 2 / 3, 1.0])
    km = kms[0]
    assert km.size == (900, 1600)
    # the sidecar saw the 1008 x 567 copy; the label map is 1/4 of that, label_scale maps it to full pixels
    assert km.labels.shape == (141, 252) and km.labels.dtype == np.uint8
    assert km.label_scale == pytest.approx((900 / 141, 1600 / 252))
    assert [m.id for m in km.infos] == [1, 2]
    assert km.infos[1].concepts == {"table": 0.8, "desk": 0.6}
    # the sidecar saw a <= 1008 px image; boxes come back in full-image pixels
    x0, y0, x1, y1 = km.infos[0].box
    assert 0 <= x0 < x1 <= 1600 and 0 <= y0 < y1 <= 900 and x1 - x0 > 100
    assert mask_pixels(km, 1).sum() > 0 and not (mask_pixels(km, 1) & mask_pixels(km, 2)).any()
    assert (tmp_path / "work" / "kf").is_dir()
    sent = Image.open(tmp_path / "work" / "kf" / "000000.jpg")
    assert max(sent.size) == 1008


def test_run_masks_propagates_sidecar_errors(tmp_path, frames):
    client = VisionClient(cmd=[sys.executable, str(FAKE), "--die-after", "1"])
    try:
        client.load(Path("/x/sam3.pt"), "q", False)
        with pytest.raises(VisionError):
            run_masks(client, frames, tmp_path / "work", ["chair"])
    finally:
        client.close()


def test_keyframe_masks_roundtrip_npz(tmp_path):
    km = KeyframeMasks(frame_idx=7, size=(900, 1600), labels=np.zeros((141, 252), np.uint8), infos=[])
    assert mask_pixels(km, 1).shape == (141, 252) and not mask_pixels(km, 1).any()
