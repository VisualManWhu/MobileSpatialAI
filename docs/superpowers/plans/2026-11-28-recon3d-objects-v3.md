# Objects v3 (SAM 3 masks → Gaussian instance embeddings → 3D clustering) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the v2 object pipeline (SAM 2 tracks → voxel segments → VLM) with one whose object identity is decided in 3D: SAM 3 concept masks on ~200 keyframes supervise a 16-d per-Gaussian instance embedding trained with an in-frame contrastive loss; HDBSCAN on the embeddings yields the instances (and their highlight Gaussians directly); labels come from concept votes, the vocabulary size gate and one Qwen3-VL confirmation. Room structure is fitted on the Gaussian centres instead of rendered depth.

**Architecture:** Two Python environments on the workstation. The existing server venv (Python 3.10, torch 2.4.1, gsplat 1.5.3) keeps the pipeline, the embedding training (`embed.py`, gsplat rendering of 16-channel features), clustering (`cluster.py`, scikit-learn HDBSCAN), labelling (`label.py`) and structure (`structure.py`, rewritten). A new sidecar environment `server/vision/` (Python 3.12, torch 2.8 cu128, official `sam3` package, transformers ≥ 4.57) hosts SAM 3 and Qwen3-VL behind a JSON-lines stdio protocol (`recon3d-vision`); the pipeline spawns it per objects job through `objects/vision_client.py` and exchanges images / label maps as files in the job workdir. API, `objects.zip` layout and the phone are unchanged (`objects.json` version 3 = version 2 schema).

**Tech Stack:** main venv as today (torch 2.4.1, gsplat 1.5.3+pt24cu124, numpy/scipy, + scikit-learn ≥ 1.3); sidecar: uv-managed Python 3.12, torch 2.8.x cu128 + torchvision, the official `sam3` package (`sam3 @ git+https://github.com/facebookresearch/sam3.git`, loads the user's local `checkpoints/sam3/3c879f3/sam3.pt`), transformers ≥ 4.57 (`Qwen3VLForConditionalGeneration`), accelerate, pillow, numpy < 2 (sam3 pins it).

**Spec:** `docs/superpowers/specs/2026-11-28-recon3d-objects-v3-design.md` (supersedes §4 and §6 of the v2 spec; the v2 spec's §4.5 artifact and §5 phone sections still apply).

## Global Constraints

- User-visible strings Chinese; code, comments, commit messages English. Commits end with
  `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_01DKYXV2ibESC7X5S9FYdCgh`.
- Main venv stays Python 3.10 / torch 2.4.1 / gsplat 1.5.3 (prebuilt wheel). No transformers usage is added to the main venv; the objects side of transformers (SAM 2, Grounding DINO, Qwen2.5-VL) is deleted by Task 9, after which the main venv keeps transformers only for Depth Anything.
- Sidecar venv: `server/vision/pyproject.toml`, `requires-python = ">=3.12"`, torch/torchvision from `https://download.pytorch.org/whl/cu128`, `sam3` as a git dependency, `transformers>=4.57`. Installed by `install.sh` with `uv sync --project server/vision` (uv downloads Python 3.12 itself). Never imported by the main package; only spawned. SAM 3 weights: `Profile.objects_sam3_checkpoint` (default `<repo>/checkpoints/sam3/3c879f3/sam3.pt`, already on the workstation; `checkpoints/` is git-ignored). No Hugging Face login is needed on the server.
- Progress stage strings exactly: `识别物体 (结构)` 0→0.10, `识别物体 (分割)` 0.10→0.40, `识别物体 (嵌入)` 0.40→0.70, `识别物体 (归类)` 0.70→0.90, `识别物体 (确认)` 0.90→1.0.
- Coordinates: ARCore world, +Y up. Precise jobs use `poses_cv.npy`, fast jobs `gl_to_cv_c2w(frame.pose)` (as v1/v2). Gaussians come from `scene.ply` (`recon3d.recon.export_splat.load_ply`), their order is the `objects.bin` order (same as `scene.splat`).
- Everything (sidecar process, feature tensors) released when the run ends.
- Server tests on the workstation: `cd ~/Recon3D/server && ~/.venvs/recon3d/bin/python -m pytest -q -m "not gpu and not slow"` must stay green (257 at the start of this plan). GPU tests: `-m gpu`. Sidecar tests: `cd ~/Recon3D/server/vision && uv run pytest -q`.
- Before restarting the server for a deploy check `GET /api/v1/jobs` for active jobs (user rule); the keepalive script brings the new code up after `pkill -f recon3d-server`.
- Work on `main` directly (user's standing choice).

## Review Focus

1. **Floor not found** (camera never looked down): `fit_room` returns `floor_y=None`, supports fall back to `none`, candidates are still produced from the concept votes (the v2 failure must not recur). Tests in Task 3 and Task 7.
2. **Two adjacent same-class objects** (two chairs touching): SAM 3 gives two masks per frame → push term separates them → two clusters; the connectivity split in Task 6 must not re-merge them and the harmony IoU rule must not drop one (bboxes touch but IoU is small). Tests in Task 5 (loss), Task 6 (split), Task 7 (harmony).
3. **Background clusters**: HDBSCAN will produce clusters of wall/floor Gaussians that happened to sit under a loose mask; the "≥ 3 keyframes with IoU ≥ 0.5" vote rule and the candidate-Gaussian filter must drop them. Test in Task 6/7 with a synthetic wall cluster.
4. **Sidecar failure modes**: process dies mid-job, prints garbage, or `sam3.pt` is missing → the pipeline fails with the right Chinese message and the stderr tail in `log.txt`; no hang (per-request timeout). Tests in Task 1.
5. **16-channel rendering**: gsplat's `rasterize_to_pixels` accepts 16 channels directly (it is in the supported list); `sh_degree=None` and `render_mode="RGB"` must be used so features are alpha-blended, and the alpha image comes from the same call. GPU test in Task 5.
6. **Memory on 4M Gaussians**: `feat` + Adam ≈ 0.8 GB, the kNN graph (8 × 4M int32) ≈ 128 MB, label maps ≈ 7 MB; HDBSCAN runs on ≤ 300k candidates. Task 5/6 log peak memory and time; the acceptance checks the 10-minute budget.

---

### Task 1: Vision sidecar (SAM 3 + Qwen3-VL) and its client

**Files:**
- Create: `server/vision/pyproject.toml`, `server/vision/recon3d_vision/__init__.py`, `server/vision/recon3d_vision/__main__.py` (stdio loop), `server/vision/recon3d_vision/sam3.py`, `server/vision/recon3d_vision/qwen.py`, `server/vision/recon3d_vision/protocol.py`
- Create: `server/vision/tests/test_protocol.py` (CPU, fake models), `server/vision/tests/test_models_gpu.py` (gpu)
- Create: `server/recon3d/objects/vision_client.py`, `server/tests/test_objects_vision_client.py`, `server/tests/fixtures/fake_vision.py` (a stdio program speaking the protocol with synthetic results; used by every later CPU test)
- Modify: `server/scripts/install.sh` (step: `uv sync --project server/vision`), `server/scripts/predownload_models.sh` (Qwen3-VL through the sidecar env), `docs/setup/02-server-lab.md` (where to put `sam3.pt`)

**Interfaces:**
- Protocol (one JSON object per line on stdin → one per line on stdout; stderr is free-form logging):
  ```
  {"op":"load","sam3_checkpoint":"/abs/sam3.pt","vlm":"Qwen/Qwen3-VL-8B-Instruct","vlm_4bit":false}   -> {"ok":true,"free_gb":..}
  {"op":"masks","image":"/abs/frame.jpg","concepts":["chair","table",...],"threshold":0.5,"out":"/abs/frame.npz"}
       -> {"ok":true,"masks":[{"id":1,"concepts":{"chair":0.83},"box":[x0,y0,x1,y1],"area":12345}, ...]}
          out .npz holds "labels": uint8 [h/4, w/4] (0 = none, id = mask), "size": [h, w]
  {"op":"ask","images":["/abs/a.jpg", ...],"prompt":"..."}                   -> {"ok":true,"answer":"椅子"}
  {"op":"quit"}                                                              -> {"ok":true}
  any error                                                                  -> {"ok":false,"error":"<class>: <message>","kind":"oom|checkpoint|download|other"}
  ```
- Sidecar `masks`: `Sam3Processor.set_image` once per image, then `set_text_prompt` per concept on the same state (if the state does not reuse the image embedding, switch to the batched multi-query `Datapoint` path from the repo's `examples/sam3_image_batched_inference.ipynb`); keep detections with score ≥ threshold; dedupe masks across concepts at IoU > 0.8 (merge concept scores, keep the higher-scoring mask's pixels); drop masks < 0.1 % of the image; cap 255 masks; the 2×2 grid for `ask` is built in the main process (reuse `vlm.grid`), the sidecar only receives one image per ask.
- Client:
  ```python
  class VisionError(Exception): kind: str  # "oom" | "checkpoint" | "download" | "other" | "protocol"
  class VisionClient:
      def __init__(self, cmd: list[str] | None = None, timeout_s: float = 600.0)   # cmd default: ["uv", "run", "--project", <server/vision>, "python", "-m", "recon3d_vision"]
      def load(self, sam3_checkpoint: Path, vlm: str, vlm_4bit: bool) -> float       # free GB after load
      def masks(self, image: Path, concepts: list[str], threshold: float, out: Path) -> list[MaskInfo]
      def ask(self, image: Path, prompt: str) -> str
      def close(self) -> None                                                        # quit + wait, kill after 10 s
  @dataclass(frozen=True) class MaskInfo: id: int; concepts: dict[str, float]; box: tuple[float,float,float,float]; area: int
  ```
  `VisionClient.cmd` is overridable so tests run `[sys.executable, fixtures/fake_vision.py]`.

- [ ] **Step 1: Write failing tests.**
  - `server/vision/tests/test_protocol.py`: feed the stdio loop (with injected fake `Sam3Runner` / `QwenRunner`) a `load`, two `masks`, one `ask`, one malformed line, one `quit`; assert one response per line, the malformed line yields `ok:false kind:protocol` and the loop keeps running, `quit` ends it with exit code 0.
  - `server/tests/test_objects_vision_client.py` against `fake_vision.py`: `load` returns a float; `masks` writes the npz and returns `MaskInfo`s; `ask` returns the fake's canned answer; a fake started with `--die-after 1` makes the second call raise `VisionError(kind="other")` with the stderr tail in the message; `--missing-ckpt` makes `load` raise `kind="checkpoint"`; `--hang` with `timeout_s=1` raises within 2 s and `close()` kills it.
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** sidecar package + client. Error classification in the sidecar: `torch.OutOfMemoryError` → `oom`; SAM 3 checkpoint path missing/unreadable → `checkpoint`; `HfHubHTTPError` / `LocalEntryNotFoundError` while loading Qwen → `download`. The client maps `checkpoint` → `SAM 3 权重不存在，请把 sam3.pt 放到 checkpoints/sam3/ 下`, `download` → existing `模型下载失败，请检查网络`, `oom` → existing OOM message (Task 9 wires these into `objects_failure_message`).
- [ ] **Step 4: Run → PASS** (CPU). Then on the workstation: `cd server/vision && uv sync` (first time downloads Python 3.12 + torch cu128 ≈ 3 GB and builds the `sam3` git package); run `test_models_gpu.py` with the local `sam3.pt`: one real image (any capture frame) with concepts `["door","chair","table"]` returns ≥ 1 mask with a box inside the image; `ask` on the same image with a 3-option prompt returns one of the options or `不确定`. Record load time and resident memory of both models in the test log.
- [ ] **Step 5: Commit** `feat(objects): vision sidecar (SAM 3 + Qwen3-VL in a Python 3.12 env) and its stdio client`.

---

### Task 2: Vocabulary — SAM 3 concept phrases

**Files:**
- Modify: `server/recon3d/objects/vocab.py`, `server/tests/test_objects_vocab_table.py`

**Interfaces:**
- `VocabEntry` gains `concept: str` (SAM 3 noun phrase; defaults to `en`, overridden where a more specific phrase helps: `"potted plant"` for plant, `"picture frame"`, `"trash can"`, `"floor lamp"`, `"ceiling light"`).
- New: `def concepts() -> list[str]` (unique phrases, vocabulary order), `def entries_for_concept(phrase: str) -> list[VocabEntry]`.
- `candidates(size_lwh, support, level)` gets a keyword `size_tol_m=0.05` (spec §3.5; the v2 default stays 0.03 for the old callers until Task 9 removes them).
- `prompt_batches` / `label_of` stay until Task 9 deletes `detect.py`.

- [ ] **Step 1: Write failing tests**: every entry has a non-empty concept; `concepts()` has no duplicates; `entries_for_concept("table")` returns the table entry only; `candidates((0.5, 0.4, 0.74), "none", "furniture", size_tol_m=0.05)` includes `chair`.
- [ ] **Step 2: Run → FAIL.** **Step 3: Implement.** **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(objects): vocabulary carries SAM 3 concept phrases`.

---

### Task 3: Room structure from Gaussian centres

**Files:**
- Rewrite: `server/recon3d/objects/structure.py` (keep `Wall`, `Room` dataclasses and `Room.wall_distance / inside_xz / floor_at / ceiling_at / to_json`; replace the fitting)
- Rewrite: `server/tests/test_objects_structure.py`

**Interfaces:**
```python
def gaussian_points(means: np.ndarray, opacities: np.ndarray, min_opacity: float = 0.3, max_points: int = 300_000, seed: int = 0) -> np.ndarray
def fit_room(points: np.ndarray, cam_positions: np.ndarray, *, bin_m=0.02, floor_min_frac=0.03, plane_tilt_deg=3.0,
             wall_min_points=2000, wall_min_len_m=1.5, wall_inlier_m=0.05, merge_deg=10.0, merge_dist_m=0.3,
             max_walls=8, seed=0) -> Room
```
Floor: y-histogram peak search from below (spec §3.1 rule), least-squares plane on the peak band, tilt check. Ceiling: same from above, must be above all cameras. Walls: points outside floor/ceiling bands → XZ 2D line RANSAC (sequential, peel inliers), length along the line from the 2–98 percentile of inliers, merge rule, `max_walls` cap with a log line when exceeded. `depth_point_cloud` is deleted.

- [ ] **Step 1: Write failing tests** on a synthetic room sampled on Gaussian-like points (floor 4×5 m, ceiling 2.6 m, 4 walls, 20 % interior noise, a 0.75 m table top plane): floor ≈ 0 ± 0.02, ceiling ≈ 2.6, 4 walls inward-facing, the table top is **not** the floor; no-floor variant → `None` and still 4 walls; a long corridor with 12 wall segments → ≤ 8 walls; an outdoor-like cloud (no vertical planes) → 0 walls and `inside_xz` all True.
- [ ] **Step 2: Run → FAIL.** **Step 3: Implement.** **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(objects): room structure fitted on Gaussian centres (histogram floor, top-view RANSAC walls)`.

---

### Task 4: Keyframe masks via SAM 3

**Files:**
- Create: `server/recon3d/objects/masks.py`, `server/tests/test_objects_masks.py`

**Interfaces:**
```python
@dataclass
class KeyframeMasks:
    frame_idx: int; size: tuple[int, int]           # full image h, w
    labels: np.ndarray                               # uint8 [h/4, w/4], 0 = none
    infos: list[MaskInfo]                            # id → concepts/scores/box/area
def select_keyframes(n_frames: int, target: int) -> list[int]                       # evenly spaced, all when n ≤ target
def run_masks(client: VisionClient, frames: list[Path], workdir: Path, concepts: list[str], *,
              threshold: float = 0.5, on_progress=None) -> list[KeyframeMasks]
def mask_pixels(km: KeyframeMasks, mask_id: int) -> np.ndarray                      # bool [h/4, w/4]
```
`run_masks` resizes long side to 1008 px into `workdir/kf/<idx>.jpg` before calling the sidecar (the sidecar's own processor would resize anyway; doing it here keeps the file small), scales boxes back to full-image pixels.

- [ ] **Step 1: Write failing tests** with `fake_vision.py` (returns two rectangular masks per image with concepts `{"chair": 0.9}` and `{"table": 0.8, "desk": 0.6}`): `select_keyframes(1123, 200)` → 200 indices, first 0, last 1122, strictly increasing; `select_keyframes(169, 200)` → all; `run_masks` on 3 synthetic JPEGs returns 3 `KeyframeMasks` with labels of shape `(h//4, w//4)`, boxes in full-image pixels, progress called 3 times; a sidecar error propagates as `VisionError`.
- [ ] **Step 2: Run → FAIL.** **Step 3: Implement.** **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(objects): SAM 3 concept masks on evenly spaced keyframes`.

---

### Task 5: Per-Gaussian instance embedding

**Files:**
- Create: `server/recon3d/objects/embed.py`, `server/tests/test_objects_embed.py`

**Interfaces:**
```python
EMBED_DIM = 16; PUSH_MARGIN = 1.0; PIX_PER_MASK = 256; BG_PIX = 512; KNN_K = 8; KNN_MAX_M = 0.05; REG_3D = 0.1
def contrastive_loss(feat_px: torch.Tensor, group: torch.Tensor, margin: float = PUSH_MARGIN) -> tuple[torch.Tensor, torch.Tensor]
    # feat_px [P, D] sampled pixel features, group [P] int (0 = background group, k = mask k); returns (pull, push)
def sample_pixels(labels: np.ndarray, alpha: np.ndarray, rng, pix_per_mask=PIX_PER_MASK, bg_pix=BG_PIX) -> tuple[np.ndarray, np.ndarray]
    # (flat pixel indices, group ids); only pixels with alpha > 0.5; background = label 0
def knn_graph(means: np.ndarray, k=KNN_K, max_m=KNN_MAX_M) -> tuple[np.ndarray, np.ndarray]   # (src, dst) int64 pairs, cKDTree
def smooth_loss(feat: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_sample: int, gen) -> torch.Tensor
def render_features(splats, feat: torch.Tensor, viewmat, K, w, h) -> tuple[torch.Tensor, torch.Tensor]   # [h,w,D], alpha [h,w]
def train_embedding(splats, keyframes: list[KeyframeMasks], viewmats, Ks, *, steps=3000, lr=5e-3, device="cuda",
                    on_progress=None, log=None) -> torch.Tensor   # feat [N, D] detached, on device
```
Rendering: `gsplat.rasterization(means, quats, scales, opacities, colors=feat, viewmats, Ks, width, height, sh_degree=None, render_mode="RGB", packed=True)` at the label-map resolution (w/4, h/4; K scaled accordingly); the alpha from the same call.

- [ ] **Step 1: Write failing tests.**
  - CPU: `contrastive_loss` on two well-separated groups → pull ≈ 0 and push = 0; on two identical groups → push = margin²; 50 Adam steps on 3 groups from random init make the between-group distance ≥ margin and within-group std < 0.1.
  - CPU: `sample_pixels` respects alpha > 0.5, caps per-mask counts, returns an empty background group when no background pixel is opaque.
  - CPU: `knn_graph` on a 3-cluster point set never links across clusters 1 m apart.
  - GPU (`@pytest.mark.gpu`): synthetic scene of two Gaussian blobs 0.5 m apart (2 × 500 Gaussians, from `tests/fixtures/synthetic.py` style), 6 views, labels = projected blob masks (ids 1 / 2); `train_embedding(steps=300)` → mean feature distance between blobs > 0.8 and within-blob std < 0.15; peak memory and time printed.
- [ ] **Step 2: Run → FAIL.** **Step 3: Implement.** **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(objects): per-Gaussian instance embedding trained from keyframe masks (in-frame contrastive + 3D smoothness)`.

---

### Task 6: Candidates, HDBSCAN, connectivity split, cluster masks

**Files:**
- Create: `server/recon3d/objects/cluster.py`, `server/tests/test_objects_cluster.py`
- Modify: `server/pyproject.toml` (`scikit-learn>=1.3`), `uv.lock`

**Interfaces:**
```python
@dataclass
class Instance:
    cid: int; gaussian_idx: np.ndarray            # indices into the splat arrays
    center: np.ndarray; bbox_min: np.ndarray; bbox_max: np.ndarray; size_lwh: tuple[float, float, float]
    frame_masks: dict[int, np.ndarray]           # keyframe idx → bool [h/4, w/4] (filled by render_instance_masks)
def mask_hits(means: np.ndarray, keyframes, viewmats, Ks, visible: Callable[[int], np.ndarray]) -> np.ndarray
    # [N] int: number of keyframes where the Gaussian is visible (visible(frame) → bool [N], injectable) and its centre projects onto a mask pixel
def candidate_mask(opacities, hits, min_opacity=0.1, min_hits=3) -> np.ndarray
def cluster_embeddings(feat: np.ndarray, cand: np.ndarray, *, min_cluster_size=300, min_samples=20, max_fit=300_000,
                       assign_radius=PUSH_MARGIN / 2, seed=0) -> np.ndarray     # [N] int, 0 = background, k ≥ 1 clusters
def split_disconnected(means, labels, voxel_m=0.05, gap_m=0.3, min_part=300) -> np.ndarray
def instances_from_labels(means, labels) -> list[Instance]                     # bbox 2–98 percentile, size in gravity frame
def render_instance_masks(splats, instances, keyframes, viewmats, Ks, render) -> None   # render injectable; alpha > 0.5
def visible_gaussians(splats, viewmat, K, w, h) -> np.ndarray                  # gsplat packed render: gaussian_ids with radii > 0 (GPU)
```

- [ ] **Step 1: Write failing tests** (CPU, features synthetic): three tight feature clusters (300/400/50 points) plus 2000 uniform noise → `cluster_embeddings` gives exactly 2 clusters (the 50-point one and the noise go to 0); candidates beyond `max_fit` are assigned by nearest centre within radius, others 0; `split_disconnected` splits one label spanning two blobs 1 m apart into two and leaves a contiguous one alone (Review Focus 2); `mask_hits` with an injected `visible` counts only visible + on-mask frames; `instances_from_labels` sizes a 1×0.5×0.8 box correctly in the rotated (45° about Y) case. GPU: `visible_gaussians` on the two-blob scene marks the occluded blob as not visible from a view where the near blob covers it.
- [ ] **Step 2: Run → FAIL.** **Step 3: Implement.** **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(objects): instances from HDBSCAN on the embeddings, with mask-coverage candidates and connectivity split`.

---

### Task 7: Labelling — concept votes, size gate, one VLM ask, harmony

**Files:**
- Create: `server/recon3d/objects/label.py` (move `PROMPT`, `parse_answer`, `build_prompt`, `harmony_filter`, `door_window_ok` from `verify.py`; adapt to `Instance`), `server/tests/test_objects_label.py`
- Modify: `server/recon3d/objects/vlm.py` → only `grid()` remains (the model client moved to the sidecar)

**Interfaces:**
```python
@dataclass
class Vote: concept_scores: dict[str, float]; views: int
def vote(inst: Instance, keyframes: list[KeyframeMasks], min_iou=0.5) -> Vote
def candidates_for(inst: Instance, v: Vote, support: str, top=3, size_tol_m=0.05) -> list[VocabEntry]   # votes → entries → size gate
def best_views(inst: Instance, viewmats, n=4) -> list[int]       # largest mask area, most spread camera directions
def crops_for(inst, frames, keyframes, view_idxs, pad=0.2) -> list[Image.Image]
def confirm_once(ask: Callable[[Image.Image, str], str], inst, support, options, crops) -> VocabEntry | None
def confidence(v: Vote, chosen: VocabEntry, options) -> float
def label_instances(instances, keyframes, room, frames, ask, *, log) -> list[Labeled]   # furniture (by volume desc) then items; harmony at the end
```
Support (`floor` / `on:<id>` / `wall:<id>` / `none`) is computed from `room` with the v2 rules but only reported.

- [ ] **Step 1: Write failing tests** (CPU, fake `ask`): votes accumulate across frames and ignore frames below IoU 0.5; an instance matched in only 2 frames is dropped; a wall-shaped cluster (2.5 × 0.1 × 2.6 m) gets no candidates even with a `cabinet` vote (size gate) → dropped; `floor_y=None` room still yields candidates and `support == "none"` (Review Focus 1); two touching chairs survive harmony (bbox IoU < 0.3); an item inside a desk's bbox (IoU > 0.5) is dropped; the fake answering `不确定` drops the instance; the fake answering `「椅子」` is accepted after punctuation strip (v2 rule kept).
- [ ] **Step 2: Run → FAIL.** **Step 3: Implement.** **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(objects): labels from concept votes, size gate and one VLM confirmation`.

---

### Task 8: Structure assignment and table version 3

**Files:**
- Modify: `server/recon3d/objects/assign.py` (delete `assign_by_voxels`; `assign_structure` takes the already-set object ids and never overwrites a non-zero id), `server/recon3d/objects/table.py` (`VERSION = 3`, `frames_used` = keyframe count), tests `test_objects_assign.py`, `test_objects_vocab_table.py`

- [ ] **Step 1: Write failing tests**: a Gaussian 2 cm above the floor that belongs to instance 3 stays 3 after `assign_structure`; one that belongs to nothing becomes the floor id; `write_objects` writes `"version": 3` and the phone-facing fields unchanged.
- [ ] **Step 2–4.** **Step 5: Commit** `feat(objects): structure assignment keeps instance ids; objects.json version 3`.

---

### Task 9: Pipeline v3, profile, failure messages, deletions, scripts, docs

**Files:**
- Rewrite: `server/recon3d/objects/pipeline.py` (`run_objects(job_dir, profile, on_progress) -> int`, same signature)
- Modify: `server/recon3d/config.py` (drop `objects_detector`, `objects_sam`; add `objects_sam3_checkpoint` (repo-relative default `checkpoints/sam3/3c879f3/sam3.pt`, overridable by env `RECON3D_SAM3_CKPT`), `objects_keyframes` 200/80, `objects_embed_steps` 3000/1500; `objects_vlm` → `Qwen/Qwen3-VL-8B-Instruct` / `Qwen/Qwen3-VL-4B-Instruct` with `objects_vlm_4bit` False/True), `server/recon3d/jobs/worker.py` (`objects_failure_message`: `VisionError.kind` → messages from Task 1), `server/scripts/predownload_models.sh`, `server/scripts/install.sh` (already from Task 1; verify), `docs/api.md` (`version: 3`, new progress stage names, new failure message), `docs/setup/02-server-lab.md`, `docs/acceptance/phase2.md` (new §5 template)
- Delete: `objects/track.py`, `objects/segments.py`, `objects/detect.py`, `objects/render_depth.py`, `objects/verify.py`, their tests (`test_objects_track.py`, `test_objects_segments.py`, `test_objects_detect.py`, `test_objects_render_depth.py`, `test_objects_verify.py`, `test_objects_vlm.py`), `vocab.prompt_batches` / `label_of`
- Modify: `server/pyproject.toml` (drop `torchvision`, `bitsandbytes`, `accelerate` if nothing else uses them — check `uv run python -c` imports first; `transformers` stays for Depth Anything), `uv.lock`
- Rewrite: `server/tests/test_objects_pipeline.py` (fake vision client, fake embedding/cluster renders injected through the module-level factories, synthetic job dir)

**Pipeline order** (spec §3): load `scene.ply` + capture + poses → structure (0→0.10) → spawn sidecar, `load`, masks on keyframes (0.10→0.40) → embedding (0.40→0.70) → candidates, HDBSCAN, split, instance masks (0.70→0.90) → votes, size gate, VLM asks, harmony, door/window geometry, structure assignment, thumbs, relations, `write_objects` (0.90→1.0) → sidecar `quit`, free tensors. `RECON3D_DUMP_OBJECTS=1` writes `feat.npy` and `clusters.npy` into the job dir. Log one line per stage with its seconds, plus `masks: F keyframes, M masks`, `embed: steps, peak GB`, `cluster: candidates, clusters, split`, `label: instances → confirmed, asks`.

- [ ] **Step 1: Write failing tests**: synthetic end-to-end run with fakes produces `objects.zip` with version 3, the five progress stages in order with monotone progress, log lines for each stage; sidecar `checkpoint` error → `objects_failure_message` returns the missing-sam3.pt message; profile fields as above; `RECON3D_DUMP_OBJECTS` writes the two npy files.
- [ ] **Step 2: Run → FAIL.** **Step 3: Implement + deletions + docs.** **Step 4: Run → PASS** (full CPU suite green; count noted in the commit body).
- [ ] **Step 5: Commit** `feat(objects): pipeline v3 — structure, SAM 3 masks, Gaussian embeddings, 3D clustering, VLM confirmation` (deletions in the same commit so `main` never has a half-wired pipeline).

---

### Task 10: Phone check

**Files:**
- Verify only: `android/app/src/main/java/dev/recon3d/viewer/ObjectsTable.kt` parses `version ≥ 2` tables identically (no code change expected); add `test_objects_table_version3_parses_like_v2` in the existing JVM test file if the parser branches on `== 2`.

- [ ] **Step 1:** read the parser; if it accepts any version with the v2 fields, record that in the plan ledger and skip. Otherwise one test + one-line fix, commit `fix(android): accept objects.json version 3`.

---

### Task 11: Workstation deployment and GPU acceptance

**Files:**
- Modify: `docs/acceptance/phase2.md` §5 (results)

- [ ] **Step 1:** on the workstation `bash server/scripts/install.sh` (syncs both envs), check `checkpoints/sam3/3c879f3/sam3.pt` is present, `bash server/scripts/predownload_models.sh server` (Qwen3-VL-8B); restart the server when no job is active.
- [ ] **Step 2:** `POST /api/v1/jobs/40a80bd6c17f/objects` (office scene) with `RECON3D_DUMP_OBJECTS=1` in the server environment; record the five stage times and total (≤ 10 min), masks / clusters / confirmed counts from `log.txt`.
- [ ] **Step 3:** GPU tests: `pytest -q -m gpu tests/test_objects_embed.py tests/test_objects_cluster.py` and `cd server/vision && uv run pytest -q tests/test_models_gpu.py` → PASS.
- [ ] **Step 4:** phone acceptance per spec §6 items 1–7 on the office scene; then the user's door/window room (precise reconstruction) items 1–4. For each miss, decide between a constant (margin, `min_cluster_size`, vote IoU, size tolerance) and a rule, apply, re-run, note the change in §5.
- [ ] **Step 5: Commit** `docs: objects v3 acceptance on the workstation`.
