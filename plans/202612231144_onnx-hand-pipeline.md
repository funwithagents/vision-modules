# ONNX hand pipeline: `OnnxHandDetector`, `HaGRIDResNetClassifier`, a wheels-only `hand` extra, Linux arm64

**Status:** Done

Implements the settled behavior in `specs/hand.md` ("Model files and the cache", "`OnnxHandDetector` — the shipped detector", "Tests"), `specs/gesture_classifier.md` ("Vocabulary", "Module", "`HaGRIDResNetClassifier` — the shipped classifier", "Tests"), `specs/project.md` ("Platforms", the `hand` extra, the `test` group) and `specs/ci.md` (the Linux arm64 entries, the model cache). It delivers the hand pipeline on ONNX Runtime alone: a hand detector with tracking, a 19-class gesture classifier, checksum-verified model downloads, and a CI job on Linux arm64. It deliberately leaves out: the 21 landmarks on `Hand` and a finger count (`hand.md` open question 1), a wider classifier crop (`gesture_classifier.md` open question 5), any change to the face detector's MediaPipe range, and measurements on a robot (see "After this plan").

**Compatibility.** The public names change: `OnnxHandDetector` and `HaGRIDResNetClassifier` are added; `MediaPipeHandDetector`, `HaGRIDViTClassifier` and `select_device` are removed, and so is `GestureClassifier`'s `device` argument. `ensure_model` gains an optional third argument. The classifier's `labels` gain `no_gesture`. The `hand` extra no longer installs `mediapipe`, `torch` or `transformers`. A consumer that passes `device=` or imports a removed name must change with this plan ("Consumers", below). No version change.

## Scope

- `src/vision_modules/hand.py` — `ensure_model` verifies a SHA-256; the detector's pure functions; `OnnxHandDetector`; `HandStage` owns one by default; the MediaPipe hand detector and `video_ts_ms` leave this module.
- `src/vision_modules/face.py` — `video_ts_ms` moves here, its only user. No behaviour change.
- `src/vision_modules/gesture_classifier.py` — `HaGRIDResNetClassifier`; `GestureClassifier` without `device`; the ViT classifier and `select_device` removed.
- `src/vision_modules/__init__.py` — the re-exports and `__all__` follow.
- `pyproject.toml`, `uv.lock` — the `hand` extra, the `test` group, no PyTorch index or source.
- `tests/test_hand.py`, `tests/test_gesture_classifier.py`, `tests/test_core_imports.py` — fast tests for the above.
- `tests-e2e/test_hand_live.py`, `tests-e2e/test_gesture_classifier_live.py`, `tests-e2e/test_hand_pipeline_live.py`, `tests-e2e/fixtures/README.md` — the live tier on the new backends.
- `examples/hand_demo.py` — the first-run download note; nothing else (it passes neither a detector nor a device).
- `.github/workflows/ci.yml` — the model cache path, a Linux arm64 entry in `fast-tier` and `e2e`, a Windows one in `e2e`.
- `README.md` — "What's in the box", Installation, the Hand and Gesture classifier API sections, "Models and caches", the tiers' description, License.
- `specs/hand.md`, `specs/gesture_classifier.md`, `specs/project.md`, `specs/ci.md`, `specs/_index.md` — `Updated` while the code lags, back to `Implemented` when this plan is `Done`.
- `plans/_index.md` — this plan's row.

## Steps

1. **Checksums in `ensure_model`.** Add `sha256: str | None = None`. After the download to `.part`, hash the file in chunks; on a mismatch delete the `.part` and raise `ValueError` naming the path, the expected and the actual digest; then rename. An existing file returns at once, unhashed. Fast tests with a `file://` URL in `tmp_path`: a matching digest lands the file, a wrong one raises and leaves neither the file nor the `.part`, an existing file is not re-downloaded.
2. **The detector's pure functions**, public in `hand.py`, numpy only, each with fast tests on hand-built inputs:
   - `palm_anchors()` — the `(2016, 2)` table: 24×24 cells × 2, then 12×12 cells × 6, cell centres in `[0, 1]`. Test its shape, its first and last rows, and that it is built once.
   - `decode_palms(regressions, logits, min_score)` — boxes and seven keypoints in `[0, 1]` of the square input, with their sigmoid scores, for the anchors that pass. Test one anchor by hand.
   - `suppress(boxes, scores, iou=0.3)` — greedy non-maximum suppression returning kept indices, on `box_iou`.
   - `palm_region(box, keypoints, side)` and `landmarks_region(points)` — a region as `(centre_x, centre_y, size, angle)` in frame pixels, with the constants the spec gives (2.6 and 0.5; 2.0 and 0.1; the twelve landmark indices). Test an upright palm (angle 0, centre moved up) and one rotated by 90°.
   - `region_matrix(region, out=224)` and its inverse — the 2×3 affine from region to model input. Test a point through the matrix and back, and the region's corners landing on the input's corners.
3. **`OnnxHandDetector`.**
   - Constructor: validate `num_hands`; import `onnxruntime` and `PIL` (an `ImportError` re-raised naming `vision-modules[hand]`); `ensure_model` both files with the URLs and digests of the spec (confirm first that each pinned-revision URL yields the pinned digest); build the two sessions through a private module-level factory, `_new_session(path, num_threads)`, that tests replace. CPU provider only; `SessionOptions.intra_op_num_threads` set when `num_threads` is given.
   - Image operations with Pillow: the square, black-padded frame resized to 192×192 (`Image.resize`, bilinear); the region warp with `Image.transform(size, AFFINE, coefficients, BILINEAR)`, whose coefficients are the output-to-input matrix (the inverse from step 2). BGR→RGB by numpy slice.
   - `detect()`: the three steps of the spec's "Tracking", keeping a list of regions as state. `close()` clears the sessions and the list.
   - Fast tests on fake sessions (scripted palm outputs, scripted landmark outputs and presence): the four tracking cases the spec lists, plus `score` equal to the presence and a box equal to the landmarks' extremes mapped back.
4. **`HandStage` owns an `OnnxHandDetector`.** `_detector()` builds it with `num_hands=self.max_hands`. Remove `MediaPipeHandDetector` and `DEFAULT_MODEL_URL` from `hand.py`; move `video_ts_ms` to `face.py`, its only user. The owned-detector test in `tests/test_hand.py` patches `OnnxHandDetector`.
5. **`HaGRIDResNetClassifier`.**
   - `LABELS`: the 19 names in the model's output order — `dislike`, `like`, `stop_inverted`, `ok`, `mute`, `two_up`, `no_gesture`, `stop`, `peace`, `two_up_inverted`, `three`, `three2`, `call`, `one`, `rock`, `peace_inverted`, `fist`, `palm`, `four` (the release's `classes.json`).
   - Constructor: validate `input_size`; import `onnxruntime` and `PIL` (same `ImportError` rule); `ensure_model(default_model_path("hagrid-resnet18d-19.onnx"), url, sha256)`; session through the classifier's own private factory seam. The release's `.onnx.data` file is not needed: the `.onnx` loads alone.
   - `classify()`: channel swap, `np.pad(mode="edge")` to a centred square, Pillow bilinear resize, float32 `[1, S, S, 3]` with raw `0`–`255` values, one `run`, the 19 values keyed by `LABELS`.
   - Fast tests on a fake session, as the spec's "Tests" lists.
6. **`GestureClassifier`.** Drop the `device` argument and `select_device`; `_classifier()` builds `HaGRIDResNetClassifier()`. Remove `HaGRIDViTClassifier`. Update the owned-classifier test (it patches `HaGRIDResNetClassifier`, no `device`), remove the `select_device` test.
7. **Exports.** `__init__.py`: add `OnnxHandDetector`, `HaGRIDResNetClassifier`; remove the three names that are gone. `tests/test_core_imports.py`: block `cv2`, `mediapipe`, `onnxruntime` and `PIL`; assert `OnnxHandDetector()` and `HaGRIDResNetClassifier()` raise `ImportError` naming `vision-modules[hand]`.
8. **Packaging.** `hand = ["onnxruntime>=1.27,<2", "pillow>=12.3.0"]`. New group `test = ["pytest>=9.1.1"]`, and `dev` includes it in place of its own `pytest` line. Remove the `pytorch-cpu` index and the `torch` source. `uv lock`, then `uv sync --dev`. Check the lock holds no `torch`, `transformers` or NVIDIA package, and that `uv sync --locked --no-default-groups --group test --extra hand --extra opencv` resolves for Linux arm64 (`uv pip compile --python-platform aarch64-manylinux_2_28` over the same requirements is a quick way to see it).
9. **Live tier.** `test_hand_live.py` on `OnnxHandDetector`, with the second-call overlap test the spec adds. `test_gesture_classifier_live.py` on `HaGRIDResNetClassifier` (19 labels, `no_gesture` among them, scores sum to 1). `test_hand_pipeline_live.py` unchanged in what it asserts. `fixtures/README.md`: nothing but wording if a model is named.
10. **Demo.** `examples/hand_demo.py`: the first-run note names the downloads (about 53 MB). Run it on a webcam (below).
11. **CI.** In `ci.yml`: the cached path is `~/.cache/vision-modules` alone; `ubuntu-24.04-arm` joins the `fast-tier` matrix and `e2e` becomes a matrix of the two Linux runners and `windows-2025`, the arm64 entries with their own sync arguments. `tests-e2e/test_face_live.py` skips without MediaPipe. Push, and read the arm64 live log: the only skips are the ones `specs/ci.md` lists.
12. **README.** Rewrite the sections listed in Scope to match the specs: the two new class names, `[hand]` as `onnxruntime` and `pillow`, the platform paragraph (four platforms for `hand`, the system libraries only for `face-mediapipe`), the models table (three ONNX files, sizes, sources), the 19 labels, the License section (OpenCV Zoo's models Apache-2.0; the classifier's weights CC BY-SA 4.0; HaGRID under its own licence, a variant of CC BY-SA 4.0, with a link to its text).
13. **Statuses.** The four specs back to `Implemented` (file and index); this plan `Done`; `specs/ci.md`'s time budget filled in from the first green run.

## Verification

- **Fast tier:** the new tests of steps 1 to 7 fail before their step and pass after; the tier needs no network and no model, on all three `fast-tier` platforms.
- **Live tier, locally and in `e2e`:** all five `hand_<gesture>.jpg` fixtures are named correctly through the whole chain, `no_hand.jpg` publishes `present=False`. On the measurement that led here, the same chain gave the five right labels at a score of 1.00; a score far from that is a preprocessing mistake (channel order, a stretched crop, a `[0, 1]` input), not noise.
- **Detector against its reference:** on each hand fixture, the box from `OnnxHandDetector` overlaps MediaPipe 0.10.35's box for the same photo with an IoU of at least 0.9. Those boxes, in pixels of the 1440×960 photos, `(x0, y0, x1, y1)`: `fist` (629, 289, 921, 661), `one` (549, 112, 811, 717), `palm` (411, 110, 1014, 761), `stop` (563, 100, 944, 752), `three2` (483, 180, 842, 785). The design's own measurement, made with OpenCV's resize and warp, was within 8 to 22 px of them. This is the check that Pillow's resize and warp match what was measured with OpenCV.
- **Tracking, by hand:** `uv run python examples/hand_demo.py --mirror`. One hand: the box follows it and the hand-stage rate holds near its target. Hand leaves and returns: found again within a few frames. Two hands crossing sizes: the panels do not swap. Note the achieved rates in this plan before marking it `Done`.
  - Done on a synthetic 30 fps stream (fixture photos panned, turned and zoomed; the real graph and models, `target_fps` 30 and 10): 23 fps of a 25 fps stream for the hand stage and 9 fps for the classifier, with one hand and with two; a hand coming back found within 72 ms; two hands keep their slots; 76% of a core with one hand and 97% with two, on one thread per model.
  - On a live webcam, with the demo: works (2026-12-23).
- **Linux arm64:** its `fast-tier` and `e2e` entries are green.
- **Nothing left behind:** `grep -rn "torch\|transformers\|select_device\|HaGRIDViT\|MediaPipeHand" src tests tests-e2e examples README.md pyproject.toml specs` finds nothing.
- Then the full gate, all clean:

  ```
  uv run ruff check .
  uv run ruff format .
  uv run pyright
  uv run pytest
  uv run pytest tests-e2e -rs
  ```

## Consumers

`wica-interaction` is the known consumer. When it moves its `vision-modules` pin to the commit that lands this plan:

- stop passing `device=` to `GestureClassifier`, and drop the `device` key of its `hand_signs` settings or keep it as a no-op;
- drop its early imports of `mediapipe` and `transformers` for hand signs (`preload_mediapipe`, `preload_transformers`): neither is loaded any more;
- drop its own PyTorch index entry if nothing else needs it;
- its `SIGNS` table needs no change: `no_gesture` is not in it, so it already reads as no sign;
- its documentation of platforms (hand signs on Linux arm64), of the first-run downloads and of the `device` setting follows.

## After this plan

Not part of `Done`, and the reason several spec questions stay open:

1. **Measure on a Reachy Mini Wireless:** install with pip alone into the robot's app environment; achieved hand-stage and classifier rates at `max_hands` 1 and 2; CPU and memory beside the robot's daemon; `num_threads` and `input_size=224`. These decide `hand.md` open question 5 and `gesture_classifier.md` open question 6.
2. **Small, far hands** on the robot's wide-angle camera (`hand.md` open question 6).
