---
code:
  - src/vision_modules/hand.py
tests:
  - tests/test_hand.py
  - tests-e2e/test_hand_live.py
  - tests-e2e/test_hand_pipeline_live.py
---

# Hand

**Status:** Implemented

## Purpose

The shared hand front-end: one stage that finds the hands in each frame and cuts a padded crop per hand, **once per frame**, and publishes them as a `HandResult` for every hand-based module to consume. It exists so a module that needs a hand image ([gesture_classifier.md](gesture_classifier.md) today, any future hand module) gets an accurate, already-cropped input without running its own detection. Its job is **detect, select and crop** — nothing more is extracted from the detector in this version. It is a `Stage` from [pipeline.md](pipeline.md) over any `Upstream[FrameLike]` ([stream.md](stream.md)) — the shipped `StreamProvider`, or a host's own frame slot.

## Decided

### One count: `max_hands`

`max_hands` (default **2**) is both how many hands the owned detector is asked to find (`OnnxHandDetector(num_hands=max_hands)`) and the cap on how many hands are published in `HandResult.hands` — and therefore how many hands downstream modules ([gesture_classifier.md](gesture_classifier.md)) classify. One knob, deliberately: a caller who wants two hands classified sets 2 and gets two detected, two published, two classified.

The trade this makes with the shipped backend must be understood: the detector **tracks** from one call to the next and only runs palm detection while it is tracking fewer than `num_hands` hands, and it never returns more hands than `num_hands`. So with `max_hands=1` the stage sees exactly one candidate — the first hand the detector locked onto — and a second, bigger hand entering the frame is not considered until the first is lost; the selection rule below cannot help, because it has nothing to choose among. With `max_hands=2` (the default) both hands of one person are detected and published, which is the case that matters. Choosing the best `N` out of more than `N` tracked hands would need a separate detector capacity (open question 2); it is not built.

### `Hand` and `HandResult`

`Hand` — frozen dataclass, one detected hand:

| Field | Type | Meaning |
|---|---|---|
| `bbox` | `tuple[int, int, int, int]` | `(x0, y0, x1, y1)` in full-frame pixels, **padded and clamped** to the frame |
| `crop` | `np.ndarray \| None` | BGR `image[y0:y1, x0:x1]` of the padded box, **an independent copy**; `None` only if the clamped box has zero area (hand at the frame edge) |
| `score` | `float` | the detector's per-hand score — for `OnnxHandDetector`, the landmark model's **hand presence** score in `[0, 1]`: how sure it is that the region it was given holds a hand |

`HandResult(Result)` — frozen: `frame_id`, `ts`, `present`, `timings` (one `StageTiming`, the hand stage's own: when it picked the frame up and when detection, selection and cropping were done — [pipeline.md](pipeline.md) "Stage timings"), plus:

- `hands: tuple[Hand, ...]` — at most `max_hands` hands, chosen and ordered by the selection rule below. Empty when none; `present == bool(hands)`.
- `first: Hand | None` — convenience: `hands[0]` or `None`.

- **The crop is copied** before publishing: a slice is a view into the shared frame buffer ([stream.md](stream.md)); copying is cheap (a small region) and lets a classifier preprocess freely.
- **Nothing else from the detector is published.** The 21 landmarks and the handedness are computed on the way to the box but stay internal. If a later module needs them, they are added to `Hand` as new optional fields — an additive, non-breaking change (open question 1).

### Selection: rank, hysteresis, slot stability

Whatever the detector returns, the stage decides which candidates are published and in what order with one pure rule, `select_hands(candidates, previous, max_hands, rank, hysteresis)`, applied every frame. It matters in two situations: a detector that returns **more** candidates than `max_hands` (a borrowed detector with a larger capacity — never the owned one, see above), where it picks which ones; and every multi-hand frame, where it fixes the **order** so `hands[i]` does not jump between physical hands.

1. **Rank key.** Each candidate gets a key by `rank`:
   - `"area"` (default) — the area of its **unpadded normalized** box, `(x1 - x0) * (y1 - y0)`. The biggest hand is the closest hand, which is almost always the one the user means. Normalized area is aspect-agnostic; all candidates on a frame share the same frame, so it ranks the same as pixel area.
   - `"score"` — `DetectedHand.score`, the detector's confidence.
2. **Match against the previous frame.** Candidates are matched to the hands the stage **published on its previous processed frame** (kept as their unpadded normalized boxes) by intersection-over-union, greedily from the highest IoU pair down, each side used at most once, and only for pairs with IoU `>= MATCH_IOU` (`0.3`, a module constant, not a knob). A matched candidate is an **incumbent** of the slot its previous box occupied; every other candidate is a **newcomer**.
3. **Hysteresis.** An incumbent's key is multiplied by `(1 + hysteresis)` before comparing. With the default `hysteresis=0.2`, a newcomer must be more than 20 % bigger (or higher-scoring) than a published hand to displace it, so two similar hands do not flicker in and out of the result from frame to frame. `hysteresis=0` gives pure ranking. Must be `>= 0`.
4. **Choose.** Sort all candidates by their (boosted) key, descending, stable on detector order for ties; keep the first `max_hands`.
5. **Order: slot-stable.** The kept **incumbents keep their previous slot order** (relative order among themselves); the kept **newcomers follow, in rank order**. So `hands[i]` stays the same physical hand as long as it stays detected and selected — a two-hand consumer (one panel per hand in [hand_demo.md](hand_demo.md), a per-hand file from `save_crops` in [snapshot.md](snapshot.md)) does not see the two hands trade indices because their sizes crossed. The rank order is therefore what a set of hands is published in when it **first** appears; after that, order is stability, not rank.

Consequences worth naming:

- With `max_hands=1` and a detector that returns several candidates, this is exactly "pick the biggest hand, and keep it until a clearly bigger one shows up". With the owned detector at `max_hands=1` there is only ever one candidate, so the rule is a pass-through.
- Slot stability is **not** identity across a gap: when a hand leaves and its slot is vacated, the next newcomer may take that index. A stable `track_id` that survives occlusion is still open question 3. There is no time decay: "previous frame" is the last frame this stage processed, however long ago; the detector's own tracking has re-detected by then anyway.
- The memory of the previous frame is per run: cleared in `close()`, and naturally empty after a `present=False` frame (nothing was published to match against).
- The stage applies this rule to whatever the detector returns, borrowed or owned, so it is testable with a scripted detector and is not tied to any backend.

### `HandStage`

```
HandStage(provider, target_fps: float | None = 30, pad: float = 0.35, max_hands: int = 2,
          rank: Literal["area", "score"] = "area", hysteresis: float = 0.2,
          detector: HandDetector | None = None)
```

- `Stage[FrameLike, HandResult]` over `provider: Upstream[FrameLike]` — the stage reads only `frame_id`, `ts` and `image`, and declares exactly that ([stream.md](stream.md) "`FrameLike`"); a `Frame` from `StreamProvider` and a host's own frame class are equally valid inputs, and `frame_id` / `ts` on the `HandResult` are copied from whichever was given. Per new frame: run the detector once with the frame's `ts`; select up to `max_hands` candidates with the rule above; for every selected hand, scale its normalized box to pixels, pad it by `pad` × box size on every side, clamp to the frame, copy the crop (or `None` for a degenerate box), build a `Hand`; publish a `HandResult` — also when no hand was found (`present=False`), so modules know the frame was seen and empty.
- **Validation** at construction: `max_hands >= 1`, `hysteresis >= 0`, `rank` one of the two literals — `ValueError` otherwise.
- **One detector, touched on the worker thread only.** With no `detector` given, the stage creates an `OnnxHandDetector(num_hands=max_hands)` lazily on its worker thread (the detector keeps tracking state between calls; no other thread may touch it), closes it in `close()` and creates a fresh one on the next run. A `detector` passed in is **borrowed** ([pipeline.md](pipeline.md) "Owned vs. borrowed backends"): the stage never closes it, so it survives `stop()`/`start()` cycles and the caller closes it when done; its capacity is the caller's business, and the stage still publishes at most `max_hands` of what it returns.

### Model files and the cache

Models are **not in the wheel**. Each is downloaded on first use into the cache directory and loaded from there afterwards:

- **Cache directory:** `~/.cache/vision-modules/`, overridable with the `VISION_MODULES_CACHE` environment variable (no `platformdirs` dependency). `default_model_path(filename)` returns a model's place in it. Shared by every model the library downloads ([gesture_classifier.md](gesture_classifier.md), [face.md](face.md)).
- **`ensure_model(path, url, sha256=None)`** returns `path`, downloading `url` to it first when the file is absent. The download goes to a `.part` file beside it, renamed into place only once complete. A server or network failure (a 5xx answer, 30 s without a byte, a connection cut short) is tried again after 1 s, then after 5 s, and raised after the third attempt; a refusal (a 404) is raised at once. Either way no `.part` file is left. When `sha256` is given, the downloaded bytes are hashed before the rename; a mismatch deletes the `.part` file and raises `ValueError` naming the file, the expected and the actual digest. A file already at `path` is trusted as it is: the check guards the download, not every start.
- **Every URL names an exact revision** of its source, and every model this spec and [gesture_classifier.md](gesture_classifier.md) ship has its SHA-256 pinned in code beside the URL. A URL or digest edited in code is a new file name or a fresh cache away from taking effect ([ci.md](ci.md) keys its model cache on the modules that name the models).

### `HandDetector` protocol — the seam

```
class HandDetector(Protocol):
    def detect(self, image_bgr: np.ndarray, ts: float) -> tuple[DetectedHand, ...]: ...
    def close(self) -> None: ...

DetectedHand: box (x0, y0, x1, y1) normalized to [0, 1], unpadded; score float
```

- The seam is deliberately **boxes only**. Any hand detector can sit behind it, because the stage needs nothing but a box and a score. `ts` is the frame's capture time in seconds, for a backend that needs timestamps; one that does not ignores it.
- It lets the stage's geometry (scaling, padding, clamping, copy, degenerate box, `present=False` path) **and its selection rule** (rank, hysteresis, slot stability, `max_hands`) be tested in `tests/` with a scripted detector returning known boxes per call — no model, no network, per [testing.md](testing.md). The real detector runs only in `tests-e2e/`.

### `OnnxHandDetector` — the shipped detector

```
OnnxHandDetector(num_hands: int = 1,
                 min_detection_confidence: float = 0.5,
                 min_presence_confidence: float = 0.5,
                 num_threads: int | None = 1,
                 palm_model_path: str | Path | None = None,
                 landmark_model_path: str | Path | None = None)
```

Two models run on **ONNX Runtime**, on the CPU: a **palm detector** that finds hands anywhere in the frame, and a **hand landmark model** that, given the region around one hand, places its 21 landmarks and says whether a hand is really there. They are MediaPipe's hand models in OpenCV Zoo's ONNX conversion (Apache-2.0). The box of a hand is the extremes of its 21 landmarks, so it follows the fingers, not only the palm. Landmarks never leave the adapter.

- **Dependencies:** `onnxruntime` for the models, `numpy` for the arithmetic, and Pillow for the one image operation, a bilinear affine warp — never `cv2`. All through the `hand` extra ([project.md](project.md)). `onnxruntime` and `PIL` are imported inside the constructor, so `import vision_modules.hand` needs `numpy` alone; the constructor without the extra raises `ImportError` naming `vision-modules[hand]`.
- **`num_hands`** (from the stage's `max_hands`) is validated `>= 1` (`ValueError`, raised before anything is imported or downloaded). **`num_threads`** is ONNX Runtime's intra-op thread count for both sessions, **one** by default; `None` leaves the runtime's own default (every core). These models are small: splitting them over many threads answers sooner but spends much more CPU in total. With the whole pipeline on a 25 fps stream and one hand in view, one thread took 76 % of a core and every core 137 %, at the same rates; a detection took 17 ms instead of 8. A caller that needs the shorter delay, or whose cores are too slow to keep up on one thread, raises it. Whatever the count, the sessions are opened with ONNX Runtime's **spinning off**: by default its idle threads busy-wait for the next call, which between frames is several cores spent on nothing (measured with every core: 400 % of a core with it, 137 % without, at the same rates). The same holds for the gesture classifier's session.

**Palm detection.**

- The frame, centred in a black square, is warped to 192×192 (affine, bilinear, **no smoothing**), converted to RGB and scaled to `[0, 1]`, as one `[1, 192, 192, 3]` float32 tensor. Smoothing while shrinking, as `Image.resize` does, loses hands: 2 points of the photos in the measurement below.
- The model returns, for each of **2016 anchors**, 18 regression values and one score logit. The anchors are the cell centres of a 24×24 grid (two per cell) followed by a 12×12 grid (six per cell), in `[0, 1]` of the square. The 18 values are a box centre and size, then seven palm keypoints, as offsets from the anchor in input pixels (divide by 192).
- The score is the sigmoid of the logit. Anchors below `min_detection_confidence` are dropped; the rest go through greedy non-maximum suppression (highest score first, dropping any box whose IoU with a kept one is `>= 0.3`).

**From a palm to a hand region.** The landmark model wants the hand upright and centred. A region is a rotated square in frame pixels:

- **rotation:** the angle that brings the vector from the wrist (palm keypoint 0) to the middle finger's base (palm keypoint 2) pointing up;
- **size:** 2.6 × the longer side of the palm box;
- **centre:** the palm box's centre moved by 0.5 × that longer side toward the fingers.

The region is warped to 224×224 (affine, bilinear; pixels outside the frame are black), converted to RGB and scaled to `[0, 1]`.

**Landmarks.** The model returns 21 landmarks `(x, y, z)` in the 224×224 region's pixels, a **presence** score in `[0, 1]`, a handedness score and world landmarks (the last two unused). A region whose presence is below `min_presence_confidence` holds no hand. Otherwise the landmarks' `(x, y)` are mapped back through the inverse of the warp to the frame; the hand's `DetectedHand.box` is their extremes, normalized and clamped to `[0, 1]`, and its `score` is the presence.

**Tracking.** The detector keeps the hands of its previous call, each as the region its landmarks imply, and one `detect()` is:

1. **Follow.** For each tracked hand, run the landmark model on its region. Presence at or above `min_presence_confidence`: the hand is returned, and its region for the next call is recomputed from the new landmarks. Below: the hand is dropped.
2. **Look for new hands**, only when fewer than `num_hands` are tracked after step 1. Run palm detection; take palms by descending score; skip a palm whose box centre lies inside the box of a hand already tracked; run the landmark model on each remaining palm's region until `num_hands` hands are tracked. A palm whose region fails the presence check adds nothing.

   In both steps, a hand whose box overlaps one already found in this call with an IoU of 0.5 or more is dropped: two regions have settled on the same hand. So is a hand whose box lies wholly outside the frame.
3. **Return** the tracked hands, in tracking order (oldest first), at most `num_hands`.

The **region from landmarks** (step 1) follows the same idea as from a palm: rotation from the wrist (landmark 0) to the middle finger's base (landmark 9); the box bounding landmarks 0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17 and 18 (the wrist, the thumb's lower joints and each finger's two lowest joints) in that rotated frame; a square of 2.0 × its longer side, centred on that box moved 0.1 × that longer side toward the fingers.

What this gives and costs:

- **The palm detector is the expensive model and the tracker is how it is skipped**: with `num_hands` hands in view, a call runs only the landmark model, once per hand. While fewer are in view — one hand with the default `max_hands=2` — palm detection runs on **every** call (open question 5).
- **A detector instance belongs to one video.** It assumes consecutive calls are consecutive frames. A hand that moved out of its region between two calls fails the presence check, is dropped, and is found again by palm detection on a later call: a frame or two without it, not a wrong box. A caller feeding unrelated images builds one detector per image, or accepts that.
- **`ts` is not used.**
- **`close()`** drops the sessions and the tracked hands.

**The parts are pure functions**, public in `vision_modules.hand` and tested without a model: the anchor table, the decoding of the palm model's output, the non-maximum suppression, the two region rules, the warp matrix and its inverse.

**Model files** (see "Model files and the cache"), each a few MB, both Apache-2.0, from OpenCV's repositories on the Hugging Face Hub, pinned by revision and SHA-256:

| File | Source | Size | SHA-256 |
|---|---|---|---|
| `palm_detection_mediapipe_2023feb.onnx` | `opencv/palm_detection_mediapipe` @ `233e619dcea1759bf6de707b9b904fe30881ea55` | 3.9 MB | `78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c` |
| `handpose_estimation_mediapipe_2023feb.onnx` | `opencv/handpose_estimation_mediapipe` @ `4b2a0b446e5cf2f11fb6b2c7251091c035d2c1f7` | 4.1 MB | `db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c` |

`palm_model_path=` / `landmark_model_path=` bypass the cache and the download for that model.

**Measured** (December 2026, Apple-silicon CPU): a hand found on 92.8 % of 9,898 HaGRID test photos, each a first call; on the fixture photos, boxes overlapping MediaPipe's own with an IoU of 0.93 to 0.96; about 17 ms per call on one thread with palm detection and one hand.

### Tests

- **`tests/test_hand.py`** — no model, no network, no `onnxruntime`: the stage and `select_hands` over a scripted detector, as above; the detector's pure parts on hand-built inputs (an anchor's decoded box and keypoints, suppression of two overlapping palms, a region from an upright and from a rotated palm, a point mapped through the warp and back); and the tracking loop, with the two ONNX sessions replaced through a private module-level seam by fakes returning scripted outputs: a tracked hand skips palm detection once `num_hands` are tracked, a hand whose presence drops is forgotten and palm detection runs again, a palm inside a tracked hand's box starts no second hand, `num_hands` caps the result.
- **`tests-e2e/test_hand_live.py`** — the real models over the committed fixture photos: one hand found on a hand photo, with a box inside the frame that contains the hand; none on `no_hand.jpg`; at most `num_hands` returned (on `two_hands.jpg` when present); a second call on the same photo, which goes through tracking, returns a box that overlaps the first (IoU at least 0.8).
- **`tests-e2e/test_hand_pipeline_live.py`** — the whole chain, with [gesture_classifier.md](gesture_classifier.md).

## Open questions

1. **Exposing landmarks / handedness later.** A future geometry module (finger counting, pointing direction) would need the 21 landmarks and the handedness. Plan: add them as optional fields on `Hand` and widen `DetectedHand` when that module is specced; note the landmark model labels handedness assuming a mirrored image, so [stream.md](stream.md)'s `mirror` option becomes relevant then. A finger count from the landmarks was measured: right on 95 % of the counting gestures, against 97 % for the gesture classifier's label, and misleading on other gestures: it says 5 on only half of the `stop` photos and gives a count on almost any hand. Deferred.
2. **Detector capacity separate from `max_hands`.** Asking the detector for more hands than are published (`num_hands = max(2, max_hands)`, say) would let the stage pick the biggest one at `max_hands=1` instead of the first one tracked, at the cost of a second knob and one more landmark pass per frame. Rejected for now to keep a single count; revisit if a single-hand consumer needs "the closest hand" rather than "the first hand seen".
3. **Hand identity across gaps.** Slot stability (above) keeps `hands[i]` the same hand while it stays detected, but a slot is reused once vacated, and nothing survives an occlusion. A stable `track_id` on `Hand` (with a short grace period before a slot is released) would close this. Deferrable — matters only for a consumer that must follow a specific hand through a dropout.
4. **Tuning `MATCH_IOU`.** `0.3` assumes a hand moves less than most of its own width between two processed frames, which holds at the default 30 fps but may not at a heavily down-sampled hand stage (a few fps). If mismatches show up in practice, either lower it, switch the match to center distance relative to box size, or promote it to a constructor knob. Deferrable until observed.
5. **How often to look for new hands.** While fewer than `num_hands` hands are tracked, palm detection runs on every call. On a slow CPU (OpenCV publishes about 97 ms for this palm model and 43 ms for the landmark model on a Raspberry Pi 4) that sets the stage's rate whenever one hand is in view with `max_hands=2`. Running palm detection only every *n*-th call while at least one hand is tracked would trade a slower pickup of the second hand for a faster stage. Deferred until measured on such a machine.
6. **Small, far hands.** The palm detector sees the whole frame at 192×192. On one test, a fist a tenth of the frame's height scored 0.24, under the default 0.5. A wide-angle camera makes hands small. Options when it matters: a lower `min_detection_confidence`, or palm detection on tiles of the frame. Deferred until observed.
