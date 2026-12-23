---
code:
  - src/vision_modules/gesture_classifier.py
tests:
  - tests/test_gesture_classifier.py
  - tests-e2e/test_gesture_classifier_live.py
  - tests-e2e/test_hand_pipeline_live.py
---

# Gesture classifier

**Status:** Implemented

## Purpose

A perception module that names the gesture each hand is making, by classifying the hand crop with an image model trained on the **HaGRID** gesture vocabulary. It is the first (and, in this version, only) perception module: the shared hand stage ([hand.md](hand.md)) finds and crops the hand, this module says which HaGRID class the crop shows. It reports labels and scores only; what a label triggers is the consumer's call ([pipeline.md](pipeline.md), "the library perceives; the caller decides"). A `Module` from [pipeline.md](pipeline.md) consuming `Hand.crop` — which is exactly why the shared stage exists: the model is a classifier, not a detector, and needs a hand-cropped image to be accurate.

## Decided

### Vocabulary: HaGRID's classes, verbatim

Labels are the model's raw class names, never renamed or remapped by the library. The shipped model has **19**: HaGRID's 18 gestures,

`call`, `dislike`, `fist`, `four`, `like`, `mute`, `ok`, `one`, `palm`, `peace`, `peace_inverted`, `rock`, `stop`, `stop_inverted`, `three`, `three2`, `two_up`, `two_up_inverted`

and **`no_gesture`**, HaGRID's class for a hand that makes none of them (a relaxed hand, the other hand of someone gesturing). `no_gesture` is a label like the others: it has a score, and it is the hand's `label` when it is the top class and clears the threshold. A consumer reads it as "a hand, showing nothing".

The runtime authority is the classifier's `labels` property, so a fine-tuned or different backend with another vocabulary works unchanged. A consumer that wants "number 2" or "open hand" maps the class names itself.

### Output

`HandGesture` — frozen dataclass, one hand:

- `label: str | None` — top class when its score clears `threshold`, else `None` ("no confident answer"). Also `None` when the hand has no crop.
- `confidence: float` — score of the top class (`0.0` when no crop).
- `scores: dict[str, float]` — full label → score map from the model (empty when no crop), so a consumer can apply its own rule.

`Gesture(Result)` — frozen: `frame_id`, `ts`, `present`, `timings` (the hand stage's `StageTiming` for this same frame, then the classifier's own — [pipeline.md](pipeline.md) "Stage timings"; only the classifier's when the upstream published no timings), plus:

- `hands: tuple[HandGesture, ...]` — index-aligned with `HandResult.hands`, so it inherits [hand.md](hand.md)'s slot stability: `hands[i]` follows the same physical hand while that hand stays published. Multi-hand classification needs nothing from this module beyond what it already does — one crop, one `HandGesture`, per published hand, up to the hand stage's `max_hands`.
- `first: HandGesture | None` — convenience: `hands[0]` or `None`.

### Module

```
GestureClassifier(hand_stage, target_fps: float | None = 5, threshold: float = 0.55,
                  classifier: ImageClassifier | None = None)
```

- `Module[HandResult, Gesture]`. `process` classifies every hand's crop (one call per crop); an empty `HandResult` gives an empty, `present=False` result.
- **Model loaded once per run**, lazily on the worker thread (a resource owned by that thread, per [pipeline.md](pipeline.md)); `close()` releases it and the next run loads a fresh one. With no `classifier` given, the module creates a `HaGRIDResNetClassifier()` with its defaults. A `classifier` passed in is **borrowed** ([pipeline.md](pipeline.md) "Owned vs. borrowed backends"): never closed by the module, reused across restarts, closed by the caller — and it is how a caller sets the shipped classifier's own options (`GestureClassifier(hands, classifier=HaGRIDResNetClassifier(input_size=224, num_threads=2))`).

### `ImageClassifier` protocol — the seam

```
class ImageClassifier(Protocol):
    labels: tuple[str, ...]                                              # the vocabulary
    def classify(self, image_bgr: np.ndarray) -> dict[str, float]: ...   # label -> score, all classes
    def close(self) -> None: ...
```

- The protocol lets `tests/` drive the module with a scripted classifier (fixed score maps) — no weights, no network, per [testing.md](testing.md). The real model runs only in `tests-e2e/`. Those tests need no credential, only network on the first run to download the weights; an offline first run **fails** rather than skips (the model tier is "network, not keys" — see [testing.md](testing.md)).

### `HaGRIDResNetClassifier` — the shipped classifier

```
HaGRIDResNetClassifier(input_size: int = 288, num_threads: int | None = 1,
                       model_path: str | Path | None = None)
```

A **ResNet18-D** (11.7M parameters) fine-tuned on hand crops from HaGRID, run on **ONNX Runtime**, on the CPU. Installed through the `hand` extra ([project.md](project.md)): `onnxruntime` for the model, Pillow for the resize, `numpy` for the rest — never `cv2`. `onnxruntime` and `PIL` are imported inside the constructor, so `import vision_modules.gesture_classifier` needs `numpy` alone; the constructor without the extra raises `ImportError` naming `vision-modules[hand]`.

- **The graph** takes one image as float32 `[1, H, W, 3]`, RGB, raw `0`–`255` values, with `H` and `W` multiples of 32. Scaling, normalization and the softmax are inside it: it returns `[1, 19]` probabilities that sum to 1. The batch is fixed at one, so each hand is one call.
- **`classify(image_bgr)`**: BGR→RGB with a numpy channel swap; the crop is made **square by repeating its edge pixels** on the two short sides (`np.pad(..., mode="edge")`, the crop centred), then resized to `input_size` × `input_size` (Pillow, bilinear); the graph's 19 probabilities are returned keyed by label.
- **The square matters.** The model was trained on images padded to a square, never stretched. Fed the hand stage's crop as it comes (a rectangle, often much taller than wide for a raised finger) its accuracy falls by 13 points, and `one` and `two_up` fall below 60 %. Repeating edge pixels adds no hand-shaped content and no hard border.
- **`input_size`** (default `288`, the size the model was trained at) is validated a positive multiple of 32 (`ValueError`). A smaller input is faster, roughly in proportion to its area, and costs accuracy on hands that show no gesture before it costs accuracy on gestures (open question 6).
- **`num_threads`** is ONNX Runtime's intra-op thread count, one by default, for the reason [hand.md](hand.md) gives; `None` leaves the runtime's own default (every core).
- **`labels`** is the 19 names in the model's output order, a constant in code: the file carries no label table, so the order is pinned together with the file's digest.
- **`close()`** drops the session.

**Model file** (the cache and the download rules are [hand.md](hand.md)'s "Model files and the cache"): one 44.8 MB ONNX file, downloaded on first use and verified.

| | |
|---|---|
| Source | the release `test-model-2026-11-27` of `github.com/nhablani99/image_classifier`, asset `hagrid-classification-512p-no-gesture-150k-zip-resnet18d.onnx` |
| SHA-256 | `84196c910e9440a3881f267cd2fa76ceee41e442a0d218e88e4788575fac8e1b` |
| Cached as | `hagrid-resnet18d-19.onnx` |
| Licence | the weights are published under CC BY-SA 4.0 (they are trained on HaGRID); the repository's code is MIT |

`model_path=` bypasses the cache and the download.

**Measured** with this spec's exact chain — the hand stage's 0.35-padded crop, squared, at 288 px — on 7,789 photos of HaGRID's test split showing one hand (December 2026): the right gesture on **96.7 %**, and on 96.4 % with a score that clears the default threshold; a wrong gesture above the threshold on 0.6 %. Per gesture, from 93.7 % (`mute`) to 99.1 % (`palm`). Of 595 hands showing no gesture, 7.7 % were named as one. About 35 ms per hand on one thread of an Apple-silicon CPU, 13 ms on every core. The model's author split its data per image, not per person, so some of the test's people may have been seen in training.

### Tests

- **`tests/test_gesture_classifier.py`** — the module over a scripted classifier: labels and the threshold, a hand without a crop, index alignment with the hand stage, the owned classifier created once per run and closed, a borrowed one never closed, the timings. And `HaGRIDResNetClassifier` with its session replaced through a private module-level seam by a fake that records what it is fed: a tall crop arrives as a square `input_size` image whose added columns repeat the crop's edge columns; channels arrive as RGB; the scores are keyed by `labels` in output order; an `input_size` that is not a multiple of 32 is refused.
- **`tests-e2e/test_gesture_classifier_live.py`** — the real model: it loads, has 19 labels including `no_gesture`, and its scores on any image sum to 1.
- **`tests-e2e/test_hand_pipeline_live.py`** — `StreamProvider` → `HandStage` → `GestureClassifier` with both real backends over the committed fixtures: every `hand_<gesture>.jpg` is named as its file says; `no_hand.jpg` publishes `present=False`.

### Not in scope: temporal / video models

The model takes single cropped images. A clip-level temporal recognizer added later would be its own module, and the [pipeline.md](pipeline.md) graph stays our own code.

## Open questions

1. **Confidence threshold.** Starting value 0.55; tune on real use. Deferrable (constructor kwarg).
2. **Framerate.** Starting value 5 fps against a 30 fps hand stage. Deferrable (constructor kwarg).
3. **Batching across hands.** The shipped graph has a fixed batch of one, so two hands are two calls. Re-exporting it with a dynamic batch would let one call serve both. Deferrable: revisit if a consumer's achieved classifier rate falls short of its target with several hands.
4. **Temporal smoothing.** A per-frame label can flicker between neighbouring classes; a consumer-side or later stabilizer concept could debounce it. Deferrable.
5. **A wider crop.** The model does better still with more of the scene around the hand: with the box padded by 1.0 on each side (instead of the hand stage's 0.35) the same test gave 97.3 % and 5.0 % of no-gesture hands named, against 96.7 % and 7.7 %. That padding is not something a classifier can add to a crop it is handed: it needs the frame, or the unpadded box, which `Hand` does not carry. Deferred with [hand.md](hand.md)'s open question 1 (more of the detector's output on `Hand`).
6. **Input size on a slow CPU.** At 224 px the model kept its accuracy on gestures (97.2 % with a crop padded by 0.6) and ran in about 60 % of the time, but named 11 % of no-gesture hands; at 160 px, 23 %. 224 px with this spec's 0.35 crop was not measured, and nothing was measured on Linux arm64. The default stays at the trained size until a robot's numbers say otherwise.
7. **Where the model file lives.** It is one author's release asset. The digest protects against a changed file, not a removed one: if it disappears, machines that already cached it keep working and new installs fail at first use. Hosting a copy is possible under CC BY-SA 4.0's terms (attribution, same licence). Deferred until it is needed.
