"""Gesture classifier — named gestures from the hand crop with an image model.

Governed by specs/gesture_classifier.md.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from vision_modules.hand import (
    HandResult,
    OnnxSession,
    default_model_path,
    ensure_model,
    open_session,
    require_hand_extra,
)
from vision_modules.pipeline import Module, Result, Upstream


@dataclass(frozen=True)
class HandGesture:
    label: (
        str | None
    )  # top class if its score >= threshold, else None; None when no crop
    confidence: float  # top score, 0.0 when no crop
    scores: dict[str, float]  # every class -> score; {} when no crop


@dataclass(frozen=True, eq=False)
class Gesture(Result):
    hands: tuple[HandGesture, ...]  # index-aligned with HandResult.hands

    @property
    def first(self) -> HandGesture | None:
        return self.hands[0] if self.hands else None


class ImageClassifier(Protocol):
    @property
    def labels(self) -> tuple[str, ...]: ...
    def classify(self, image_bgr: np.ndarray) -> dict[str, float]: ...
    def close(self) -> None: ...


class GestureClassifier(Module[HandResult, Gesture]):
    def __init__(
        self,
        hand_stage: Upstream[HandResult],
        target_fps: float | None = 5,
        threshold: float = 0.55,
        classifier: ImageClassifier | None = None,
    ) -> None:
        super().__init__(hand_stage, target_fps)
        self.threshold = threshold
        self._borrowed = classifier  # caller's: used, never closed here
        self._owned: ImageClassifier | None = (
            None  # ours: loaded per run, closed in close()
        )

    def _classifier(self) -> ImageClassifier:
        if self._borrowed is not None:
            return self._borrowed
        if self._owned is None:
            self._owned = HaGRIDResNetClassifier()
        return self._owned

    def process(self, item: HandResult) -> Gesture:
        hands = item
        clf = self._classifier()
        out: list[HandGesture] = []
        for hand in hands.hands:
            if hand.crop is None:
                out.append(HandGesture(None, 0.0, {}))
                continue
            scores = clf.classify(hand.crop)
            label, conf = max(scores.items(), key=lambda kv: kv[1])
            out.append(
                HandGesture(label if conf >= self.threshold else None, conf, scores)
            )
        return Gesture(hands.frame_id, hands.ts, present=bool(out), hands=tuple(out))

    def close(self) -> None:
        if self._owned is not None:
            self._owned.close()
            self._owned = None  # a restarted run loads a fresh one


class HaGRIDResNetClassifier:
    """A ResNet18-D fine-tuned on HaGRID hand crops, on ONNX Runtime: HaGRID's 18
    gestures and `no_gesture`, a hand making none of them."""

    LABELS = (  # the model's output order
        "dislike",
        "like",
        "stop_inverted",
        "ok",
        "mute",
        "two_up",
        "no_gesture",
        "stop",
        "peace",
        "two_up_inverted",
        "three",
        "three2",
        "call",
        "one",
        "rock",
        "peace_inverted",
        "fist",
        "palm",
        "four",
    )
    MODEL_FILENAME = "hagrid-resnet18d-19.onnx"
    MODEL_URL = (
        "https://github.com/nhablani99/image_classifier/releases/download/"
        "test-model-2026-11-27/"
        "hagrid-classification-512p-no-gesture-150k-zip-resnet18d.onnx"
    )
    MODEL_SHA256 = "84196c910e9440a3881f267cd2fa76ceee41e442a0d218e88e4788575fac8e1b"

    def __init__(
        self,
        input_size: int = 288,
        num_threads: int | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        if input_size < 32 or input_size % 32:
            raise ValueError(
                f"input_size must be a positive multiple of 32, got {input_size}"
            )
        require_hand_extra("HaGRIDResNetClassifier")
        path = (
            Path(model_path)
            if model_path is not None
            else ensure_model(
                default_model_path(self.MODEL_FILENAME),
                self.MODEL_URL,
                self.MODEL_SHA256,
            )
        )
        self._input_size = input_size
        self._session: OnnxSession | None = open_session(path, num_threads)

    @property
    def labels(self) -> tuple[str, ...]:
        return self.LABELS

    def classify(self, image_bgr: np.ndarray) -> dict[str, float]:
        from PIL import Image

        assert self._session is not None, "classifier is closed"
        rgb = np.ascontiguousarray(pad_to_square(image_bgr)[..., ::-1])
        size = (self._input_size, self._input_size)
        resized = Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
        batch = np.asarray(resized, dtype=np.float32)[None]  # the graph scales it
        probabilities = self._session.run(None, {"input": batch})[0][0]
        return {
            label: float(p) for label, p in zip(self.LABELS, probabilities, strict=True)
        }

    def close(self) -> None:
        self._session = None


def pad_to_square(image: np.ndarray) -> np.ndarray:
    """`image` centred in a square, its edge pixels repeated on the two short sides."""
    height, width = image.shape[:2]
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    rows, columns = (top, side - height - top), (left, side - width - left)
    return np.pad(image, (rows, columns, (0, 0)), mode="edge")
