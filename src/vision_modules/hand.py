"""Hand — shared hand stage: detect and crop hands once per frame.

Governed by specs/hand.md.
"""

import hashlib
import http.client
import logging
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol

import numpy as np

from vision_modules.pipeline import Result, Stage, Upstream
from vision_modules.stream import FrameLike

log = logging.getLogger(__name__)

EXTRA_HINT = 'pip install "vision-modules[hand]"'


@dataclass(frozen=True)
class DetectedHand:
    box: tuple[
        float, float, float, float
    ]  # (x0, y0, x1, y1) normalized to [0, 1], UNPADDED
    score: float


class HandDetector(Protocol):
    def detect(self, image_bgr: np.ndarray, ts: float) -> tuple[DetectedHand, ...]: ...
    def close(self) -> None: ...


MATCH_IOU = 0.3  # a candidate must overlap a previously published box this much to be its incumbent
Rank = Literal["area", "score"]


def box_area(box: tuple[float, float, float, float]) -> float:
    """Area of a normalized (x0, y0, x1, y1) box; 0.0 for an inverted box."""
    x0, y0, x1, y1 = box
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def box_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Intersection over union of two normalized boxes; 0.0 when they don't overlap."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def select_hands(
    candidates: Sequence[DetectedHand],
    previous: Sequence[DetectedHand],
    max_hands: int,
    rank: Rank,
    hysteresis: float,
) -> tuple[DetectedHand, ...]:
    """Pick at most `max_hands` of `candidates`, slot-stable against `previous`.

    See specs/hand.md "Selection: rank, hysteresis, slot stability".
    """
    # 1. rank key per candidate
    keys = [box_area(d.box) if rank == "area" else d.score for d in candidates]

    # 2. match candidates to previously published slots by IoU, best pairs first
    pairs: list[tuple[float, int, int]] = []
    for pi, p in enumerate(previous):
        for ci, c in enumerate(candidates):
            iou = box_iou(p.box, c.box)
            if iou >= MATCH_IOU:
                pairs.append((iou, pi, ci))
    pairs.sort(key=lambda t: t[0], reverse=True)
    slot_of: dict[int, int] = {}  # candidate index -> previous slot index
    used_slots: set[int] = set()
    for _, pi, ci in pairs:
        if pi in used_slots or ci in slot_of:
            continue
        slot_of[ci] = pi
        used_slots.add(pi)

    # 3. hysteresis: incumbents get a boost
    boosted = [
        k * (1.0 + hysteresis) if ci in slot_of else k for ci, k in enumerate(keys)
    ]

    # 4. choose: highest boosted key first; sorted() is stable, so ties keep detector order
    order = sorted(range(len(candidates)), key=lambda ci: boosted[ci], reverse=True)
    kept = order[:max_hands]

    # 5. order: incumbents in their previous slot order, then newcomers in rank order
    incumbents = sorted(
        (ci for ci in kept if ci in slot_of), key=lambda ci: slot_of[ci]
    )
    newcomers = [ci for ci in kept if ci not in slot_of]
    return tuple(candidates[ci] for ci in incumbents + newcomers)


@dataclass(frozen=True, eq=False)
class Hand:
    bbox: tuple[int, int, int, int]  # pixels, padded + clamped
    crop: np.ndarray | None  # independent copy; None only for a zero-area box
    score: float


@dataclass(frozen=True, eq=False)
class HandResult(Result):
    hands: tuple[Hand, ...]

    @property
    def first(self) -> Hand | None:
        return self.hands[0] if self.hands else None


def padded_box(
    box: tuple[float, float, float, float], width: int, height: int, pad: float
) -> tuple[int, int, int, int]:
    """Normalized unpadded box -> padded, clamped pixel box. Pure function."""
    x0, y0, x1, y1 = box[0] * width, box[1] * height, box[2] * width, box[3] * height
    bw, bh = x1 - x0, y1 - y0
    x0 -= pad * bw
    x1 += pad * bw
    y0 -= pad * bh
    y1 += pad * bh
    return (int(max(0, x0)), int(max(0, y0)), int(min(width, x1)), int(min(height, y1)))


class HandStage(Stage[FrameLike, HandResult]):
    def __init__(
        self,
        provider: Upstream[FrameLike],
        target_fps: float | None = 30,
        pad: float = 0.35,
        max_hands: int = 2,
        rank: Rank = "area",
        hysteresis: float = 0.2,
        detector: HandDetector | None = None,
    ) -> None:
        if max_hands < 1:
            raise ValueError(f"max_hands must be >= 1, got {max_hands}")
        if hysteresis < 0:
            raise ValueError(f"hysteresis must be >= 0, got {hysteresis}")
        if rank not in ("area", "score"):
            raise ValueError(f"rank must be 'area' or 'score', got {rank!r}")
        super().__init__(provider, target_fps)
        self.pad = pad
        self.max_hands = max_hands
        self.rank: Rank = rank
        self.hysteresis = hysteresis
        self._borrowed = detector  # caller's: used, never closed here
        self._owned: HandDetector | None = (
            None  # ours: created per run, closed in close()
        )
        self._previous: tuple[
            DetectedHand, ...
        ] = ()  # last published, worker thread only

    def _detector(self) -> HandDetector:
        if self._borrowed is not None:
            return self._borrowed
        if self._owned is None:
            self._owned = OnnxHandDetector(num_hands=self.max_hands)
        return self._owned

    def process(self, item: FrameLike) -> HandResult:
        frame = item
        found = self._detector().detect(frame.image, frame.ts)
        selected = select_hands(
            found, self._previous, self.max_hands, self.rank, self.hysteresis
        )
        self._previous = selected
        height, width = frame.image.shape[:2]
        hands: list[Hand] = []
        for d in selected:
            x0, y0, x1, y1 = padded_box(d.box, width, height, self.pad)
            crop = frame.image[y0:y1, x0:x1].copy() if x1 > x0 and y1 > y0 else None
            hands.append(Hand((x0, y0, x1, y1), crop, d.score))
        return HandResult(
            frame.frame_id, frame.ts, present=bool(hands), hands=tuple(hands)
        )

    def close(self) -> None:
        self._previous = ()  # a restarted run starts with no incumbents
        if self._owned is not None:
            self._owned.close()
            self._owned = None  # a restarted run creates a fresh one


# --- Model files --------------------------------------------------------------


def default_model_path(filename: str) -> Path:
    """Where a downloaded model lives: the shared vision-modules cache."""
    cache_dir = os.environ.get("VISION_MODULES_CACHE")
    base = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "vision-modules"
    return base / filename


DOWNLOAD_TIMEOUT_S = 30.0  # without a byte from the server
DOWNLOAD_WAITS_S = (1.0, 5.0)  # before the second and the third attempt


def _download(url: str, target: Path) -> None:
    """`url` into `target`, trying again when the server or the network fails."""
    for wait in (*DOWNLOAD_WAITS_S, None):
        try:
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
                with target.open("wb") as f:
                    while chunk := response.read(1 << 20):
                        f.write(chunk)
                expected = response.headers.get("Content-Length")
            if expected is not None and target.stat().st_size != int(expected):
                raise ConnectionError(f"{url}: the download stopped early")
            return
        except (OSError, http.client.HTTPException) as e:
            refused = isinstance(e, urllib.error.HTTPError) and e.code < 500
            if wait is None or refused:  # a 404 will not get better
                target.unlink(missing_ok=True)
                raise
            log.warning("downloading %s failed (%s), trying again", url, e)
            time.sleep(wait)


def ensure_model(path: Path, url: str, sha256: str | None = None) -> Path:
    """`path`, downloaded from `url` first when absent and checked against `sha256`.

    A file already at `path` is trusted as it is. See specs/hand.md "Model files and
    the cache".
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    log.info("downloading model to %s", path)
    tmp = path.with_suffix(".part")
    _download(url, tmp)
    if sha256 is not None:
        with tmp.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != sha256:
            tmp.unlink()
            raise ValueError(
                f"{path.name} downloaded from {url} has SHA-256 {actual}, "
                f"expected {sha256}"
            )
    tmp.replace(path)
    return path


# --- ONNX Runtime -------------------------------------------------------------


class OnnxSession(Protocol):
    """The slice of `onnxruntime.InferenceSession` the shipped models use."""

    def run(
        self, output_names: None, input_feed: dict[str, np.ndarray]
    ) -> Sequence[Any]: ...


def require_hand_extra(who: str) -> None:
    """Raise an ImportError naming the `hand` extra when its packages are missing."""
    try:
        import onnxruntime  # noqa: F401  # pyright: ignore[reportUnusedImport]
        import PIL.Image  # noqa: F401  # pyright: ignore[reportUnusedImport]
    except ImportError as e:
        raise ImportError(f"{who} needs onnxruntime and pillow: {EXTRA_HINT}") from e


def open_session(path: Path, num_threads: int | None) -> OnnxSession:
    """An ONNX Runtime session on the CPU; `num_threads=None` is the runtime's default."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    # Idle threads otherwise busy-wait for the next call: several cores spent on
    # nothing between two frames.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if num_threads is not None:
        options.intra_op_num_threads = num_threads
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


# --- The shipped detector's arithmetic ----------------------------------------
#
# Pure functions, numpy only. "The square" is the frame padded to a square; a region is
# in the pixels of whatever image its points were in. See specs/hand.md
# "`OnnxHandDetector` — the shipped detector".

PALM_INPUT = 192  # side of the palm model's input
LANDMARK_INPUT = 224  # side of the landmark model's input
SUPPRESS_IOU = 0.3  # two palm boxes overlapping this much are one palm
SAME_HAND_IOU = 0.5  # two hands overlapping this much are one hand

_PALM_WRIST, _PALM_MIDDLE = 0, 2  # palm keypoints giving a hand's direction
_WRIST, _MIDDLE = 0, 9  # the landmarks that do
_PALM_AREA = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]  # landmarks that barely curl


class Region(NamedTuple):
    """A rotated square around one hand. `angle` (radians, clockwise in the image) is
    how far the hand is turned from fingers-up."""

    cx: float
    cy: float
    size: float
    angle: float


@cache
def palm_anchors() -> np.ndarray:
    """The palm model's 2016 anchor centres, `(x, y)` in `[0, 1]` of its input."""
    rows: list[np.ndarray] = []
    for cells, per_cell in ((24, 2), (12, 6)):
        centres = (np.arange(cells) + 0.5) / cells
        y, x = np.meshgrid(centres, centres, indexing="ij")
        grid = np.stack([x.ravel(), y.ravel()], axis=1)
        rows.append(np.repeat(grid, per_cell, axis=0))
    anchors = np.concatenate(rows).astype(np.float32)
    anchors.flags.writeable = False  # shared by every caller
    return anchors


def decode_palms(
    regressions: np.ndarray, logits: np.ndarray, min_score: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The palm model's raw output as `(boxes (n, 4), keypoints (n, 7, 2), scores (n,))`
    in `[0, 1]` of its input, for the anchors scoring at least `min_score`."""
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60.0, 60.0)))
    keep = scores >= min_score
    raw, anchors = regressions[keep] / PALM_INPUT, palm_anchors()[keep]
    centre, half = raw[:, 0:2] + anchors, raw[:, 2:4] / 2
    boxes = np.concatenate([centre - half, centre + half], axis=1)
    keypoints = raw[:, 4:18].reshape(-1, 7, 2) + anchors[:, None, :]
    return boxes, keypoints, scores[keep]


def suppress(
    boxes: np.ndarray, scores: np.ndarray, iou: float = SUPPRESS_IOU
) -> list[int]:
    """Greedy non-maximum suppression: the indices kept, best score first."""
    kept: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        if all(box_iou(_as_box(boxes[i]), _as_box(boxes[k])) < iou for k in kept):
            kept.append(int(i))
    return kept


def _as_box(row: np.ndarray) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = (float(v) for v in row)
    return (x0, y0, x1, y1)


def _angle_from_upright(base: np.ndarray, tip: np.ndarray) -> float:
    """Clockwise angle (radians) from "up" to the vector base -> tip, y down."""
    dx, dy = float(tip[0] - base[0]), float(tip[1] - base[1])
    return math.atan2(dx, -dy)


def palm_region(box: np.ndarray, keypoints: np.ndarray) -> Region:
    """The region to look for a hand's landmarks in, from its palm."""
    angle = _angle_from_upright(keypoints[_PALM_WRIST], keypoints[_PALM_MIDDLE])
    cx, cy = float(box[0] + box[2]) / 2, float(box[1] + box[3]) / 2
    side = float(max(box[2] - box[0], box[3] - box[1]))
    return Region(*_toward_fingers(cx, cy, angle, 0.5 * side), 2.6 * side, angle)


def landmarks_region(points: np.ndarray) -> Region:
    """The region to follow a hand in on the next frame, from its 21 landmarks."""
    angle = _angle_from_upright(points[_WRIST], points[_MIDDLE])
    cos, sin = math.cos(angle), math.sin(angle)
    axes = np.array([[cos, sin], [-sin, cos]])  # rows: the hand's right, its down
    local = points[_PALM_AREA] @ axes.T
    low, high = local.min(axis=0), local.max(axis=0)
    cx, cy = (float(v) for v in ((low + high) / 2) @ axes)
    side = float((high - low).max())
    return Region(*_toward_fingers(cx, cy, angle, 0.1 * side), 2.0 * side, angle)


def _toward_fingers(
    cx: float, cy: float, angle: float, distance: float
) -> tuple[float, float]:
    return cx + distance * math.sin(angle), cy - distance * math.cos(angle)


def region_to_image(region: Region, side: int) -> np.ndarray:
    """The 2x3 affine taking a point of the region's upright `side` x `side` picture
    back to the image the region is in."""
    scale = region.size / side
    cos, sin = scale * math.cos(region.angle), scale * math.sin(region.angle)
    half = side / 2
    return np.array(
        [
            [cos, -sin, region.cx - half * cos + half * sin],
            [sin, cos, region.cy - half * sin - half * cos],
        ]
    )


def apply_affine(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """`(n, 2)` points through a 2x3 affine."""
    return points @ matrix[:, :2].T + matrix[:, 2]


# --- The shipped detector -----------------------------------------------------


class OnnxHandDetector:
    """Palm detection, then 21 landmarks per hand, tracked from call to call: MediaPipe's
    hand models on ONNX Runtime. One instance per video; not thread-safe."""

    PALM_FILENAME = "palm_detection_mediapipe_2023feb.onnx"
    PALM_URL = (
        "https://huggingface.co/opencv/palm_detection_mediapipe/resolve/"
        "233e619dcea1759bf6de707b9b904fe30881ea55/" + PALM_FILENAME
    )
    PALM_SHA256 = "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"
    LANDMARK_FILENAME = "handpose_estimation_mediapipe_2023feb.onnx"
    LANDMARK_URL = (
        "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/"
        "4b2a0b446e5cf2f11fb6b2c7251091c035d2c1f7/" + LANDMARK_FILENAME
    )
    LANDMARK_SHA256 = "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"

    def __init__(
        self,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        num_threads: int | None = 1,
        palm_model_path: str | Path | None = None,
        landmark_model_path: str | Path | None = None,
    ) -> None:
        if num_hands < 1:
            raise ValueError(f"num_hands must be >= 1, got {num_hands}")
        require_hand_extra("OnnxHandDetector")
        self._num_hands = num_hands
        self._min_detection = min_detection_confidence
        self._min_presence = min_presence_confidence
        palm = _model_file(
            palm_model_path, self.PALM_FILENAME, self.PALM_URL, self.PALM_SHA256
        )
        landmark = _model_file(
            landmark_model_path,
            self.LANDMARK_FILENAME,
            self.LANDMARK_URL,
            self.LANDMARK_SHA256,
        )
        self._palm: OnnxSession | None = open_session(palm, num_threads)
        self._landmark: OnnxSession | None = open_session(landmark, num_threads)
        self._tracked: list[Region] = []  # where to look for each hand on the next call

    def detect(self, image_bgr: np.ndarray, ts: float) -> tuple[DetectedHand, ...]:
        from PIL import Image

        # Pillow only moves pixels around here, so the frame stays BGR until the models'
        # small inputs are cut from it.
        image = Image.fromarray(np.ascontiguousarray(image_bgr))
        hands: list[DetectedHand] = []
        regions: list[Region] = []

        def look_in(region: Region) -> None:
            found = self._find_landmarks(image, region)
            if found is None:
                return
            hand, following = found
            if any(box_iou(hand.box, h.box) >= SAME_HAND_IOU for h in hands):
                return  # two regions settled on one hand
            hands.append(hand)
            regions.append(following)

        for region in self._tracked:
            look_in(region)
        if len(hands) < self._num_hands:
            size = np.array(image.size, dtype=np.float64)
            for box, keypoints in self._find_palms(image):
                if len(hands) == self._num_hands:
                    break
                centre = (box[:2] + box[2:]) / 2 / size
                if not any(_contains(h.box, centre) for h in hands):
                    look_in(palm_region(box, keypoints))
        self._tracked = regions
        return tuple(hands)

    def _find_palms(self, image: Any) -> list[tuple[np.ndarray, np.ndarray]]:
        """Every palm in the frame as `(box, keypoints)` in its pixels, best first."""
        assert self._palm is not None, "detector is closed"
        width, height = image.size
        whole = Region(width / 2, height / 2, max(width, height), 0.0)
        picture, to_image = _cut(image, whole, PALM_INPUT)
        regressions, logits = self._palm.run(None, {"input_1": picture})
        boxes, keypoints, scores = decode_palms(
            regressions[0], logits[0, :, 0], self._min_detection
        )
        boxes = apply_affine(to_image, boxes.reshape(-1, 2) * PALM_INPUT).reshape(-1, 4)
        keypoints = apply_affine(
            to_image, keypoints.reshape(-1, 2) * PALM_INPUT
        ).reshape(-1, 7, 2)
        return [(boxes[i], keypoints[i]) for i in suppress(boxes, scores)]

    def _find_landmarks(
        self, image: Any, region: Region
    ) -> tuple[DetectedHand, Region] | None:
        """The hand in `region` and where to look for it next, or None without one."""
        assert self._landmark is not None, "detector is closed"
        if region.size < 1:
            return None
        picture, to_image = _cut(image, region, LANDMARK_INPUT)
        landmarks, presence, _, _ = self._landmark.run(None, {"input_1": picture})
        score = float(presence[0, 0])
        if score < self._min_presence:
            return None
        points = apply_affine(to_image, landmarks[0].reshape(21, 3)[:, :2])
        spread = np.clip(points / np.array(image.size), 0.0, 1.0)
        box = _as_box(np.concatenate([spread.min(axis=0), spread.max(axis=0)]))
        if box_area(box) == 0:
            return None  # wholly outside the frame
        return DetectedHand(box, score), landmarks_region(points)

    def close(self) -> None:
        self._palm = self._landmark = None
        self._tracked = []


def _model_file(given: str | Path | None, filename: str, url: str, sha256: str) -> Path:
    if given is not None:
        return Path(given)
    return ensure_model(default_model_path(filename), url, sha256)


def _cut(image: Any, region: Region, side: int) -> tuple[np.ndarray, np.ndarray]:
    """`region` of a BGR Pillow image, upright, as a model's `[1, side, side, 3]` RGB
    input in `[0, 1]` (black outside the image), and the affine back to the image.

    A plain bilinear warp, even when it shrinks: `Image.resize` smooths, and the palm
    model misses hands in a smoothed frame.
    """
    from PIL import Image

    to_image = region_to_image(region, side)
    upright = image.transform(
        (side, side),
        Image.Transform.AFFINE,
        to_image.ravel().tolist(),
        Image.Resampling.BILINEAR,
    )
    picture = np.asarray(upright)[None, ..., ::-1].astype(np.float32) / 255.0
    return picture, to_image


def _contains(box: tuple[float, float, float, float], point: np.ndarray) -> bool:
    x, y = float(point[0]), float(point[1])
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]
