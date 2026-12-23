import hashlib
import http.server
import math
import threading
import time
import urllib.error
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

import vision_modules.hand as hand_module
from vision_modules.hand import (
    MATCH_IOU,
    DetectedHand,
    HandStage,
    OnnxHandDetector,
    apply_affine,
    box_area,
    box_iou,
    decode_palms,
    ensure_model,
    landmarks_region,
    padded_box,
    palm_anchors,
    palm_region,
    region_to_image,
    select_hands,
    suppress,
)
from vision_modules.stream import Frame

# --- Test helpers ------------------------------------------------------------


class ScriptedDetector:
    """Returns a fixed tuple, or — given a list — one tuple per detect() call,
    repeating the last entry once the list is exhausted."""

    def __init__(
        self,
        hands: tuple[DetectedHand, ...] | list[tuple[DetectedHand, ...]],
    ) -> None:
        self.script = hands if isinstance(hands, list) else [hands]
        self.calls: list[float] = []
        self.closed = False

    def detect(self, image_bgr: np.ndarray, ts: float) -> tuple[DetectedHand, ...]:
        index = min(len(self.calls), len(self.script) - 1)
        self.calls.append(ts)
        return self.script[index]

    def close(self) -> None:
        self.closed = True


class FakeProvider:
    def __init__(self) -> None:
        self.frame: Frame | None = None

    def latest(self) -> Frame | None:
        return self.frame


def make_frame(frame_id: int, w: int = 64, h: int = 48) -> Frame:
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = np.arange(w)
    return Frame(frame_id, float(frame_id), img)


@dataclass(frozen=True)
class ForeignFrame:
    """A host's own frame class: same three members as Frame, no relation to it."""

    frame_id: int
    ts: float
    image: npt.NDArray[np.uint8]


class ForeignFeed:
    """A host's own latest-value slot, publishing ForeignFrame, never Frame."""

    def __init__(self) -> None:
        self.frame: ForeignFrame | None = None

    def latest(self) -> ForeignFrame | None:
        return self.frame


A = DetectedHand((0.0, 0.0, 0.4, 0.4), 0.5)  # area 0.16
B = DetectedHand((0.6, 0.0, 0.9, 0.3), 0.9)  # area 0.09, top right
C = DetectedHand((0.0, 0.5, 0.5, 1.0), 0.1)  # area 0.25, bottom left
A_MOVED = DetectedHand(
    (0.02, 0.0, 0.42, 0.4), 0.5
)  # A shifted a little: area 0.16, IoU with A ≈ 0.9
B_GROWN = DetectedHand(
    (0.55, 0.0, 1.0, 0.45), 0.9
)  # B grown: area 0.2025, IoU with B ≈ 0.44
N_10 = DetectedHand(
    (0.55, 0.55, 0.97, 0.97), 0.5
)  # newcomer, area 0.1764 (10 % bigger than A)
N_30 = DetectedHand(
    (0.5, 0.5, 0.96, 0.96), 0.5
)  # newcomer, area 0.2116 (32 % bigger than A)
A_FAR = DetectedHand((0.5, 0.5, 0.9, 0.9), 0.5)  # same size as A, no overlap with A


def wait_until(pred: object, timeout: float = 2.0) -> None:
    assert callable(pred)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.005)
    assert pred(), "condition not met within timeout"


# --- padded_box ----------------------------------------------------------------


def test_padded_box_scales_pads_and_rounds() -> None:
    assert padded_box((0.25, 0.25, 0.75, 0.75), 100, 100, 0.0) == (25, 25, 75, 75)
    assert padded_box((0.25, 0.25, 0.75, 0.75), 100, 100, 0.5) == (0, 0, 100, 100)
    assert padded_box((0.25, 0.25, 0.75, 0.75), 100, 100, 0.1) == (20, 20, 80, 80)


def test_padded_box_clamps_to_frame() -> None:
    assert padded_box((0.9, 0.9, 1.0, 1.0), 100, 100, 0.5) == (85, 85, 100, 100)


def test_padded_box_degenerate_box_has_zero_area() -> None:
    x0, y0, x1, y1 = padded_box((1.0, 1.0, 1.0, 1.0), 100, 100, 0.5)
    assert x1 <= x0
    assert y1 <= y0


# --- select_hands ----------------------------------------------------------------


def test_box_area_and_iou() -> None:
    assert box_area(A.box) == pytest.approx(0.16)
    assert box_area((0.5, 0.5, 0.4, 0.4)) == 0.0  # inverted box
    assert box_iou(A.box, A.box) == pytest.approx(1.0)
    assert box_iou(A.box, C.box) == 0.0  # disjoint
    assert box_iou(B.box, B_GROWN.box) == pytest.approx(0.09 / 0.2025)
    assert (
        box_iou(B.box, B_GROWN.box) >= MATCH_IOU
    )  # the slot-stability tests rely on this


def test_select_no_previous_ranks_by_area_and_truncates() -> None:
    assert select_hands((B, A, C), (), 3, "area", 0.2) == (C, A, B)
    assert select_hands((B, A, C), (), 2, "area", 0.2) == (C, A)
    assert select_hands((B, A, C), (), 1, "area", 0.2) == (C,)


def test_select_rank_by_score() -> None:
    assert select_hands((B, A, C), (), 3, "score", 0.2) == (B, A, C)
    assert select_hands((A, C, B), (), 1, "score", 0.2) == (B,)


def test_select_ties_keep_detector_order() -> None:
    d1 = DetectedHand((0.0, 0.0, 0.25, 0.25), 0.5)
    d2 = DetectedHand(
        (0.5, 0.5, 0.75, 0.75), 0.5
    )  # same area (exact in binary), same score
    assert select_hands((d1, d2), (), 2, "area", 0.2) == (d1, d2)
    assert select_hands((d2, d1), (), 2, "area", 0.2) == (d2, d1)


def test_select_hysteresis_keeps_the_incumbent_unless_clearly_beaten() -> None:
    previous = (A,)
    # 10 % bigger newcomer: kept out at 0.2, wins at 0
    assert select_hands((A_MOVED, N_10), previous, 1, "area", 0.2) == (A_MOVED,)
    assert select_hands((A_MOVED, N_10), previous, 1, "area", 0.0) == (N_10,)
    # 30 % bigger newcomer beats the 20 % boost
    assert select_hands((A_MOVED, N_30), previous, 1, "area", 0.2) == (N_30,)


def test_select_far_moved_hand_is_a_newcomer_not_an_incumbent() -> None:
    # A_FAR has no overlap with A, so it gets no boost and the bigger N_10 wins
    assert select_hands((A_FAR, N_10), (A,), 1, "area", 0.2) == (N_10,)


def test_select_slot_order_is_stable_when_sizes_cross() -> None:
    previous = (A, B)  # A in slot 0, B in slot 1
    # detector now returns them the other way round, and B has grown past A
    assert select_hands((B_GROWN, A_MOVED), previous, 2, "area", 0.2) == (
        A_MOVED,
        B_GROWN,
    )


def test_select_newcomer_fills_a_vacated_slot_after_the_incumbents() -> None:
    previous = (A_MOVED, B_GROWN)
    # B left; C appears, bigger than A. A keeps slot 0, C is appended.
    assert select_hands((C, A_MOVED), previous, 2, "area", 0.2) == (A_MOVED, C)


# --- HandStage -------------------------------------------------------------------


def test_stage_publishes_a_copied_crop_matching_the_bbox() -> None:
    detector = ScriptedDetector((DetectedHand((0.25, 0.25, 0.75, 0.75), 0.9),))
    provider = FakeProvider()
    frame = make_frame(1, w=64, h=48)
    provider.frame = frame
    stage = HandStage(provider, target_fps=None, pad=0.0, detector=detector)
    stage.start()
    try:
        wait_until(lambda: stage.latest() is not None)
        time.sleep(0.02)
        r = stage.latest()
        assert r is not None
        assert r.present
        assert len(r.hands) == 1
        h = r.first
        assert h is not None
        assert h.bbox == (16, 12, 48, 36)
        assert h.crop is not None
        assert h.crop.shape == (24, 32, 3)
        assert np.array_equal(h.crop, frame.image[12:36, 16:48])
        assert not np.shares_memory(h.crop, frame.image)
        assert h.score == 0.9
    finally:
        stage.stop()


def test_stage_accepts_a_foreign_frame_class_from_a_foreign_slot() -> None:
    # The stage reads frame_id, ts and image, and declares exactly that
    # (FrameLike). A host's own frame class and slot are a valid upstream as
    # they stand: this file is type-checked, so `HandStage(feed, ...)` is also
    # the static assertion that ForeignFeed is an Upstream[FrameLike].
    detector = ScriptedDetector((DetectedHand((0.25, 0.25, 0.75, 0.75), 0.9),))
    img = np.zeros((48, 64, 3), np.uint8)
    img[..., 1] = np.arange(48)[:, None]
    feed = ForeignFeed()
    feed.frame = ForeignFrame(frame_id=7, ts=123.5, image=img)
    stage = HandStage(feed, target_fps=None, pad=0.0, detector=detector)
    stage.start()
    try:
        wait_until(lambda: stage.latest() is not None)
        r = stage.latest()
        assert r is not None and r.first is not None
        assert (r.frame_id, r.ts) == (7, 123.5)  # copied from the foreign frame
        assert detector.calls == [123.5]  # and handed to the detector as-is
        assert r.first.bbox == (16, 12, 48, 36)
        assert r.first.crop is not None
        assert np.array_equal(r.first.crop, img[12:36, 16:48])
        assert not np.shares_memory(r.first.crop, img)
        assert stage.last_input is feed.frame
    finally:
        stage.stop()


def test_stage_reports_empty_frame_as_present_false() -> None:
    detector = ScriptedDetector(())
    provider = FakeProvider()
    frame = make_frame(1)
    provider.frame = frame
    stage = HandStage(provider, target_fps=None, detector=detector)
    stage.start()
    try:
        wait_until(lambda: stage.latest() is not None)
        r = stage.latest()
        assert r is not None
        assert r.present is False
        assert r.hands == ()
        assert r.first is None
        assert r.frame_id == frame.frame_id
    finally:
        stage.stop()


def test_stage_orders_by_score_and_truncates_to_max_hands() -> None:
    detector = ScriptedDetector(
        (
            DetectedHand((0.0, 0.0, 0.5, 0.5), 0.2),
            DetectedHand((0.0, 0.0, 0.5, 0.5), 0.9),
            DetectedHand((0.0, 0.0, 0.5, 0.5), 0.5),
        )
    )
    provider = FakeProvider()
    provider.frame = make_frame(1)
    stage = HandStage(
        provider, target_fps=None, max_hands=2, rank="score", detector=detector
    )
    stage.start()
    try:
        wait_until(lambda: stage.latest() is not None)
        r = stage.latest()
        assert r is not None
        assert [h.score for h in r.hands] == [0.9, 0.5]
    finally:
        stage.stop()


def test_stage_passes_frame_timestamp_to_detector() -> None:
    detector = ScriptedDetector(())
    provider = FakeProvider()
    frame = make_frame(1)
    provider.frame = frame
    stage = HandStage(provider, target_fps=None, detector=detector)
    stage.start()
    try:
        wait_until(lambda: stage.latest() is not None)
        assert detector.calls == [frame.ts]
    finally:
        stage.stop()


def test_stage_gives_none_crop_for_zero_area_box() -> None:
    detector = ScriptedDetector((DetectedHand((1.0, 1.0, 1.0, 1.0), 0.9),))
    provider = FakeProvider()
    provider.frame = make_frame(1)
    stage = HandStage(provider, target_fps=None, detector=detector)
    stage.start()
    try:
        wait_until(lambda: stage.latest() is not None)
        r = stage.latest()
        assert r is not None
        h = r.first
        assert h is not None
        assert h.crop is None
        assert isinstance(h.bbox, tuple)
        assert len(h.bbox) == 4
    finally:
        stage.stop()


def test_stage_never_closes_a_borrowed_detector_and_reuses_it_on_restart() -> None:
    detector = ScriptedDetector(())
    provider = FakeProvider()
    provider.frame = make_frame(1)
    stage = HandStage(provider, target_fps=None, detector=detector)
    stage.start()
    wait_until(lambda: stage.latest() is not None)
    stage.stop()
    assert detector.closed is False  # the caller owns it

    provider.frame = make_frame(2)
    stage.start()
    try:
        wait_until(lambda: stage.published_count == 2)
        r = stage.latest()
        assert r is not None and r.frame_id == 2
        assert detector.calls == [1.0, 2.0]  # same instance served both runs
    finally:
        stage.stop()
    assert detector.closed is False


def test_stage_owns_the_default_detector_one_per_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeOnnx(ScriptedDetector):
        def __init__(self, num_hands: int) -> None:
            super().__init__(())
            self.num_hands = num_hands
            self.created_on = threading.get_ident()
            created.append(self)  # resolved at call time, defined just below

    created: list[FakeOnnx] = []

    monkeypatch.setattr(hand_module, "OnnxHandDetector", FakeOnnx)
    provider = FakeProvider()
    provider.frame = make_frame(1)
    stage = HandStage(provider, target_fps=None, max_hands=2)

    stage.start()
    wait_until(lambda: stage.latest() is not None)
    stage.stop()
    assert len(created) == 1
    assert created[0].num_hands == 2
    assert created[0].created_on != threading.get_ident()  # built on the worker
    assert created[0].closed is True  # released with the run

    stage.start()
    try:
        wait_until(lambda: stage.published_count == 2)
    finally:
        stage.stop()
    assert len(created) == 2 and created[1] is not created[0]
    assert created[1].closed is True


def test_stage_processes_each_frame_once() -> None:
    detector = ScriptedDetector(())
    provider = FakeProvider()
    provider.frame = make_frame(1)
    stage = HandStage(provider, target_fps=None, detector=detector)
    stage.start()
    try:
        wait_until(lambda: stage.latest() is not None)
        time.sleep(0.05)
        assert len(detector.calls) == 1
    finally:
        stage.stop()


def test_stage_keeps_slot_order_across_frames() -> None:
    detector = ScriptedDetector([(A, B), (B_GROWN, A_MOVED)])
    provider = FakeProvider()
    provider.frame = make_frame(1, w=100, h=100)
    stage = HandStage(
        provider, target_fps=None, pad=0.0, max_hands=2, detector=detector
    )
    stage.start()
    try:
        wait_until(lambda: stage.published_count == 1)
        provider.frame = make_frame(2, w=100, h=100)
        wait_until(lambda: stage.published_count == 2)
        r = stage.latest()
        assert r is not None and r.frame_id == 2
        assert [h.bbox for h in r.hands] == [
            (2, 0, 42, 40),
            (55, 0, 100, 45),
        ]  # A first, then B
    finally:
        stage.stop()


def test_stage_forgets_incumbents_between_runs() -> None:
    # run 1 publishes A; run 2 sees A and a 10 % bigger newcomer with max_hands=1.
    # If the memory leaked across runs, A would be kept; after close() it must not be.
    detector = ScriptedDetector([(A,), (A_MOVED, N_10)])
    provider = FakeProvider()
    provider.frame = make_frame(1, w=100, h=100)
    stage = HandStage(
        provider, target_fps=None, pad=0.0, max_hands=1, detector=detector
    )
    stage.start()
    wait_until(lambda: stage.published_count == 1)
    stage.stop()

    provider.frame = make_frame(2, w=100, h=100)
    stage.start()
    try:
        wait_until(lambda: stage.published_count == 2)
        r = stage.latest()
        assert r is not None and r.first is not None
        assert r.first.bbox == (55, 55, 97, 97)  # N_10, not A_MOVED
    finally:
        stage.stop()


def test_stage_rejects_bad_arguments_before_starting() -> None:
    provider = FakeProvider()
    detector = ScriptedDetector(())
    with pytest.raises(ValueError):
        HandStage(provider, max_hands=0, detector=detector)
    with pytest.raises(ValueError):
        HandStage(provider, hysteresis=-0.1, detector=detector)
    with pytest.raises(ValueError):
        HandStage(provider, rank="size", detector=detector)  # pyright: ignore[reportArgumentType]


# --- Stage timings -------------------------------------------------------------


class SlowDetector(ScriptedDetector):
    def __init__(self, hands: tuple[DetectedHand, ...], work: float) -> None:
        super().__init__(hands)
        self.work = work

    def detect(self, image_bgr: np.ndarray, ts: float) -> tuple[DetectedHand, ...]:
        time.sleep(self.work)
        return super().detect(image_bgr, ts)


def test_hand_result_carries_the_hand_stages_timing_after_the_frames_ts() -> None:
    provider = FakeProvider()
    image = np.zeros((48, 64, 3), np.uint8)
    provider.frame = Frame(1, time.perf_counter(), image)  # ts on the stamps' clock
    stage = HandStage(provider, target_fps=None, detector=SlowDetector((A,), 0.1))
    with stage:
        wait_until(lambda: stage.latest() is not None)
    r = stage.latest()
    assert r is not None
    (timing,) = r.timings
    assert timing.name == "HandStage"
    assert r.ts <= timing.started_at <= timing.computed_at
    assert timing.started_at - r.ts < 1.0  # one clock: the wait is small, not an offset
    assert timing.computed_at - timing.started_at >= 0.08  # the detector's 0.1 s


def test_hand_result_carries_a_timing_for_an_empty_frame_too() -> None:
    provider = FakeProvider()
    provider.frame = make_frame(1)
    stage = HandStage(provider, target_fps=None, detector=ScriptedDetector(()))
    with stage:
        wait_until(lambda: stage.latest() is not None)
    r = stage.latest()
    assert r is not None
    assert not r.present
    assert [t.name for t in r.timings] == ["HandStage"]


def test_hand_result_from_a_foreign_feed_carries_the_timing_too() -> None:
    feed = ForeignFeed()
    image = np.zeros((48, 64, 3), np.uint8)
    feed.frame = ForeignFrame(41, time.perf_counter(), image)
    stage = HandStage(feed, target_fps=None, detector=ScriptedDetector((A,)))
    with stage:
        wait_until(lambda: stage.latest() is not None)
    r = stage.latest()
    assert r is not None
    assert r.frame_id == 41
    (timing,) = r.timings
    assert timing.name == "HandStage"
    assert r.ts <= timing.started_at <= timing.computed_at
    assert timing.started_at - r.ts < 1.0


# --- Model files ---------------------------------------------------------------


def test_ensure_model_lands_a_file_whose_digest_matches(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    target = tmp_path / "cache" / "model.onnx"
    assert ensure_model(target, source.as_uri(), digest) == target
    assert target.read_bytes() == b"weights"


def test_ensure_model_refuses_a_file_whose_digest_differs(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"tampered")
    target = tmp_path / "cache" / "model.onnx"
    with pytest.raises(ValueError, match="model.onnx"):
        ensure_model(target, source.as_uri(), hashlib.sha256(b"weights").hexdigest())
    assert list(target.parent.iterdir()) == []  # neither the model nor a leftover


def test_ensure_model_keeps_a_file_already_there(tmp_path: Path) -> None:
    target = tmp_path / "model.onnx"
    target.write_bytes(b"mine")
    ensure_model(target, (tmp_path / "missing").as_uri(), "0" * 64)
    assert target.read_bytes() == b"mine"


class ScriptedServer(http.server.HTTPServer):
    """Answers each GET with the next `(status, body, announced length)`."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), ScriptedHandler)
        self.script: list[tuple[int, bytes, int]] = []
        self.url = f"http://127.0.0.1:{self.server_port}/model.onnx"


class ScriptedHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        assert isinstance(self.server, ScriptedServer)
        status, body, length = self.server.script.pop(0)
        self.send_response(status)
        self.send_header("Content-Length", str(length))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[ScriptedServer]:
    monkeypatch.setattr(hand_module, "DOWNLOAD_WAITS_S", (0.0, 0.0))
    with ScriptedServer() as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        yield httpd
        httpd.shutdown()
        thread.join()


def test_ensure_model_survives_a_failing_then_a_truncating_server(
    server: ScriptedServer, tmp_path: Path
) -> None:
    server.script = [(504, b"", 0), (200, b"wei", 7), (200, b"weights", 7)]
    path = ensure_model(tmp_path / "model.onnx", server.url)
    assert path.read_bytes() == b"weights"


def test_ensure_model_gives_up_after_three_attempts(
    server: ScriptedServer, tmp_path: Path
) -> None:
    server.script = [(504, b"", 0)] * 4
    with pytest.raises(urllib.error.HTTPError):
        ensure_model(tmp_path / "model.onnx", server.url)
    assert len(server.script) == 1
    assert list(tmp_path.iterdir()) == []


def test_ensure_model_does_not_insist_on_a_missing_file(
    server: ScriptedServer, tmp_path: Path
) -> None:
    server.script = [(404, b"", 0)] * 2
    with pytest.raises(urllib.error.HTTPError):
        ensure_model(tmp_path / "model.onnx", server.url)
    assert len(server.script) == 1


# --- The detector's arithmetic -------------------------------------------------


def test_palm_anchors_are_the_two_grids_cell_centres() -> None:
    anchors = palm_anchors()
    assert anchors.shape == (24 * 24 * 2 + 12 * 12 * 6, 2)
    assert np.allclose(anchors[[0, 1]], 0.5 / 24)  # two anchors on the first cell
    assert np.allclose(anchors[2], (1.5 / 24, 0.5 / 24))  # x runs first
    assert np.allclose(anchors[24 * 24 * 2], 0.5 / 12)  # the coarse grid starts
    assert np.allclose(anchors[-1], 11.5 / 12)


def test_decode_palms_offsets_the_anchor_and_drops_low_scores() -> None:
    regressions, logits = np.zeros((2016, 18), np.float32), np.full(2016, -9.0)
    regressions[5, :4] = (19.2, -9.6, 38.4, 57.6)  # centre offset, size, input pixels
    regressions[5, 4:6] = (1.92, 3.84)  # the first keypoint's offset
    logits[5] = 0.0  # a sigmoid of 0.5
    boxes, keypoints, scores = decode_palms(regressions, logits, 0.5)
    ax, ay = palm_anchors()[5]
    assert scores.tolist() == [0.5]
    assert np.allclose(boxes, [[ax, ay - 0.2, ax + 0.2, ay + 0.1]])
    assert np.allclose(keypoints[0, 0], (ax + 0.01, ay + 0.02))
    assert np.allclose(keypoints[0, 1], (ax, ay))


def test_suppress_keeps_the_best_of_overlapping_boxes() -> None:
    boxes = np.array([[0.0, 0.0, 0.4, 0.4], [0.02, 0, 0.42, 0.4], [0.6, 0.6, 0.9, 0.9]])
    assert suppress(boxes, np.array([0.6, 0.9, 0.7])) == [1, 2]


def palm_keypoints(wrist: tuple[float, float], middle: tuple[float, float]):
    keypoints = np.zeros((7, 2))
    keypoints[0], keypoints[2] = wrist, middle
    return keypoints


def test_palm_region_reaches_toward_the_fingers() -> None:
    box = np.array([100.0, 100.0, 140.0, 120.0])  # centre (120, 110), longer side 40
    up = palm_region(box, palm_keypoints((120, 120), (120, 100)))
    assert up == pytest.approx((120, 90, 104, 0))
    right = palm_region(box, palm_keypoints((110, 110), (130, 110)))
    assert right == pytest.approx((140, 110, 104, math.pi / 2))


def hand_points(angle: float = 0.0) -> np.ndarray:
    """21 points of an upright hand (wrist at the bottom), turned clockwise by `angle`
    about (200, 200)."""
    points = np.zeros((21, 2))
    points[0] = (0, 50)  # wrist
    for finger in range(5):
        for joint in range(4):
            points[1 + 4 * finger + joint] = (-20 + 10 * finger, 20 - 25 * joint)
    points[9] = (0, 20)  # the middle finger's base, straight above the wrist
    cos, sin = math.cos(angle), math.sin(angle)
    return points @ np.array([[cos, sin], [-sin, cos]]) + 200


def test_landmarks_region_turns_with_the_hand() -> None:
    upright, turned = (
        landmarks_region(hand_points()),
        landmarks_region(hand_points(0.7)),
    )
    assert upright.angle == pytest.approx(0)
    assert turned.angle == pytest.approx(0.7)
    assert turned.size == pytest.approx(upright.size)
    # the same place on the hand: turning it back about (200, 200) lands on `upright`
    dx, dy = turned.cx - 200, turned.cy - 200
    cos, sin = math.cos(-0.7), math.sin(-0.7)
    assert (dx * cos - dy * sin + 200, dx * sin + dy * cos + 200) == pytest.approx(
        (upright.cx, upright.cy)
    )


def test_region_to_image_maps_the_picture_onto_the_region() -> None:
    quarter_turn = hand_module.Region(50, 60, 20, math.pi / 2)
    corners = np.array([[0.0, 0.0], [224, 0], [112, 112]])
    # fingers point right in the image: the picture's top-left is the region's top-right
    assert np.allclose(
        apply_affine(region_to_image(quarter_turn, 224), corners),
        [[60, 50], [60, 70], [50, 60]],
    )


# --- OnnxHandDetector over fake sessions ---------------------------------------

SIDE = 192  # the test frame's side: the palm model's own, so nothing is rescaled
IDLE = -9.0  # a logit far under any threshold


class FakePalmSession:
    """Finds a palm at each of `palms`, `(x, y)` in the frame: 20 px wide, fingers up."""

    def __init__(self) -> None:
        self.palms: list[tuple[float, float]] = []
        self.runs = 0
        self.inputs: list[np.ndarray] = []

    def run(self, output_names: None, input_feed: dict[str, np.ndarray]):
        self.runs += 1
        self.inputs.append(input_feed["input_1"])
        regressions = np.zeros((1, 2016, 18), np.float32)
        logits = np.full((1, 2016, 1), IDLE, np.float32)
        for i, (x, y) in enumerate(self.palms):
            ax, ay = palm_anchors()[i] * SIDE
            regressions[0, i, :4] = (x - ax, y - ay, 20, 20)
            regressions[0, i, 4:] = np.tile((x - ax, y - ay), 7)
            regressions[0, i, 5] += 10  # the wrist, below the palm's centre
            logits[0, i, 0] = 5.0 - i  # best first
        return regressions, logits


class FakeLandmarkSession:
    """Answers each run with the next presence of the script (1.0 once it is empty) and
    landmarks spread over the middle half of the region."""

    def __init__(self) -> None:
        self.presences: list[float] = []
        self.runs = 0

    def run(self, output_names: None, input_feed: dict[str, np.ndarray]):
        assert input_feed["input_1"].shape == (1, 224, 224, 3)
        self.runs += 1
        presence = self.presences.pop(0) if self.presences else 1.0
        points = np.full((21, 3), 112.0, np.float32)
        points[0, :2] = (112, 168)  # the wrist, at the bottom
        points[9, :2] = (112, 100)
        points[4, :2], points[20, :2] = (56, 112), (168, 112)
        points[12, :2] = (112, 56)
        one = np.array([[presence]], np.float32)
        return points.reshape(1, 63), one, one, points.reshape(1, 63)


@pytest.fixture
def sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[FakePalmSession, FakeLandmarkSession]:
    palm, landmark = FakePalmSession(), FakeLandmarkSession()

    def fake_open(path: Path, num_threads: int | None):
        return palm if path.name.startswith("palm") else landmark

    monkeypatch.setattr(hand_module, "open_session", fake_open)
    monkeypatch.setattr(hand_module, "ensure_model", lambda path, url, sha256: path)
    return palm, landmark


def black_frame() -> np.ndarray:
    return np.zeros((SIDE, SIDE, 3), np.uint8)


def test_detector_boxes_the_landmarks_and_scores_the_presence(
    sessions: tuple[FakePalmSession, FakeLandmarkSession],
) -> None:
    palm, landmark = sessions
    palm.palms, landmark.presences = [(96, 106)], [0.75]
    (hand,) = OnnxHandDetector().detect(black_frame(), 0.0)
    # the region: 52 px (2.6 x 20) centred 10 px above the palm, at (96, 96); the
    # landmarks fill its middle half
    assert np.array(hand.box) * SIDE == pytest.approx([83, 83, 109, 109], abs=1e-3)
    assert hand.score == 0.75


def test_detector_maps_a_wide_frame_back_through_its_padding(
    sessions: tuple[FakePalmSession, FakeLandmarkSession],
) -> None:
    palm, _ = sessions
    palm.palms = [(96, 106)]  # in the model's 192 px square
    frame = np.zeros((SIDE, 2 * SIDE, 3), np.uint8)  # scaled by a half, padded by 48
    frame[...] = (255, 0, 0)  # blue in BGR
    (hand,) = OnnxHandDetector().detect(frame, 0.0)
    pixels = np.array(hand.box) * (2 * SIDE, SIDE, 2 * SIDE, SIDE)
    assert pixels == pytest.approx([166, 70, 218, 122], abs=1e-3)
    seen = palm.inputs[0][0]
    assert seen[96, 96].tolist() == [0, 0, 1]  # RGB, in [0, 1]
    assert not seen[:48].any() and not seen[144:].any()  # black above and below


def test_detector_does_not_smooth_the_frame_it_shrinks(
    sessions: tuple[FakePalmSession, FakeLandmarkSession],
) -> None:
    palm, _ = sessions
    frame = np.zeros((4 * SIDE, 4 * SIDE, 3), np.uint8)
    frame[:, 1::4] = frame[:, 2::4] = 255  # the columns a bilinear sample falls between
    OnnxHandDetector().detect(frame, 0.0)
    assert (palm.inputs[0] == 1).all()  # smoothing would mix in the black ones


def test_detector_skips_palm_detection_while_every_hand_is_tracked(
    sessions: tuple[FakePalmSession, FakeLandmarkSession],
) -> None:
    palm, landmark = sessions
    palm.palms = [(96, 106)]
    detector = OnnxHandDetector(num_hands=1)
    for _ in range(4):
        assert len(detector.detect(black_frame(), 0.0)) == 1
    assert (palm.runs, landmark.runs) == (1, 4)


def test_detector_forgets_a_lost_hand_and_looks_again(
    sessions: tuple[FakePalmSession, FakeLandmarkSession],
) -> None:
    palm, landmark = sessions
    palm.palms = [(96, 106)]
    detector = OnnxHandDetector(num_hands=1)
    detector.detect(black_frame(), 0.0)

    palm.palms, landmark.presences = [], [0.2]  # the hand leaves
    assert detector.detect(black_frame(), 0.1) == ()
    runs = landmark.runs
    assert detector.detect(black_frame(), 0.2) == ()
    assert landmark.runs == runs  # nothing left to follow
    assert palm.runs == 3

    palm.palms = [(50, 60)]  # and comes back elsewhere
    (hand,) = detector.detect(black_frame(), 0.3)
    assert hand.box[0] * SIDE == pytest.approx(37, abs=1e-3)


def test_a_tracked_hands_palm_starts_no_second_hand(
    sessions: tuple[FakePalmSession, FakeLandmarkSession],
) -> None:
    palm, landmark = sessions
    palm.palms = [(96, 106)]
    detector = OnnxHandDetector(num_hands=2)
    detector.detect(black_frame(), 0.0)
    palm.palms = [(96, 100)]
    assert len(detector.detect(black_frame(), 0.1)) == 1
    assert palm.runs == 2  # a slot is free, so it looked
    assert landmark.runs == 2  # but tried no region for that palm


def test_a_second_hand_joins_after_the_tracked_one_and_num_hands_caps(
    sessions: tuple[FakePalmSession, FakeLandmarkSession],
) -> None:
    palm, _ = sessions
    palm.palms = [(140, 150)]
    detector = OnnxHandDetector(num_hands=2)
    (first,) = detector.detect(black_frame(), 0.0)
    palm.palms = [(40, 50), (140, 150), (40, 150)]
    hands = detector.detect(black_frame(), 0.1)
    assert len(hands) == 2
    assert box_iou(hands[0].box, first.box) > 0.3  # the tracked hand stays first
    assert hands[1].box[0] * SIDE == pytest.approx(27, abs=1e-3)


def test_two_regions_settling_on_one_hand_give_one_hand(
    sessions: tuple[FakePalmSession, FakeLandmarkSession],
) -> None:
    palm, _ = sessions
    palm.palms = [(60, 100), (130, 100)]
    detector = OnnxHandDetector(num_hands=2)
    assert len(detector.detect(black_frame(), 0.0)) == 2
    detector._tracked[1] = detector._tracked[0]  # the second track slid onto the first
    palm.palms = []
    assert len(detector.detect(black_frame(), 0.1)) == 1


def test_detector_runs_on_one_thread_unless_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[int | None] = []
    monkeypatch.setattr(hand_module, "ensure_model", lambda path, url, sha256: path)
    monkeypatch.setattr(
        hand_module,
        "open_session",
        lambda path, num_threads: opened.append(num_threads),
    )
    OnnxHandDetector()
    OnnxHandDetector(num_threads=None)
    assert opened == [1, 1, None, None]  # two models each


def test_detector_rejects_a_bad_num_hands_before_loading_anything() -> None:
    with pytest.raises(ValueError):
        OnnxHandDetector(num_hands=0)
