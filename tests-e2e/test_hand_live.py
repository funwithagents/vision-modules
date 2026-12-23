import cv2
import numpy as np
from support import hand_image_path, no_hand_image_path, two_hands_image_path

from vision_modules.hand import OnnxHandDetector, box_iou


def test_detector_finds_nothing_without_a_hand() -> None:
    img = cv2.imread(str(no_hand_image_path()))
    assert img is not None
    det = OnnxHandDetector()
    try:
        assert det.detect(np.zeros((480, 640, 3), np.uint8), 0.0) == ()
        assert det.detect(img, 0.1) == ()
    finally:
        det.close()


def test_detector_finds_then_follows_the_hand_in_a_real_photo() -> None:
    img = cv2.imread(str(hand_image_path()))
    assert img is not None
    det = OnnxHandDetector(num_hands=2)
    try:
        (found,) = det.detect(img, 0.0)
        (followed,) = det.detect(img, 0.1)  # through tracking, not a new detection
    finally:
        det.close()
    x0, y0, x1, y1 = found.box
    assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    assert found.score >= 0.5
    assert box_iou(found.box, followed.box) >= 0.8


def test_detector_returns_at_most_num_hands() -> None:
    img = cv2.imread(str(two_hands_image_path()))
    assert img is not None
    two = OnnxHandDetector(num_hands=2)
    one = OnnxHandDetector(num_hands=1)
    try:
        found_two = two.detect(img, 0.0)
        found_one = one.detect(img, 0.0)
    finally:
        two.close()
        one.close()
    assert len(found_two) == 2
    assert box_iou(found_two[0].box, found_two[1].box) < 0.5  # two distinct hands
    assert len(found_one) == 1  # never more than num_hands: the spec's one-count trade
