import numpy as np

from vision_modules.gesture_classifier import HaGRIDResNetClassifier


def test_hagrid_model_loads_and_scores_every_class() -> None:
    clf = HaGRIDResNetClassifier()
    try:
        assert len(clf.labels) == 19 and "no_gesture" in clf.labels
        scores = clf.classify(np.full((224, 100, 3), 127, np.uint8))
        assert set(scores) == set(clf.labels)
        assert abs(sum(scores.values()) - 1.0) < 1e-3
    finally:
        clf.close()
