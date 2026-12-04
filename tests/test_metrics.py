import numpy as np
from sklearn.metrics import f1_score

from supportpilot.eval.metrics import (
    accuracy,
    confusion_matrix,
    expected_calibration_error,
    macro_f1,
)

# 6 examples, 3 classes. Predictions: 4 right (indexes 0, 2, 3, 4), 2 wrong (1 and 5)
Y_TRUE = np.array([0, 0, 1, 1, 2, 2])
Y_PRED = np.array([0, 1, 1, 1, 2, 0])


def test_accuracy() -> None:
    assert accuracy(Y_TRUE, Y_PRED) == 4 / 6


def test_macro_f1_matches_scikit_learn() -> None:
    assert np.isclose(macro_f1(Y_TRUE, Y_PRED, 3), f1_score(Y_TRUE, Y_PRED, average="macro"))


def test_macro_f1_skips_classes_never_seen() -> None:
    assert np.isclose(macro_f1(Y_TRUE, Y_PRED, 5), macro_f1(Y_TRUE, Y_PRED, 3))


def test_confusion_matrix_rows_are_true_labels() -> None:
    assert confusion_matrix(Y_TRUE, Y_PRED, 3).tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_ece_is_zero_when_confidence_matches_accuracy() -> None:
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_true = np.array([0, 1])
    assert expected_calibration_error(probs, y_true) == 0.0


def test_ece_of_overconfident_wrong_predictions() -> None:
    probs = np.array([[0.9, 0.1], [0.9, 0.1]])
    y_true = np.array([1, 1])
    np.testing.assert_allclose(expected_calibration_error(probs, y_true), 0.9)
