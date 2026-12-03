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
    # Assert accuracy(Y_TRUE, Y_PRED) is exactly 4 / 6
    raise NotImplementedError


def test_macro_f1_matches_scikit_learn() -> None:
    # scikit-learn is the oracle again:
    # Assert macro_f1(Y_TRUE, Y_PRED, 3) is close to f1_score(Y_TRUE, Y_PRED, average="macro")
    raise NotImplementedError


def test_macro_f1_skips_classes_never_seen() -> None:
    # Classes 3 and 4 never appear (not in Y_TRUE, not in Y_PRED).
    # They must not drag the average down with F1 = 0:
    # Assert macro_f1(..., 5) is close to macro_f1(..., 3)
    raise NotImplementedError


def test_confusion_matrix_rows_are_true_labels() -> None:
    # cm[true, predicted] counts examples. Work it out by hand from Y_TRUE / Y_PRED first!
    # Assert confusion_matrix(Y_TRUE, Y_PRED, 3).tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    raise NotImplementedError


def test_ece_is_zero_when_confidence_matches_accuracy() -> None:
    # Two predictions, each 100% confident and both correct -> perfectly calibrated
    # probs = [[1.0, 0.0], [0.0, 1.0]], y_true = [0, 1]
    # Assert expected_calibration_error(probs, y_true) == 0.0
    raise NotImplementedError


def test_ece_of_overconfident_wrong_predictions() -> None:
    # Two predictions, each 90% confident in class 0, but the truth is class 1 for both:
    # confidence 0.9, accuracy 0.0 -> calibration error 0.9
    # probs = [[0.9, 0.1], [0.9, 0.1]], y_true = [1, 1]
    # Assert the ECE is close to 0.9 (np.isclose)
    raise NotImplementedError
