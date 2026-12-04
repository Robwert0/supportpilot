import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean((y_true == y_pred).astype(float))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm)
    predicted = cm.sum(axis=0)
    actual = cm.sum(axis=1)

    recall = np.divide(tp, actual, out=np.zeros(n_classes), where=actual > 0)
    precision = np.divide(tp, predicted, out=np.zeros(n_classes), where=predicted > 0)

    mask = (actual > 0) | (predicted > 0)
    f1 = 2 * np.divide(
        recall * precision,
        recall + precision,
        out=np.zeros(n_classes),
        where=recall + precision > 0,
    )

    return float(np.mean(f1[mask]))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        matrix[true][pred] += 1
    return matrix

def expected_calibration_error(probs: np.ndarray,  y_true: np.ndarray, n_bins: int = 15) -> float:
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    correct = predicted == y_true

    bins = np.minimum((confidence *  n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.sum() == 0 or not in_bin.any():
            continue
        acc = np.mean(correct[in_bin])
        conf = np.mean(confidence[in_bin])
        weight = in_bin.sum() / len(probs)
        total += weight * np.abs(acc - conf)
    return float(total)
