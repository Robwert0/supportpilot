import time
from itertools import product
from pathlib import Path

import numpy as np

from supportpilot.data.banking77 import load_banking77, stratified_split
from supportpilot.eval.metrics import (
    accuracy,
    confusion_matrix,
    expected_calibration_error,
    macro_f1,
)
from supportpilot.eval.report import write_results
from supportpilot.features.tfidf import TfidfVectorizer
from supportpilot.intent.softmax_numpy import SoftmaxRegression

SEED = 0
VAL_FRACTION = 0.1
MAX_FEATURES = 5000
EPOCHS = 30
BATCH_SIZE = 64
GRID = list(product([0.5, 2.0], [1e-5, 1e-4, 1e-3]))  # (lr, l2) pairs: 6 runs
RESULTS_JSON = Path("results/intent_numpy.json")
RESULTS_CONFUSION = Path("results/intent_numpy_confusion.npy")


def evaluate(
    model: SoftmaxRegression, x: np.ndarray, y: np.ndarray, n_classes: int
) -> dict[str, float]:
    y_pred = model.predict(x)
    proba = model.predict_proba(x)
    f1 = macro_f1(y, y_pred, n_classes)
    acc = accuracy(y, y_pred)
    ece = expected_calibration_error(proba, y)
    return {
        "accuracy": acc,
        "ece": ece,
        "macro_f1": f1,
    }


def train(
    x: np.ndarray, y: np.ndarray, n_classes: int, lr: float, l2: float
) -> tuple[SoftmaxRegression, list[float]]:
    model = SoftmaxRegression(x.shape[1], n_classes, l2=l2, seed=SEED)
    losses = model.fit(x, y, epochs=EPOCHS, lr=lr, batch_size=BATCH_SIZE)
    return model, losses


def main() -> None:
    # Load data
    train_full = load_banking77("train")
    test = load_banking77("test")
    train_data, val_data = stratified_split(train_full, val_fraction=VAL_FRACTION, seed=SEED)
    n_classes = len(train_full.label_names)
    print(
        f"Train size: {len(train_data.texts)} \nValidation size: {len(val_data.texts)} \nTest size: {len(test.texts)} \nNumber of classes: {n_classes}"
    )

    # Train the data
    text = train_data.texts
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES).fit(text)
    (x_train, x_val, x_test) = (
        vectorizer.transform(text),
        vectorizer.transform(val_data.texts),
        vectorizer.transform(test.texts),
    )
    print(
        f"Vocabulary size: {len(vectorizer.vocabulary)}, x_train: {x_train.shape}, x_val: {x_val.shape}, x_test: {x_test.shape}"
    )

    # Train the model
    best_f1 = -1.0
    best_params = None
    for lr, l2 in GRID:
        model, _ = train(x_train, train_data.labels, n_classes, lr=lr, l2=l2)
        f1 = evaluate(model, x_val, val_data.labels, n_classes)["macro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_params = (lr, l2)
        print(f"lr={lr} l2={l2} val macro_F1={f1:.4f}")

    print(f"Best params: {best_params}")

    # Retrain and Times the Model
    start = time.perf_counter()
    if best_params is None:
        raise Exception("No params found")
    lr, l2 = best_params
    model, losses = train(x_train, train_data.labels, n_classes, lr, l2)
    train_seconds = time.perf_counter() - start
    print(
        f"loss: first epoch {losses[0]:.3f} → last epoch {losses[-1]:.3f}  ({train_seconds:.1f} s)"
    )

    # Evaluate model metrics
    val_metrics = evaluate(model, x_val, val_data.labels, n_classes)
    test_metrics = evaluate(model, x_test, test.labels, n_classes)
    print(f"Validation metrics: {val_metrics}\nTest metrics: {test_metrics}")

    # Save the results
    results = {
        "model": "numpy_softmax_tfidf",
        "seed": SEED,
        "hyperparams" : {
            "lr": lr,
            "l2": l2,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "max_features": MAX_FEATURES,
            "vocabulary_size": len(vectorizer.vocabulary),
        },
        "label_names": train_full.label_names,
        "val": val_metrics,
        "test": test_metrics,
        "train_seconds": train_seconds,
    }

    write_results(RESULTS_JSON, results)
    np.save(RESULTS_CONFUSION, confusion_matrix(test.labels, model.predict(x_test), n_classes))
        


if __name__ == "__main__":
    main()
