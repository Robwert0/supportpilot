import time
from copy import deepcopy

import torch
from torch.utils.data import DataLoader

from supportpilot import config
from supportpilot.data.banking77 import load_banking77, stratified_split
from supportpilot.eval.metrics import accuracy, expected_calibration_error, macro_f1
from supportpilot.eval.report import write_results
from supportpilot.intent.bag_torch import (
    BagClassifier,
    build_vocab,
    collate,
    encode,
    predict_logits,
    set_seed,
    train_epoch,
)
from supportpilot.intent.calibration import fit_temperature

CHECKPOINT_PATH = config.ARTIFACTS_DIR / "intent_torch.pt"
RESULTS_JSON = config.RESULTS_DIR / "intent_torch.json"
MAX_EPOCHS = 100


def evaluate(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
    temperature: float = 1.0,
):
    y_true = labels.numpy()
    y_pred = logits.argmax(dim=1).numpy()

    raw_probs = torch.softmax(logits, dim=1).numpy()
    calibrate_probs = torch.softmax(logits / temperature, dim=1).numpy()

    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, n_classes),
        "ece_raw": expected_calibration_error(raw_probs, y_true),
        "ece": expected_calibration_error(calibrate_probs, y_true),
    }


def main():
    # Load data
    train_full = load_banking77("train")
    test_full = load_banking77("test")
    train_data, val_data = stratified_split(
        train_full, val_fraction=config.VAL_FRACTION, seed=config.SEED
    )
    n_classes = len(train_full.label_names)

    # Structure the data
    text = train_data.texts
    vocabulary = build_vocab(text)
    train_items = [
        (encode(t, vocabulary), y) for (t, y) in zip(train_data.texts, train_data.labels)
    ]
    val_items = [(encode(v, vocabulary), y) for (v, y) in zip(val_data.texts, val_data.labels)]
    test_items = [(encode(t, vocabulary), y) for (t, y) in zip(test_full.texts, test_full.labels)]

    # Train Model
    set_seed(config.SEED)

    train_loader = DataLoader(train_items, batch_size=64, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_items, batch_size=64, shuffle=False, collate_fn=collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BagClassifier(len(vocabulary), n_classes).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_f1 = -1.0
    best_weights = None
    epochs_without_improvement = 0
    patience = 5

    start = time.perf_counter()

    for epoch in range(MAX_EPOCHS):
        loss = train_epoch(model, train_loader, optimizer, device)

        logits, labels = predict_logits(model, val_loader, device)
        predictions = logits.argmax(dim=1)

        y_true = labels.numpy()
        y_pred = predictions.numpy()

        val_acc = accuracy(y_true, y_pred)
        val_f1 = macro_f1(y_true, y_pred, n_classes)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_weights = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch: {epoch + 1} loss: {loss:.4f}"
            f" val_acc: {val_acc:.4f} val_f1: {val_f1:.4f} best_f1: {best_f1:.4f}"
        )

        if epochs_without_improvement >= patience:
            print(f"Stopping: validation F1 has not improved for {patience} epochs")
            break

    train_seconds = time.perf_counter() - start

    if best_weights is None:
        raise RuntimeError("No weights found")

    model.load_state_dict(best_weights)

    val_logits, val_labels = predict_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_labels)

    val_metrics = evaluate(
        val_logits,
        val_labels,
        n_classes,
        temperature,
    )

    test_loader = DataLoader(test_items, batch_size=64, shuffle=False, collate_fn=collate)
    test_logits, test_labels = predict_logits(model, test_loader, device)

    test_metrics = evaluate(
        test_logits,
        test_labels,
        n_classes,
        temperature,
    )

    results = {
        "model": "torch_embedding_bag",
        "seed": config.SEED,
        "hyperparams": {
            "lr": optimizer.param_groups[0]["lr"],
            "epochs": epoch + 1,
            "max_epochs": MAX_EPOCHS,
            "batch_size": train_loader.batch_size,
            "patience": patience,
            "dim": model.embed.embedding_dim,
            "dropout": model.dropout.p,
            "vocabulary_size": len(vocabulary),
            "val_fraction": config.VAL_FRACTION,
        },
        "label_names": train_full.label_names,
        "temperature": temperature,
        "val": val_metrics,
        "test": test_metrics,
        "train_seconds": train_seconds,
    }
    write_results(RESULTS_JSON, results)

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocabulary": vocabulary,
            "label_names": train_full.label_names,
            "model_config": {
                "vocab_size": len(vocabulary),
                "n_classes": n_classes,
                "dim": model.embed.embedding_dim,
                "dropout": model.dropout.p,
            },
            "temperature": temperature,
            "val": val_metrics,
            "test": test_metrics,
            "train_seconds": train_seconds,
        },
        CHECKPOINT_PATH,
    )


if __name__ == "__main__":
    main()
