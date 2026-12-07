import json
from collections.abc import Mapping
from pathlib import Path

REQUIRED_KEYS = frozenset(
    {
        "model",
        "seed",
        "hyperparams",
        "label_names",
        "val",
        "test",
        "train_seconds",
    }
)


def write_results(path: Path, record: Mapping[str, object]) -> Path:
    missing = REQUIRED_KEYS.difference(record.keys())
    if missing:
        raise ValueError(f"Missing keys: {sorted(missing)}")
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)

    return path
