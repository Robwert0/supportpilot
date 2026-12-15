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


RETRIEVAL_KEYS: frozenset[str] = frozenset(
    {
        "embedding_model",
        "n_articles",
        "n_queries",
        "k_values",
        "recall",
        "mrr",
        "articles_sha256",
        "seed",
        "seconds",
    }
)


def write_results(
    path: Path, record: Mapping[str, object], required: frozenset[str] = REQUIRED_KEYS
) -> Path:
    missing = required.difference(record.keys())
    if missing:
        raise ValueError(f"Missing keys: {sorted(missing)}")
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)

    return path
