import json
from pathlib import Path

import pytest

from supportpilot.eval.report import REQUIRED_KEYS, RETRIEVAL_KEYS, write_results


def test_write_results_requires_all_keys(tmp_path: Path) -> None:
    source = tmp_path / "r.json"
    with pytest.raises(ValueError, match="test"):
        write_results(source, {"model": "x"})
    assert not source.exists()


def test_write_results_roundtrip(tmp_path: Path) -> None:

    record = {key: 0 for key in REQUIRED_KEYS} | {"label_names": ["a"]}
    source = tmp_path / "r.json"
    write_results(source, record)
    assert json.loads(source.read_text(encoding="utf-8"))["label_names"] == ["a"]


def retrieval_record() -> dict[str, object]:
    return {
        "embedding_model": "test-model",
        "n_articles": 3,
        "n_queries": 10,
        "k_values": [1, 3, 5],
        "recall": {"1": 0.5, "3": 0.8, "5": 0.9},
        "mrr": 0.65,
        "articles_sha256": "0" * 64,
        "seed": 0,
        "seconds": 1.5,
    }


def test_retrieval_record_missing_mrr_raises(tmp_path: Path) -> None:
    record = retrieval_record()
    del record["mrr"]
    path = tmp_path / "r.json"
    with pytest.raises(ValueError, match="mrr"):
        write_results(path, record, RETRIEVAL_KEYS)
    assert not path.exists()


def test_retrieval_record_with_all_keys_is_written(tmp_path: Path) -> None:
    path = write_results(tmp_path / "r.json", retrieval_record(), RETRIEVAL_KEYS)
    assert json.loads(path.read_text(encoding="utf-8")) == retrieval_record()


def test_retrieval_record_does_not_need_classifier_keys(tmp_path: Path) -> None:
    record = retrieval_record()
    assert REQUIRED_KEYS.isdisjoint(record.keys() - {"seed"})
    write_results(tmp_path / "r.json", record, RETRIEVAL_KEYS)
