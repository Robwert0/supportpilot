import json
from pathlib import Path

import pytest

from supportpilot.eval.report import REQUIRED_KEYS, write_results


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

