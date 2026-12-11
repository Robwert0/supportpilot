import numpy as np
import pytest

from supportpilot.data.banking77 import (
    BANKING77_LABELS,
    IntentData,
    load_banking77,
    stratified_split,
)


def toy() -> IntentData:
    texts = [f"msg {i}" for i in range(40)]
    labels = np.array([i % 4 for i in range(40)], dtype=np.int64)
    return IntentData(texts=texts, labels=labels, label_names=["a", "b", "c", "d"])


def test_split_keeps_every_class_in_both_parts() -> None:
    train, val = stratified_split(toy(), val_fraction=0.25, seed=0)
    assert set(train.labels.tolist()) == {0, 1, 2, 3}
    assert set(val.labels.tolist()) == {0, 1, 2, 3}
    assert len(val.texts) == 8


def test_split_has_no_overlap_and_loses_nothing() -> None:
    data = toy()
    train, val = stratified_split(data, val_fraction=0.25, seed=0)
    assert set(train.texts).isdisjoint(val.texts)
    assert sorted(train.texts + val.texts) == sorted(data.texts)


def test_split_keeps_label_meaning() -> None:
    data = toy()
    train, val = stratified_split(data, val_fraction=0.25, seed=0)
    assert train.label_names == data.label_names
    assert val.label_names == data.label_names
    for part in (train, val):
        for text, label in zip(part.texts, part.labels, strict=True):
            assert data.labels[data.texts.index(text)] == label


def test_split_is_reproducible() -> None:
    a, _ = stratified_split(toy(), val_fraction=0.25, seed=0)
    b, _ = stratified_split(toy(), val_fraction=0.25, seed=0)
    assert a.texts == b.texts


def test_split_returns_plain_types() -> None:
    train, val = stratified_split(toy(), val_fraction=0.25, seed=0)
    for part in (train, val):
        assert type(part.texts) is list
        assert part.labels.dtype == np.int64
        assert part.labels.shape == (len(part.texts),)


def test_class_with_two_messages_still_gets_one_in_validation() -> None:
    data = IntentData(
        texts=["x1", "x2", "y1", "y2", "y3", "y4", "y5", "y6", "y7", "y8"],
        labels=np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64),
        label_names=["x", "y"],
    )
    _, val = stratified_split(data, val_fraction=0.1, seed=0)
    assert set(val.labels.tolist()) == {0, 1}


def test_validation_size_follows_each_class_size() -> None:
    data = IntentData(
        texts=[f"big {i}" for i in range(40)] + [f"small {i}" for i in range(4)],
        labels=np.array([0] * 40 + [1] * 4, dtype=np.int64),
        label_names=["big", "small"],
    )
    _, val = stratified_split(data, val_fraction=0.25, seed=0)
    assert int((val.labels == 0).sum()) == 10
    assert int((val.labels == 1).sum()) == 1


@pytest.mark.network
def test_banking77_shapes() -> None:
    train, test = load_banking77("train"), load_banking77("test")
    assert (len(train.texts), len(test.texts)) == (10003, 3080)
    assert len(train.label_names) == 77
    assert train.label_names == test.label_names
    assert type(train.texts) is list
    assert train.labels.dtype == np.int64


def test_label_constant_has_77_unique_names() -> None:
    assert len(BANKING77_LABELS) == len(set(BANKING77_LABELS)) == 77


@pytest.mark.network
def test_label_constant_matches_dataset() -> None:
    assert tuple(load_banking77("train").label_names) == BANKING77_LABELS
