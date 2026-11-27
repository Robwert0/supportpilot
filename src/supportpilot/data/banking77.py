from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from datasets import load_dataset


@dataclass(frozen=True)
class IntentData:
    texts: list[str]
    labels: npt.NDArray[np.int64]
    label_names: list[str]


def load_banking77(split: Literal["train", "test"]) -> IntentData:
    ds = load_dataset("legacy-datasets/banking77", split=split)
    return IntentData(
        texts=[text for text in ds["text"]],
        labels=np.array(ds["label"], dtype=np.int64),
        label_names=ds.features["label"].names,
    )


def stratified_split(
    data: IntentData,
    val_fraction: float,
    seed: int,
) -> tuple[IntentData, IntentData]:
    train: list[int] = []
    val: list[int] = []
    rng = np.random.default_rng(seed)
    for label in np.unique(data.labels):
        idx = np.where(data.labels == label)[0]
        class_size = len(idx)
        k = round(class_size * val_fraction)
        if class_size >= 2:
            k = max(k, 1)

        shuffled = rng.permutation(idx)
        val.extend(shuffled[:k])
        train.extend(shuffled[k:])

    train_data = IntentData(
        texts=[data.texts[i] for i in train],
        labels=data.labels[train],
        label_names=data.label_names,
    )
    val_data = IntentData(
        texts=[data.texts[i] for i in val],
        labels=data.labels[val],
        label_names=data.label_names,
    )

    return train_data, val_data
