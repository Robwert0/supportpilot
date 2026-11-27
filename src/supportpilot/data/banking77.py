from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class IntentData:
    texts: list[str]
    labels: npt.NDArray[np.int64]
    label_names: list[str]


def load_banking77(split: Literal["train", "test"]) -> IntentData:
    raise NotImplementedError


def stratified_split(
    data: IntentData,
    val_fraction: float,
    seed: int,
) -> tuple[IntentData, IntentData]:
    raise NotImplementedError
