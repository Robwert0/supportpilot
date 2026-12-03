import math
import re
from collections import defaultdict

import numpy as np


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _idf(df_array: np.ndarray, n: int) -> np.ndarray:
    df_len = len(df_array)
    idf = np.zeros(df_len)
    for i in range(df_len):
        idf[i] = math.log((1 + n) / (1 + df_array[i])) + 1

    return idf


class TfidfVectorizer:
    def __init__(self, max_features: int | None = None, min_df: int = 1) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.vocabulary: dict[str, int] = {}
        self.idf = np.zeros(0)

    def fit(self, texts: list[str]) -> TfidfVectorizer:
        self.vocabulary = {}
        df: defaultdict[str, int] = defaultdict(int)
        for text in texts:
            for token in set(tokenize(text)):
                df[token] += 1

        kept_words = [item for item, value in df.items() if value >= self.min_df]
        if self.max_features is not None:
            kept_words = sorted(kept_words, key=lambda x: (-df[x], x))
            kept_words = kept_words[: self.max_features]

        sorted_words = sorted(kept_words)
        for i, word in enumerate(sorted_words):
            self.vocabulary[word] = i

        df_array = np.array([df[word] for word in sorted_words])
        self.idf = _idf(df_array, len(texts))
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        counts = np.zeros((len(texts), len(self.vocabulary)), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in tokenize(text):
                if token in self.vocabulary:
                    counts[i, self.vocabulary[token]] += 1

        weighted = counts * self.idf
        norms = np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-5)
        result: np.ndarray = (weighted / norms).astype(np.float32)

        return result
