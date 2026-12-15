from collections.abc import Sequence


def _check(ranked: Sequence[Sequence[str]], gold: Sequence[set[str]]) -> None:
    if any(not ids for ids in gold):
        raise ValueError("empty gold set")
    if len(ranked) != len(gold):
        raise ValueError(f"{len(ranked)} rankings but {len(gold)} gold sets")


def recall_at_k(ranked: Sequence[Sequence[str]], gold: Sequence[set[str]], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    _check(ranked, gold)

    hits = 0
    for ranking, ids in zip(ranked, gold):
        if set(ranking[:k]) & ids:
            hits += 1

    return hits / len(gold)


def mean_reciprocal_rank(ranked: Sequence[Sequence[str]], gold: Sequence[set[str]]) -> float:
    _check(ranked, gold)

    total = 0.0
    for ranking, ids in zip(ranked, gold):
        for position, article_id in enumerate(ranking, start=1):
            if article_id in ids:
                total += 1 / position
                break

    return total / len(gold)
