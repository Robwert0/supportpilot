import pytest

from supportpilot.eval.retrieval import mean_reciprocal_rank, recall_at_k

RANKED = [
    ["a", "b", "c"],
    ["b", "c", "a"],
    ["c", "b", "a"],
]

GOLD = [
    {"a"},
    {"c", "d"},
    {"d"},
]


def test_recall_at_1_matches_hand_computed_value() -> None:
    assert recall_at_k(RANKED, GOLD, 1) == pytest.approx(1 / 3)


def test_recall_at_3_matches_hand_computed_value() -> None:
    assert recall_at_k(RANKED, GOLD, 3) == pytest.approx(2 / 3)


def test_mrr_matches_hand_computed_value() -> None:
    assert mean_reciprocal_rank(RANKED, GOLD) == pytest.approx(1 / 2)


def test_recall_never_decreases_as_k_grows() -> None:
    recall = [recall_at_k(RANKED, GOLD, k) for k in range(1, 5)]
    assert recall == sorted(recall)


def test_empty_gold_set_raises() -> None:
    gold = [{"a"}, set(), {"d"}]
    with pytest.raises(ValueError, match="empty gold set"):
        recall_at_k(RANKED, gold, 1)

    with pytest.raises(ValueError, match="empty gold set"):
        mean_reciprocal_rank(RANKED, gold)


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError, match="3 rankings.*2 gold sets"):
        recall_at_k(RANKED, GOLD[:2], 1)

    with pytest.raises(ValueError, match="3 rankings.*2 gold sets"):
        mean_reciprocal_rank(RANKED, GOLD[:2])


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_raises(k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        recall_at_k(RANKED, GOLD, k)
