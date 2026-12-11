from pathlib import Path

from supportpilot.data.banking77 import BANKING77_LABELS
from supportpilot.helpcentre.outline import gold_articles_by_intent, load_outline

OUTLINE = Path(__file__).parents[2] / "data" / "helpcentre" / "outline.yaml"


def test_every_label_has_an_article() -> None:
    gold = gold_articles_by_intent(load_outline(OUTLINE))
    assert set(BANKING77_LABELS) - gold.keys() == set()


def test_outline_names_only_real_labels() -> None:
    gold = gold_articles_by_intent(load_outline(OUTLINE))
    assert gold.keys() - set(BANKING77_LABELS) == set()


def test_each_label_has_one_to_three_articles() -> None:
    gold = gold_articles_by_intent(load_outline(OUTLINE))
    assert {intent: len(ids) for intent, ids in gold.items() if not 1 <= len(ids) <= 3} == {}
