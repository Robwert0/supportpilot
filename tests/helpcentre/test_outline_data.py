from pathlib import Path

from supportpilot.data.banking77 import BANKING77_LABELS
from supportpilot.helpcentre.articles import split_sections
from supportpilot.helpcentre.outline import gold_articles_by_intent, load_outline

OUTLINE = Path(__file__).parents[2] / "data" / "helpcentre" / "outline.yaml"
BANK_FACTS = OUTLINE.with_name("bank_facts.md")


def test_every_label_has_an_article() -> None:
    gold = gold_articles_by_intent(load_outline(OUTLINE))
    assert set(BANKING77_LABELS) - gold.keys() == set()


def test_outline_names_only_real_labels() -> None:
    gold = gold_articles_by_intent(load_outline(OUTLINE))
    assert gold.keys() - set(BANKING77_LABELS) == set()


def test_each_label_has_one_to_three_articles() -> None:
    gold = gold_articles_by_intent(load_outline(OUTLINE))
    assert {intent: len(ids) for intent, ids in gold.items() if not 1 <= len(ids) <= 3} == {}


def test_outline_sections_are_real_facts_headings() -> None:
    headings = split_sections(BANK_FACTS.read_text(encoding="utf-8")).keys()
    unknown = {
        spec.id: [name for name in spec.sections if name not in headings]
        for spec in load_outline(OUTLINE)
    }
    assert {article: names for article, names in unknown.items() if names} == {}


def test_every_article_names_at_least_one_section() -> None:
    assert [spec.id for spec in load_outline(OUTLINE) if not spec.sections] == []
