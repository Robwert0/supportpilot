import pytest
import yaml

from supportpilot.helpcentre.articles import (
    ARTICLE_RULES,
    build_article_messages,
    render_article,
    split_sections,
)
from supportpilot.helpcentre.outline import ArticleSpec

FACTS = """# Test Bank facts

Intro text before the first section.

## The bank
- In-app chat only.

## App menus
- Cards → Track delivery

## Cards
- Cards arrive in 3-5 working days.

## Transfers
- UK transfers usually arrive within 2 hours.
"""

SPEC = ArticleSpec(
    id="card-delivery-times",
    title="When will my new card arrive?",
    intents=["card_arrival", "card_delivery_estimate"],
    sections=["Cards"],
)

OTHER_SPEC = ArticleSpec(
    id="transfer-times",
    title="How long do transfers take?",
    intents=["transfer_timing"],
    sections=["Transfers"],
)


def test_messages_are_system_then_user() -> None:
    messages = build_article_messages(SPEC, FACTS)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_split_sections_maps_headings_in_sheet_order() -> None:
    sections = split_sections(FACTS)
    assert list(sections) == ["The bank", "App menus", "Cards", "Transfers"]
    assert sections["Cards"] == "## Cards\n- Cards arrive in 3-5 working days."


def test_system_message_has_always_included_and_own_sections_only() -> None:
    system = build_article_messages(SPEC, FACTS)[0]["content"]
    assert "## The bank" in system
    assert "## App menus" in system
    assert "Cards arrive in 3-5 working days." in system
    assert "## Transfers" not in system
    assert "Intro text" not in system


def test_user_message_names_the_title_and_intents() -> None:
    messages = build_article_messages(SPEC, FACTS)
    assert SPEC.title in messages[1]["content"]
    assert all(elem in messages[1]["content"] for elem in SPEC.intents)


def test_system_message_starts_with_the_rules_for_every_article() -> None:
    for spec in (SPEC, OTHER_SPEC):
        assert build_article_messages(spec, FACTS)[0]["content"].startswith(ARTICLE_RULES)


def test_sections_keep_sheet_order_not_outline_order() -> None:
    spec = ArticleSpec(
        id="both", title="Both?", intents=["card_arrival"], sections=["Transfers", "Cards"]
    )
    system = build_article_messages(spec, FACTS)[0]["content"]
    assert system.index("## Cards") < system.index("## Transfers")


def test_unknown_section_raises() -> None:
    spec = ArticleSpec(id="typo", title="Typo?", intents=["card_arrival"], sections=["Card"])
    with pytest.raises(ValueError, match="typo.*Card"):
        build_article_messages(spec, FACTS)


def test_system_message_states_the_writing_rules() -> None:
    messages = build_article_messages(SPEC, FACTS)
    system = messages[0]["content"].lower()
    assert "emoji" in system
    assert "date" in system
    assert "phone" in system
    assert "only the facts" in system


def test_render_article_front_matter_round_trips() -> None:
    text = render_article(SPEC, "Your card arrives in 3-5 working days.\n")
    assert text.startswith("---\n")
    _, front_matter, body = text.split("---\n", 2)
    assert yaml.safe_load(front_matter) == {
        "id": SPEC.id,
        "title": SPEC.title,
        "intents": SPEC.intents,
    }
    assert body == f"\n# {SPEC.title}\n\nYour card arrives in 3-5 working days.\n"


def test_render_article_quotes_yaml_special_characters() -> None:
    spec = ArticleSpec(
        id="reverted-card-payments",
        title="Why was my payment reverted: what now?",
        intents=["reverted_card_payment?"],
        sections=["Card payments"],
    )
    _, front_matter, _ = render_article(spec, "Body.").split("---\n", 2)
    assert yaml.safe_load(front_matter)["intents"] == ["reverted_card_payment?"]
    assert yaml.safe_load(front_matter)["title"] == spec.title
