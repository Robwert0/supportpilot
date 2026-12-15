import textwrap
from pathlib import Path

import pytest
import yaml

from supportpilot.helpcentre.articles import (
    ARTICLE_RULES,
    Article,
    articles_sha256,
    build_article_messages,
    load_articles,
    parse_article,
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

BODY = (
    "If a card payment was cancelled or reverted, the money goes back to your account.\n"
    "\n"
    "## What to do\n"
    "\n"
    "1. Check the payment in Cards → Card payments.\n"
    "2. If it is still missing, contact us through in-app chat.\n"
    "\n"
    "---\n"
    "\n"
    "Refunds can take up to 7 days to appear."
)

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


def test_parse_article_round_trips_render_article() -> None:
    spec = ArticleSpec(
        id="reverted-card-payments",
        title="Why was my card payment cancelled or reverted?",
        intents=["reverted_card_payment?"],
        sections=["Card payments"],
    )

    article = parse_article(render_article(spec, BODY))
    assert article == Article(id=spec.id, title=spec.title, intents=spec.intents, body=BODY)


def test_parse_article_missing_key_raises() -> None:
    text = textwrap.dedent("""\
    ---
    id: reverted-card-payments
    intents:
    - reverted_card_payment?
    ---

    Body.
    """)
    with pytest.raises(ValueError, match="reverted-card-payments.*title"):
        parse_article(text)


def test_parse_article_empty_body_raises() -> None:
    text = textwrap.dedent("""\
    ---
    id: reverted-card-payments
    title: Why was my card payment cancelled or reverted?
    intents:
    - reverted_card_payment?
    ---

    # Why was my card payment cancelled or reverted?
    """)
    with pytest.raises(ValueError, match="reverted-card-payments.*empty"):
        parse_article(text)


def test_parse_article_heading_not_matching_title_raises() -> None:
    text = textwrap.dedent("""\
    ---
    id: reverted-card-payments
    title: Why was my card payment cancelled or reverted?
    intents:
    - reverted_card_payment?
    ---

    # Something else

    Body.
    """)
    with pytest.raises(ValueError, match="reverted-card-payments.*heading"):
        parse_article(text)


def write_article(directory: Path, file_id: str, article_id: str) -> None:
    spec = ArticleSpec(
        id=article_id, title=f"Title {article_id}", intents=["card_arrival"], sections=[]
    )
    (directory / f"{file_id}.md").write_text(render_article(spec, "Body."), encoding="utf-8")


def test_load_articles_sorted_by_id(tmp_path: Path) -> None:
    write_article(tmp_path, "card-b", "card-b")
    write_article(tmp_path, "card-a", "card-a")
    assert [article.id for article in load_articles(tmp_path)] == ["card-a", "card-b"]


def test_load_articles_id_not_matching_file_name_raises(tmp_path: Path) -> None:
    write_article(tmp_path, "card-a", "card-b")
    with pytest.raises(ValueError, match="card-a.md.*card-b"):
        load_articles(tmp_path)


def test_load_articles_error_names_the_file(tmp_path: Path) -> None:
    (tmp_path / "broken.md").write_text(
        "---\nid: broken\ntitle: T\nintents:\n- card_arrival\n---\n\n# T\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="broken.md.*empty body"):
        load_articles(tmp_path)


def test_load_articles_empty_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no articles"):
        load_articles(tmp_path)


def write_two_files(directory: Path) -> None:
    (directory / "card-a.md").write_text("first article\n", encoding="utf-8")
    (directory / "card-b.md").write_text("second article\n", encoding="utf-8")


def test_articles_sha256_is_a_hex_digest(tmp_path: Path) -> None:
    write_two_files(tmp_path)
    digest = articles_sha256(tmp_path)
    assert len(digest) == 64
    assert set(digest) <= set("0123456789abcdef")


def test_articles_sha256_same_files_same_hash(tmp_path: Path) -> None:
    write_two_files(tmp_path)
    assert articles_sha256(tmp_path) == articles_sha256(tmp_path)


def test_articles_sha256_changes_when_content_changes(tmp_path: Path) -> None:
    write_two_files(tmp_path)
    before = articles_sha256(tmp_path)
    (tmp_path / "card-b.md").write_text("second articlE\n", encoding="utf-8")
    assert articles_sha256(tmp_path) != before


def test_articles_sha256_changes_when_a_file_is_renamed(tmp_path: Path) -> None:
    write_two_files(tmp_path)
    before = articles_sha256(tmp_path)
    (tmp_path / "card-b.md").rename(tmp_path / "card-c.md")
    assert articles_sha256(tmp_path) != before
