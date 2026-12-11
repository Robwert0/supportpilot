from pathlib import Path

import pytest

from supportpilot.helpcentre.outline import ArticleSpec, gold_articles_by_intent, load_outline


def test_load_outlines_params(tmp_path: Path) -> None:
    path = tmp_path / "outline.yaml"
    path.write_text("""
    articles:
    - id: card-delivery-times
      title: When will my new card arrive ?
      intents: [card_arrival, card_delivery_estimate]
      sections: [Cards]
    - id: report-lost-or-stolen-card
      title: What to do if your card is lost or stolen
      intents: [lost_or_stolen_card]
      sections: [Cards]
    """)
    outlines = load_outline(path)
    assert outlines == [
        ArticleSpec(
            id="card-delivery-times",
            title="When will my new card arrive ?",
            intents=["card_arrival", "card_delivery_estimate"],
            sections=["Cards"],
        ),
        ArticleSpec(
            id="report-lost-or-stolen-card",
            title="What to do if your card is lost or stolen",
            intents=["lost_or_stolen_card"],
            sections=["Cards"],
        ),
    ]


def test_gold_articles_by_intent() -> None:
    specs = [
        ArticleSpec(
            id="card-delivery-times",
            title="When will my new card arrive ?",
            intents=["card_arrival", "card_delivery_estimate"],
            sections=["Cards"],
        ),
        ArticleSpec(
            id="report-lost-or-stolen-card",
            title="What to do if your card is lost or stolen",
            intents=["lost_or_stolen_card"],
            sections=["Cards"],
        ),
    ]

    gold_mapping = gold_articles_by_intent(specs=specs)
    assert gold_mapping == {
        "card_arrival": {"card-delivery-times"},
        "card_delivery_estimate": {"card-delivery-times"},
        "lost_or_stolen_card": {"report-lost-or-stolen-card"},
    }


def test_load_outline_missing_key_raises(tmp_path: Path) -> None:
    path = tmp_path / "outline.yaml"
    path.write_text("""
    articles:
    - id: card-delivery-times
      intents: [card_arrival]
      sections: [Cards]
    """)
    with pytest.raises(ValueError, match="card-delivery-times.*title"):
        load_outline(path)


def test_load_outline_intents_not_a_list_raises(tmp_path: Path) -> None:
    path = tmp_path / "outline.yaml"
    path.write_text("""
    articles:
    - id: card-delivery-times
      title: When will my new card arrive?
      intents: card_arrival
      sections: [Cards]
    """)
    with pytest.raises(ValueError, match="card-delivery-times.*intents"):
        load_outline(path)


def test_load_outline_duplicate_id_raises(tmp_path: Path) -> None:
    path = tmp_path / "outline.yaml"
    path.write_text("""
    articles:
    - id: card-delivery-times
      title: When will my new card arrive?
      intents: [card_arrival]
      sections: [Cards]
    - id: card-delivery-times
      title: How long does card delivery take?
      intents: [card_delivery_estimate]
      sections: [Cards]
    """)
    with pytest.raises(ValueError, match="duplicate.*card-delivery-times"):
        load_outline(path)


@pytest.mark.parametrize(
    "bad_id", ["Card-Delivery", "card_delivery", "card delivery", "-card", "card-"]
)
def test_load_outline_non_slug_id_raises(tmp_path: Path, bad_id: str) -> None:
    path = tmp_path / "outline.yaml"
    path.write_text(f"""
    articles:
    - id: "{bad_id}"
      title: When will my new card arrive?
      intents: [card_arrival]
      sections: [Cards]
    """)
    with pytest.raises(ValueError, match="slug"):
        load_outline(path)


def test_load_outline_sections_not_a_list_raises(tmp_path: Path) -> None:
    path = tmp_path / "outline.yaml"
    path.write_text("""
    articles:
    - id: card-delivery-times
      title: When will my new card arrive?
      intents: [card_arrival]
      sections: Cards
    """)
    with pytest.raises(ValueError, match="card-delivery-times.*sections"):
        load_outline(path)
