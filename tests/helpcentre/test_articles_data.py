from supportpilot.config import ARTICLES_DIR, OUTLINE_PATH
from supportpilot.helpcentre.articles import load_articles
from supportpilot.helpcentre.outline import load_outline


def test_every_outline_article_has_a_file_and_no_extras() -> None:
    outline_ids = {spec.id for spec in load_outline(OUTLINE_PATH)}
    article_ids = {article.id for article in load_articles(ARTICLES_DIR)}
    assert (outline_ids - article_ids, article_ids - outline_ids) == (set(), set())


def test_articles_match_their_outline_entry() -> None:
    specs = {spec.id: spec for spec in load_outline(OUTLINE_PATH)}
    mismatched = [
        article.id
        for article in load_articles(ARTICLES_DIR)
        if (article.title, article.intents) != (specs[article.id].title, specs[article.id].intents)
    ]
    assert mismatched == []
