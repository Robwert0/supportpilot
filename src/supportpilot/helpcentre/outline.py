import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

SLUG = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


@dataclass(frozen=True)
class ArticleSpec:
    id: str
    title: str
    intents: list[str]
    sections: list[str]


def load_outline(path: Path) -> list[ArticleSpec]:
    articles: list[ArticleSpec] = []
    with open(path, encoding="utf-8") as f:
        data_loaded = yaml.safe_load(f)
        for article in data_loaded["articles"]:
            missing = sorted({"id", "title", "intents", "sections"} - article.keys())
            if missing:
                raise ValueError(f"article {article.get('id', '?')} is missing {missing}")
            for key in ("intents", "sections"):
                values = article[key]
                if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                    raise ValueError(f"article {article['id']}: {key} must be a list of names")
            if not isinstance(article["id"], str) or not SLUG.fullmatch(article["id"]):
                raise ValueError(f"article id {article['id']!r} is not a lowercase slug")
            if any(spec.id == article["id"] for spec in articles):
                raise ValueError(f"duplicate article id {article['id']}")
            articles.append(
                ArticleSpec(
                    id=article["id"],
                    title=article["title"],
                    intents=article["intents"],
                    sections=article["sections"],
                )
            )
    return articles


def gold_articles_by_intent(specs: Sequence[ArticleSpec]) -> dict[str, set[str]]:
    articles_by_intent = defaultdict(set)
    for spec in specs:
        for intent in spec.intents:
            articles_by_intent[intent].add(spec.id)
    return dict(articles_by_intent)
