import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_huggingface import HuggingFaceEmbeddings

from supportpilot import config
from supportpilot.helpcentre.articles import Article
from supportpilot.retrieval.index import Retriever, build_retriever

ARTICLES = [
    Article(
        id="card-delivery-times",
        title="When will my new card arrive?",
        intents=["card_arrival"],
        body="Your card arrives in 3 to 5 working days.",
    ),
    Article(
        id="change-pin",
        title="How do I change my PIN?",
        intents=["change_pin"],
        body="You can change your PIN at any cash machine.",
    ),
    Article(
        id="transfer-times",
        title="How long do transfers take?",
        intents=["transfer_timing"],
        body="UK transfers usually arrive within 2 hours.",
    ),
]

ARTICLE_IDS = {article.id for article in ARTICLES}


def fake_retriever() -> Retriever:
    return build_retriever(ARTICLES, DeterministicFakeEmbedding(size=16))


@pytest.mark.parametrize("k", [1, 2, 3])
def test_search_returns_k_ids(k: int) -> None:
    assert len(fake_retriever().search("card", k)) == k


def test_search_with_k_above_article_count_returns_every_article() -> None:
    ids = fake_retriever().search("card", 10)
    assert set(ids) == ARTICLE_IDS
    assert len(ids) == len(ARTICLES)


def test_search_returns_unique_real_article_ids() -> None:
    ids = fake_retriever().search("card", 10)
    assert len(set(ids)) == len(ids)
    assert set(ids) <= ARTICLE_IDS


def test_empty_query_still_returns_ids() -> None:
    assert len(fake_retriever().search("", 2)) == 2


@pytest.mark.slow
@pytest.mark.network
def test_exact_title_query_returns_that_article_first() -> None:
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    retriever = build_retriever(ARTICLES, embeddings)
    for article in ARTICLES:
        assert retriever.search(article.title, 1) == [article.id]
