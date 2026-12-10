import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidf

from supportpilot.features.tfidf import TfidfVectorizer, tokenize

CORPUS = ["My card was declined", "card not working", "Where is my new card?", "top up failed"]


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    tokens = tokenize("Where is my NEW card?!")
    assert tokens == ["where", "is", "my", "new", "card"]


def test_matches_scikit_learn() -> None:
    ours = TfidfVectorizer().fit(CORPUS).transform(CORPUS)
    sk = SkTfidf(token_pattern=r"[a-z0-9']+", lowercase=True).fit_transform(CORPUS).toarray()
    np.testing.assert_allclose(ours, sk, rtol=1e-5)


def test_unknown_words_are_ignored() -> None:
    vec = TfidfVectorizer().fit(CORPUS)
    with_unknown = vec.transform(["card zzzz"])
    known_only = vec.transform(["card"])
    np.testing.assert_allclose(with_unknown, known_only, rtol=1e-5)


def test_empty_and_punctuation_only_give_zero_rows() -> None:
    vec = TfidfVectorizer().fit(CORPUS)
    unknown = vec.transform(["", "????", "🙂"])
    assert unknown.shape == (3, len(vec.vocabulary))
    assert not unknown.any()


def test_rows_are_unit_length() -> None:
    vec = TfidfVectorizer().fit(CORPUS).transform(CORPUS)
    norms = np.linalg.norm(vec, axis=1)
    np.testing.assert_allclose(norms, 1.0, rtol=1e-6)


def test_max_features_keeps_most_frequent_terms() -> None:
    vec = TfidfVectorizer(max_features=2).fit(CORPUS)
    assert vec.vocabulary == {"card": 0, "my": 1}
