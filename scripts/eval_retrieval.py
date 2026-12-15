import time

from supportpilot import config
from supportpilot.data.banking77 import load_banking77, stratified_split
from supportpilot.eval.report import RETRIEVAL_KEYS, write_results
from supportpilot.eval.retrieval import mean_reciprocal_rank, recall_at_k
from supportpilot.helpcentre.articles import articles_sha256, load_articles
from supportpilot.helpcentre.outline import gold_articles_by_intent, load_outline
from supportpilot.retrieval.index import build_retriever, load_embeddings

K_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def main() -> None:
    start = time.perf_counter()
    _, val = stratified_split(load_banking77("train"), config.VAL_FRACTION, config.SEED)

    gold_by_intent = gold_articles_by_intent(load_outline(config.OUTLINE_PATH))
    articles = load_articles(config.ARTICLES_DIR)

    retriever = build_retriever(articles, load_embeddings())
    ranked: list[list[str]] = []
    gold: list[set[str]] = []
    intents: list[str] = []
    for message, label in zip(val.texts, val.labels):
        ranked.append(retriever.search(message, max(K_VALUES)))
        gold.append(gold_by_intent[val.label_names[label]])
        intents.append(val.label_names[label])

    recall = {str(k): recall_at_k(ranked, gold, k) for k in K_VALUES}
    mrr = mean_reciprocal_rank(ranked, gold)
    recall_at_1_by_intent = {
        intent: recall_at_k(
            [r for r, i in zip(ranked, intents) if i == intent],
            [g for g, i in zip(gold, intents) if i == intent],
            1,
        )
        for intent in sorted(set(intents))
    }

    record = {
        "embedding_model": config.EMBEDDING_MODEL,
        "n_articles": len(articles),
        "n_queries": len(ranked),
        "k_values": K_VALUES,
        "recall": recall,
        "mrr": mrr,
        "recall_at_1_by_intent": recall_at_1_by_intent,
        "articles_sha256": articles_sha256(config.ARTICLES_DIR),
        "seed": config.SEED,
        "seconds": time.perf_counter() - start,
    }

    write_results(config.RESULTS_DIR / "retrieval.json", record, RETRIEVAL_KEYS)

    print(f"queries: {len(ranked)}, articles: {len(articles)}")
    for k, value in recall.items():
        print(f"recall@{k}: {value:.3f}")
    print(f"MRR@{max(K_VALUES)}: {mrr:.3f}")
    print("weakest intents (recall@1):")
    for intent, value in sorted(recall_at_1_by_intent.items(), key=lambda item: item[1])[:10]:
        print(f"  {value:.2f}  {intent}")


if __name__ == "__main__":
    main()
