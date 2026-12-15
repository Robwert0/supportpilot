from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from supportpilot.helpcentre.articles import Article


@dataclass(frozen=True)
class Retriever:
    store: FAISS

    def search(self, query: str, k: int) -> list[str]:
        docs = self.store.similarity_search(query, k)
        return [doc.metadata["id"] for doc in docs]


def build_retriever(articles: list[Article], embeddings: Embeddings) -> Retriever:
    documents = []
    for article in articles:
        doc = Document(
            page_content=f"{article.title}\n\n{article.body}",
            metadata={"id": article.id},
        )
        documents.append(doc)
    store = FAISS.from_documents(documents, embeddings)
    return Retriever(store)
