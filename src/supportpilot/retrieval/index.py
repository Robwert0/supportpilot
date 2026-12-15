from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from supportpilot import config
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


def load_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu",
            "model_kwargs": {
                "dtype": "float32",
            },
        },
        encode_kwargs={"normalize_embeddings": True},
    )
