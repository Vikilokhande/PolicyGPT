import os

from fastapi import HTTPException
from langchain_chroma.vectorstores import _results_to_docs_and_scores


class BaseVectorStoreAdapter:
    backend_name = "base"

    def count(self) -> int:
        raise NotImplementedError

    def get(self, **kwargs):
        raise NotImplementedError

    def similarity_search_with_score(self, question: str, *, k: int, filter_payload=None):
        raise NotImplementedError

    def query_embeddings(self, query_embedding, *, k: int, filter_payload=None):
        raise NotImplementedError

    def add_documents(self, documents, *, ids):
        raise NotImplementedError

    def delete_document(self, document_id: str):
        raise NotImplementedError


class ChromaVectorStoreAdapter(BaseVectorStoreAdapter):
    backend_name = "chroma"

    def __init__(self, vector_db):
        self.vector_db = vector_db
        self.collection = getattr(vector_db, "_collection", None)

    def count(self) -> int:
        return int(self.collection.count())

    def get(self, **kwargs):
        return self.collection.get(**kwargs)

    def similarity_search_with_score(self, question: str, *, k: int, filter_payload=None):
        if filter_payload:
            return self.vector_db.similarity_search_with_score(question, k=k, filter=filter_payload)
        return self.vector_db.similarity_search_with_score(question, k=k)

    def query_embeddings(self, query_embedding, *, k: int, filter_payload=None):
        query_kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_payload:
            query_kwargs["where"] = filter_payload
        return _results_to_docs_and_scores(self.collection.query(**query_kwargs))

    def add_documents(self, documents, *, ids):
        return self.vector_db.add_documents(documents, ids=ids)

    def delete_document(self, document_id: str):
        return self.collection.delete(where={"document_id": str(document_id or "").strip()})


class OpenSearchVectorStoreAdapter(BaseVectorStoreAdapter):
    backend_name = "opensearch"

    def __init__(self, *_args, **_kwargs):
        raise HTTPException(
            status_code=503,
            detail="OpenSearch vector adapter is not configured for this environment.",
        )


def get_vector_store_adapter(vector_db=None):
    backend_name = str(os.getenv("VECTOR_BACKEND", "chroma")).strip().lower()
    if backend_name == "opensearch":
        return OpenSearchVectorStoreAdapter(vector_db)
    return ChromaVectorStoreAdapter(vector_db)
