from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.pdf_utils import finalize_embedding_metadata, load_documents_from_storage

from .metadata import add_access_metadata, annotate_documents


def split_policy_documents(documents):
    documents = annotate_documents(documents)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(documents)
    return add_access_metadata(chunks)


def load_policy_documents():
    return load_documents_from_storage()


def load_policy_chunks():
    documents, loaded_filenames, failed_filenames = load_policy_documents()
    chunks = split_policy_documents(documents)
    return finalize_embedding_metadata(chunks, loaded_filenames, failed_filenames)


@lru_cache(maxsize=1)
def get_policy_chunks():
    return tuple(load_policy_chunks())
