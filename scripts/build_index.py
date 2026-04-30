from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

try:
    from scripts.load_folder import DEFAULT_EXTENSIONS, load_text_documents, split_documents
except ModuleNotFoundError:
    from load_folder import DEFAULT_EXTENSIONS, load_text_documents, split_documents


DEFAULT_OLLAMA_BASE_URL = os.environ.get(
    "LOCUSMIND_OLLAMA_BASE_URL",
    "http://localhost:11434",
)
DEFAULT_EMBEDDING_MODEL = os.environ.get(
    "LOCUSMIND_EMBEDDING_MODEL",
    "nomic-embed-text",
)
DEFAULT_DB_DIR = Path(os.environ.get("LOCUSMIND_DB_DIR", "db/chroma_storage"))
DEFAULT_COLLECTION_NAME = os.environ.get(
    "LOCUSMIND_COLLECTION_NAME",
    "locusmind_docs",
)


def check_ollama_api(base_url: str, model_name: str, timeout_sec: float = 3.0) -> None:
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urlopen(tags_url, timeout=timeout_sec) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, TimeoutError, URLError) as exc:
        raise RuntimeError(
            f"Ollama API is not reachable: {tags_url}. "
            "Start Ollama first, then retry."
        ) from exc

    models = payload.get("models", [])
    model_names = {model.get("name", "") for model in models}
    model_roots = {name.split(":", 1)[0] for name in model_names}

    if model_name not in model_names and model_name not in model_roots:
        raise RuntimeError(
            f"Ollama model is not installed: {model_name}. "
            f"Run: ollama pull {model_name}"
        )


def build_chunk_id(document: Document, chunk_index: int) -> str:
    source = str(document.metadata.get("source", "unknown"))
    digest_source = f"{source}\n{chunk_index}\n{document.page_content}"
    digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()
    return f"locusmind-{digest}"


def attach_chunk_metadata(chunks: list[Document]) -> tuple[list[Document], list[str]]:
    indexed_chunks: list[Document] = []
    ids: list[str] = []

    for index, chunk in enumerate(chunks):
        chunk_id = build_chunk_id(chunk, index)
        chunk.metadata = {
            **chunk.metadata,
            "chunk_index": index,
            "content_sha256": hashlib.sha256(
                chunk.page_content.encode("utf-8")
            ).hexdigest(),
        }
        indexed_chunks.append(chunk)
        ids.append(chunk_id)

    return indexed_chunks, ids


def existing_ids(vector_store: Chroma, ids: list[str], batch_size: int = 500) -> set[str]:
    if not ids:
        return set()

    found: set[str] = set()

    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        result = vector_store.get(ids=batch)
        found.update(result.get("ids", []))

    return found


def build_index(
    source_folder: Path,
    db_dir: Path,
    collection_name: str,
    embedding_model: str,
    ollama_base_url: str,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    check_ollama_api(ollama_base_url, embedding_model)

    documents = load_text_documents(source_folder, DEFAULT_EXTENSIONS)
    chunks = split_documents(documents, chunk_size, chunk_overlap)
    chunks, ids = attach_chunk_metadata(chunks)

    embeddings = OllamaEmbeddings(
        model=embedding_model,
        base_url=ollama_base_url,
    )
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(db_dir),
    )

    registered_ids = existing_ids(vector_store, ids)
    new_documents: list[Document] = []
    new_ids: list[str] = []

    for chunk, chunk_id in zip(chunks, ids, strict=True):
        if chunk_id in registered_ids:
            continue
        new_documents.append(chunk)
        new_ids.append(chunk_id)

    if new_documents:
        vector_store.add_documents(documents=new_documents, ids=new_ids)

    print(f"LocusMind source files: {len(documents)}")
    print(f"LocusMind chunks: {len(chunks)}")
    print(f"LocusMind added chunks: {len(new_documents)}")
    print(f"LocusMind skipped existing chunks: {len(chunks) - len(new_documents)}")
    print(f"LocusMind Chroma directory: {db_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LocusMind Chroma index.")
    parser.add_argument("folder", type=Path, help="Folder containing .txt/.md files")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--ollama-base-url", default=DEFAULT_OLLAMA_BASE_URL)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    args = parser.parse_args()

    build_index(
        source_folder=args.folder,
        db_dir=args.db_dir,
        collection_name=args.collection,
        embedding_model=args.embedding_model,
        ollama_base_url=args.ollama_base_url,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )


if __name__ == "__main__":
    main()
