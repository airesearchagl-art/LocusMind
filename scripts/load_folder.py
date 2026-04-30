from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_EXTENSIONS = (".txt", ".md")


def iter_text_paths(folder: Path, extensions: tuple[str, ...]) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    return [
        path
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.suffix.lower() in extensions
    ]


def load_text_documents(
    folder: Path,
    extensions: tuple[str, ...],
    on_file: Callable[[Path, int, int], None] | None = None,
) -> list[Document]:
    paths = iter_text_paths(folder, extensions)
    documents: list[Document] = []
    total = len(paths)

    for index, path in enumerate(paths, start=1):
        if on_file:
            on_file(path, index, total)
        loader = TextLoader(
            path,
            encoding="utf-8",
            autodetect_encoding=True,
        )
        documents.extend(loader.load())

    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load local text files for LocusMind.")
    parser.add_argument("folder", type=Path, help="Folder containing .txt/.md files")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    args = parser.parse_args()

    documents = load_text_documents(args.folder, DEFAULT_EXTENSIONS)
    chunks = split_documents(documents, args.chunk_size, args.chunk_overlap)

    print(f"LocusMind loaded files: {len(documents)}")
    print(f"LocusMind generated chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks[:3], start=1):
        source = chunk.metadata.get("source", "unknown")
        preview = chunk.page_content.replace("\n", " ")[:160]
        print(f"\n--- chunk {index} ---")
        print(f"source: {source}")
        print(preview)


if __name__ == "__main__":
    main()
