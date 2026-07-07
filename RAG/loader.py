from dataclasses import dataclass
from pathlib import Path

SUPPORTED_DOCUMENT_SUFFIXES = {".txt", ".md"}


@dataclass(frozen=True)
class Document:
    source: str
    type:str
    title:str
    id:str
    text: str


def iter_document_paths(
    directory: Path,
    suffixes: set[str] = SUPPORTED_DOCUMENT_SUFFIXES,
) -> list[Path]:
    if not directory.exists():
        raise RuntimeError(f"Document directory not found: {directory}")

    if not directory.is_dir():
        raise RuntimeError(f"Document path is not a directory: {directory}")

    return [
        path
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in suffixes
    ]


def load_documents(
    directory: Path,
    suffixes: set[str] = SUPPORTED_DOCUMENT_SUFFIXES,
) -> list[Document]:
    """Load text documents from a directory and all nested subdirectories."""
    documents: list[Document] = []

    for path in iter_document_paths(directory, suffixes):
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            metadata=path.stem.split('_')
            type=metadata[0]
            id=metadata[1]
            title=metadata[2]
            documents.append(Document(source=str(path),type=type,id=id,title=title,text=text))

    return documents
