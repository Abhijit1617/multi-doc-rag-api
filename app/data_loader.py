import logging
from pathlib import Path
from typing import Any, List

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv", ".docx"}


def load_single_file(file_path: str) -> List[Any]:
    """Load a single supported document into LangChain Document objects."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
    elif ext == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
    elif ext == ".csv":
        loader = CSVLoader(str(path), encoding="utf-8")
    elif ext == ".docx":
        loader = Docx2txtLoader(str(path))

    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = path.name
    logger.info("Loaded %d document section(s) from %s", len(docs), path.name)
    return docs


def load_all_documents(data_dir: str) -> List[Any]:
    """Load all supported documents recursively from a directory."""
    data_path = Path(data_dir).resolve()
    if not data_path.exists():
        logger.warning("Data directory does not exist: %s", data_path)
        return []

    documents: List[Any] = []
    for file_path in sorted(data_path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                documents.extend(load_single_file(str(file_path)))
            except Exception as exc:
                logger.error("Failed to load %s: %s", file_path.name, exc)

    logger.info("Total loaded document sections: %d", len(documents))
    return documents
