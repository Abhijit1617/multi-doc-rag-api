import logging
import os
import pickle
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from app.embedding import EmbeddingPipeline

logger = logging.getLogger(__name__)


class FaissVectorStore:
    """Persistent FAISS L2 vector store with document metadata tracking."""

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, Any]] = []
        self.embedder = EmbeddingPipeline(
            model_name=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    @property
    def faiss_path(self) -> str:
        return os.path.join(self.persist_dir, "faiss.index")

    @property
    def meta_path(self) -> str:
        return os.path.join(self.persist_dir, "metadata.pkl")

    def exists_on_disk(self) -> bool:
        return os.path.exists(self.faiss_path) and os.path.exists(self.meta_path)

    def add_documents(self, documents: List[Any]) -> int:
        """Chunk, embed, and append documents to the FAISS index."""
        if not documents:
            return 0

        chunks = self.embedder.chunk_documents(documents)
        if not chunks:
            return 0

        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)
        metadatas = [
            {
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", "unknown"),
                "page": chunk.metadata.get("page"),
            }
            for chunk in chunks
        ]

        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)
        self.metadata.extend(metadatas)
        self.save()
        logger.info("Indexed %d new chunk(s). Total vectors: %d", len(chunks), self.index.ntotal)
        return len(chunks)

    def save(self) -> None:
        if self.index is None:
            return
        faiss.write_index(self.index, self.faiss_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self) -> bool:
        if not self.exists_on_disk():
            return False
        self.index = faiss.read_index(self.faiss_path)
        with open(self.meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        logger.info("Loaded FAISS index with %d vectors", self.index.ntotal)
        return True

    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.index is None or self.index.ntotal == 0:
            return []

        k = min(top_k, self.index.ntotal)
        query_emb = self.embedder.embed_query(query_text)
        distances, indices = self.index.search(query_emb, k)

        results: List[Dict[str, Any]] = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            results.append(
                {
                    "index": int(idx),
                    "distance": float(dist),
                    "metadata": self.metadata[int(idx)],
                }
            )
        return results

    def list_sources(self) -> List[str]:
        return sorted({m.get("source", "unknown") for m in self.metadata})

    def total_chunks(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0
