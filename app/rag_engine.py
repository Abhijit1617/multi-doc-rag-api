import logging
from typing import Any, Dict, List

from langchain_groq import ChatGroq

from app.config import settings
from app.data_loader import load_all_documents, load_single_file
from app.vectorstore import FaissVectorStore

logger = logging.getLogger(__name__)


class RAGEngine:
    """Coordinates document ingestion, FAISS retrieval, and Groq LLM generation."""

    def __init__(self):
        self.vectorstore = FaissVectorStore(
            persist_dir=settings.VECTORSTORE_DIR,
            embedding_model=settings.EMBEDDING_MODEL,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

        if not self.vectorstore.load():
            docs = load_all_documents(settings.DATA_DIR)
            if docs:
                self.vectorstore.add_documents(docs)

        self.llm = None
        if settings.GROQ_API_KEY:
            self.llm = ChatGroq(
                groq_api_key=settings.GROQ_API_KEY,
                model_name=settings.LLM_MODEL,
                temperature=0.2,
            )
            logger.info("Groq LLM initialized: %s", settings.LLM_MODEL)
        else:
            logger.warning("GROQ_API_KEY not set. /ask will return an error until configured.")

    def ingest_file(self, file_path: str) -> int:
        docs = load_single_file(file_path)
        return self.vectorstore.add_documents(docs)

    def ask(self, query: str, top_k: int = 4) -> Dict[str, Any]:
        if self.llm is None:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in your .env file."
            )

        results = self.vectorstore.query(query, top_k=top_k)
        if not results:
            return {
                "query": query,
                "answer": "No indexed documents found. Upload a document first via POST /upload.",
                "sources": [],
            }

        context_blocks: List[str] = []
        sources: List[Dict[str, Any]] = []
        for r in results:
            meta = r["metadata"]
            text = meta.get("text", "")
            source = meta.get("source", "unknown")
            page = meta.get("page")
            context_blocks.append(f"[Source: {source}]\n{text}")
            sources.append(
                {
                    "source": source,
                    "page": page,
                    "score": round(r["distance"], 4),
                    "snippet": text[:250] + ("..." if len(text) > 250 else ""),
                }
            )

        context = "\n\n---\n\n".join(context_blocks)
        prompt = (
            "You are a helpful document question-answering assistant. "
            "Answer the user's question strictly using the provided context. "
            "If the answer is not in the context, clearly say so.\n\n"
            f"Question: {query}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )

        response = self.llm.invoke(prompt)
        return {
            "query": query,
            "answer": response.content,
            "sources": sources,
        }
