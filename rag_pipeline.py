# ─────────────────────────────────────────────
#  rag_pipeline.py  –  RAG Pipeline
# ─────────────────────────────────────────────
"""
Handles:
  • Loading & chunking documents (PDF / TXT)
  • Creating / loading a FAISS vector store
  • Exposing a retriever for the agent layer
"""

import os
from pathlib import Path
from typing import List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from utils import clean_text, logger

# ── Vector-store path ─────────────────────────
FAISS_INDEX_DIR = "faiss_index"


# ─────────────────────────────────────────────
#  Embedding factory  (Ollama → sentence-transformers fallback)
# ─────────────────────────────────────────────

def _get_embeddings():
    """
    Try Ollama embeddings first.
    Fall back to sentence-transformers if Ollama is unavailable.
    """
    try:
        from langchain_ollama import OllamaEmbeddings
        emb = OllamaEmbeddings(model="nomic-embed-text")
        # Quick smoke test
        emb.embed_query("test")
        logger.info("Using Ollama embeddings (nomic-embed-text).")
        return emb
    except Exception as e:
        logger.warning(f"Ollama embeddings unavailable ({e}). Falling back to sentence-transformers.")

    from langchain_community.embeddings import HuggingFaceEmbeddings
    emb = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )
    logger.info("Using HuggingFace sentence-transformers embeddings.")
    return emb


# ─────────────────────────────────────────────
#  Document loading
# ─────────────────────────────────────────────

def load_document(file_path: str) -> List[Document]:
    """Load a single PDF or TXT file and return raw LangChain Documents."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    docs = loader.load()
    # Clean page content
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
    logger.info(f"Loaded {len(docs)} pages from '{file_path}'.")
    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    """
    Split documents into overlapping chunks suitable for embedding.
    Chunk size and overlap are tuned for medical text.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info(f"Created {len(chunks)} chunks.")
    return chunks


# ─────────────────────────────────────────────
#  FAISS vector store
# ─────────────────────────────────────────────

class RAGPipeline:
    """
    Manages the FAISS index lifecycle and exposes a retriever.
    """

    def __init__(self):
        self.embeddings = _get_embeddings()
        self.vectorstore: Optional[FAISS] = None
        self._load_existing_index()

    # ── Index persistence ─────────────────────

    def _load_existing_index(self):
        if Path(FAISS_INDEX_DIR).exists():
            try:
                self.vectorstore = FAISS.load_local(
                    FAISS_INDEX_DIR,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
                logger.info("Loaded existing FAISS index from disk.")
            except Exception as e:
                logger.warning(f"Could not load FAISS index: {e}")

    def _save_index(self):
        if self.vectorstore:
            self.vectorstore.save_local(FAISS_INDEX_DIR)
            logger.info("FAISS index saved to disk.")

    # ── Public API ────────────────────────────

    def add_documents(self, file_path: str) -> int:
        """
        Process a file and add its chunks to the vector store.
        Returns the number of chunks added.
        """
        raw_docs = load_document(file_path)
        chunks = chunk_documents(raw_docs)

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)

        self._save_index()
        return len(chunks)

    def get_retriever(self, k: int = 4):
        """Return a LangChain retriever (top-k similar chunks)."""
        if self.vectorstore is None:
            return None
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    def has_documents(self) -> bool:
        return self.vectorstore is not None

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Direct similarity search, used by the retriever agent."""
        if self.vectorstore is None:
            return []
        return self.vectorstore.similarity_search(query, k=k)

    def clear_index(self):
        """Wipe the vector store (useful for testing)."""
        import shutil
        self.vectorstore = None
        if Path(FAISS_INDEX_DIR).exists():
            shutil.rmtree(FAISS_INDEX_DIR)
        logger.info("FAISS index cleared.")
