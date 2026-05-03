"""
embeddings.py — HuggingFace Embeddings + FAISS Vector Store management.

Wraps sentence-transformers and FAISS behind Langchain's standard
interfaces so the rest of the app never touches raw numpy arrays.
"""

import os
import logging
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def get_embeddings(model_name: str = "all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """
    Initialize the HuggingFace embedding model.

    Uses cosine similarity by default (normalize_embeddings=True),
    matching the original notebook's L2-normalization step.
    """
    logger.info(f"Loading embedding model: {model_name}")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_faiss_index(
    documents: List[Document],
    embeddings: HuggingFaceEmbeddings,
    save_path: str = "faiss_index",
    batch_size: int = 500,
) -> FAISS:
    """
    Build a FAISS index from a list of Documents and persist to disk.

    Processes documents in batches to manage memory for large datasets
    like the 60K-row Resume.csv.

    Args:
        documents: List of Langchain Documents to embed.
        embeddings: The embedding model to use.
        save_path: Directory to save the serialized FAISS index.
        batch_size: Number of documents to embed per batch.

    Returns:
        The constructed FAISS vector store.
    """
    if not documents:
        raise ValueError("No documents provided for indexing.")

    total = len(documents)
    logger.info(f"Building FAISS index for {total} documents (batch_size={batch_size})...")

    # Initialize with the first batch
    first_batch = documents[:batch_size]
    vectorstore = FAISS.from_documents(first_batch, embeddings)
    logger.info(f"  ✓ Batch 1/{(total - 1) // batch_size + 1} — {min(batch_size, total)}/{total} docs indexed")

    # Process remaining batches
    remaining = documents[batch_size:]
    for i in range(0, len(remaining), batch_size):
        batch = remaining[i : i + batch_size]
        vectorstore.add_documents(batch)
        indexed_so_far = batch_size + i + len(batch)
        batch_num = (i // batch_size) + 2
        total_batches = (total - 1) // batch_size + 1
        logger.info(f"  ✓ Batch {batch_num}/{total_batches} — {indexed_so_far}/{total} docs indexed")

    # Save to disk
    vectorstore.save_local(save_path)
    logger.info(f"FAISS index saved to '{save_path}/'")
    return vectorstore


def load_faiss_index(
    save_path: str,
    embeddings: HuggingFaceEmbeddings,
) -> FAISS:
    """
    Load a previously saved FAISS index from disk.

    Raises FileNotFoundError with instructions if the index doesn't exist.
    """
    if not os.path.exists(save_path):
        raise FileNotFoundError(
            f"\n╔══════════════════════════════════════════════════════╗\n"
            f"║  FAISS index not found at '{save_path}/'             \n"
            f"╠══════════════════════════════════════════════════════╣\n"
            f"║  Run the embedding script first:                     \n"
            f"║    python embed_resumes.py                           \n"
            f"║                                                      \n"
            f"║  For a quick test with 100 resumes:                  \n"
            f"║    python embed_resumes.py --max-rows 100            \n"
            f"╚══════════════════════════════════════════════════════╝"
        )

    logger.info(f"Loading FAISS index from '{save_path}'...")
    vectorstore = FAISS.load_local(
        save_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    logger.info(f"FAISS index loaded ({vectorstore.index.ntotal} vectors).")
    return vectorstore
