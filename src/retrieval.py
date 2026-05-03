"""
retrieval.py — Advanced RAG optimization algorithms.

Implements four retrieval strategies that dramatically improve
result quality over naive top-k similarity search:

1. Hybrid Search       — BM25 (keyword) + FAISS (semantic) ensemble
2. MMR                 — Maximal Marginal Relevance for diversity
3. Multi-Query         — LLM-generated query expansions
4. Context Compression — Strip irrelevant content before LLM eval
"""

import logging
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)


# ── 1. Hybrid Search (BM25 + FAISS with MMR) ───────────────────

def create_hybrid_retriever(
    vectorstore: FAISS,
    documents: List[Document],
    k: int = 10,
    bm25_weight: float = 0.4,
    faiss_weight: float = 0.6,
) -> EnsembleRetriever:
    """
    Combine keyword-based BM25 retrieval with semantic FAISS retrieval.

    BM25 ensures exact skill/technology matches (e.g. "React", ".NET"),
    while FAISS captures semantic similarity for related concepts.
    The FAISS retriever uses MMR internally for result diversity.

    Args:
        vectorstore: The FAISS vector store.
        documents: Original documents (needed by BM25 for tokenization).
        k: Number of results per retriever.
        bm25_weight: Weight for BM25 results in the ensemble.
        faiss_weight: Weight for FAISS results in the ensemble.
    """
    # BM25: keyword / exact-match retrieval
    bm25_retriever = BM25Retriever.from_documents(documents, k=k)

    # FAISS with MMR: semantic retrieval + diversity
    faiss_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": k * 3,      # Fetch 3x candidates for MMR reranking
            "lambda_mult": 0.7,     # 0=max diversity, 1=max similarity
        },
    )

    ensemble = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[bm25_weight, faiss_weight],
    )
    logger.info(
        f"Hybrid retriever created (BM25 w={bm25_weight}, "
        f"FAISS-MMR w={faiss_weight}, k={k})"
    )
    return ensemble


# ── 2. Pure MMR Retriever ───────────────────────────────────────

def create_mmr_retriever(
    vectorstore: FAISS,
    k: int = 10,
    fetch_k: int = 30,
    lambda_mult: float = 0.7,
):
    """
    Maximal Marginal Relevance retriever.

    Returns results that are both similar to the query AND diverse
    among themselves — prevents returning 10 near-identical resumes.

    Args:
        lambda_mult: Trade-off between relevance (1.0) and diversity (0.0).
    """
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
            "lambda_mult": lambda_mult,
        },
    )
    logger.info(f"MMR retriever created (k={k}, λ={lambda_mult})")
    return retriever


# ── 3. Multi-Query Retriever ───────────────────────────────────

def create_multi_query_retriever(
    vectorstore: FAISS,
    llm: ChatGroq,
    k: int = 10,
) -> MultiQueryRetriever:
    """
    Use the LLM to generate multiple variations of the input query,
    then retrieve documents for each variation and merge results.

    This captures candidates that a single query phrasing might miss.
    For example, a job asking for "frontend development" also generates
    queries about "React", "UI engineering", etc.
    """
    base_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": k * 3, "lambda_mult": 0.7},
    )

    multi_query = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
    )
    logger.info("Multi-Query retriever created.")
    return multi_query


# ── 4. Contextual Compression Retriever ────────────────────────

def create_compression_retriever(
    base_retriever,
    llm: ChatGroq,
) -> ContextualCompressionRetriever:
    """
    Wrap any retriever with an LLM-based compressor that strips
    irrelevant content from each retrieved document.

    This reduces token usage and hallucination when the evaluation
    LLM receives only the relevant portions of each resume.
    """
    compressor = LLMChainExtractor.from_llm(llm)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )
    logger.info("Contextual Compression retriever created.")
    return compression_retriever
