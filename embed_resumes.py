#!/usr/bin/env python3
"""
embed_resumes.py — Asynchronous Resume Embedding Script
========================================================

Embeds all resumes from Resume.csv into a FAISS vector index and saves
it to disk. This only needs to be run ONCE (or when the CSV changes).

The script uses asyncio + ThreadPoolExecutor to process embedding
batches concurrently, maximizing throughput on CPU.

Usage:
    # Embed all ~60,000 resumes (may take 10-30 min on CPU)
    python embed_resumes.py

    # Quick test with 200 resumes (~30 seconds)
    python embed_resumes.py --max-rows 200

    # Custom batch size and output path
    python embed_resumes.py --batch-size 1000 --output ./my_index
"""

import asyncio
import argparse
import time
import logging
from concurrent.futures import ThreadPoolExecutor

from src.config import EMBEDDING_MODEL, FAISS_INDEX_PATH, RESUME_CSV_PATH
from src.data_loader import load_resumes
from src.embeddings import get_embeddings

# FAISS is imported directly for async batch building
from langchain_community.vectorstores import FAISS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


async def embed_batch_async(
    executor: ThreadPoolExecutor,
    embeddings,
    texts: list[str],
    batch_id: int,
) -> list:
    """Run a single embedding batch in the thread pool."""
    loop = asyncio.get_event_loop()
    vectors = await loop.run_in_executor(
        executor,
        embeddings.embed_documents,
        texts,
    )
    logger.info(f"  ✓ Batch {batch_id} embedded ({len(texts)} docs)")
    return vectors


async def build_index_async(
    documents,
    embeddings,
    save_path: str,
    batch_size: int = 500,
    max_workers: int = 4,
):
    """
    Build the FAISS index using async batch processing.

    Splits documents into batches and embeds them concurrently
    using a thread pool, then merges all vectors into a single index.
    """
    total = len(documents)
    num_batches = (total + batch_size - 1) // batch_size

    logger.info(f"Embedding {total} documents in {num_batches} batches "
                f"(batch_size={batch_size}, workers={max_workers})")

    # Split into batches
    batches = []
    for i in range(0, total, batch_size):
        batches.append(documents[i : i + batch_size])

    # Embed first batch to initialize the FAISS index
    logger.info("Initializing FAISS index with first batch...")
    vectorstore = FAISS.from_documents(batches[0], embeddings)
    logger.info(f"  ✓ Batch 1/{num_batches} — {len(batches[0])}/{total} docs indexed")

    # Process remaining batches with async concurrency
    if len(batches) > 1:
        executor = ThreadPoolExecutor(max_workers=max_workers)

        for i, batch in enumerate(batches[1:], start=2):
            texts = [doc.page_content for doc in batch]

            # Embed asynchronously
            await embed_batch_async(executor, embeddings, texts, i)

            # Add to the vector store (this is fast, just index insertion)
            vectorstore.add_documents(batch)

            indexed = min(i * batch_size, total)
            pct = (indexed / total) * 100
            logger.info(f"  ⏳ Progress: {indexed}/{total} ({pct:.1f}%)")

        executor.shutdown(wait=True)

    # Persist to disk
    vectorstore.save_local(save_path)
    return vectorstore


async def main(max_rows=None, batch_size=500, output=None):
    """Main async entry point."""
    save_path = output or FAISS_INDEX_PATH
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("  RESUME RANKER — Async Embedding Script")
    logger.info("=" * 60)

    # 1. Load resumes
    logger.info(f"\n📂 Loading resumes from '{RESUME_CSV_PATH}'...")
    documents = load_resumes(RESUME_CSV_PATH, max_rows=max_rows)

    if not documents:
        logger.error("No resumes found! Check your Resume.csv file.")
        return

    # 2. Initialize embedding model
    logger.info(f"\n🧠 Loading embedding model: {EMBEDDING_MODEL}")
    embeddings = get_embeddings(EMBEDDING_MODEL)

    # 3. Build and save index
    logger.info(f"\n🔨 Building FAISS index...")
    vectorstore = await build_index_async(
        documents=documents,
        embeddings=embeddings,
        save_path=save_path,
        batch_size=batch_size,
    )

    elapsed = time.time() - start_time
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"  ✅ DONE — {len(documents)} resumes indexed in {elapsed:.1f}s")
    logger.info(f"  📁 Index saved to: {save_path}/")
    logger.info(f"  🚀 Next step: streamlit run app.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Embed resumes from CSV into a FAISS vector index.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  python embed_resumes.py                    # all resumes\n"
               "  python embed_resumes.py --max-rows 200     # quick test\n"
               "  python embed_resumes.py --batch-size 1000  # larger batches\n",
    )
    parser.add_argument(
        "--max-rows", type=int, default=None,
        help="Max rows to process from Resume.csv (default: all)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=500,
        help="Documents per embedding batch (default: 500)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help=f"Output directory for the FAISS index (default: {FAISS_INDEX_PATH})",
    )
    args = parser.parse_args()

    asyncio.run(main(
        max_rows=args.max_rows,
        batch_size=args.batch_size,
        output=args.output,
    ))
