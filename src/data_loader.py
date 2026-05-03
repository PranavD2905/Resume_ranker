"""
data_loader.py — Load resumes and job descriptions into Langchain Documents.

Replaces the broken PDF-based loading from the original notebook with
robust CSV ingestion using pandas + Langchain Document abstractions.
"""

import pandas as pd
import logging
from typing import List, Optional
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ── Resume Loading ──────────────────────────────────────────────

def load_resumes(
    csv_path: str,
    max_rows: Optional[int] = None,
    category_filter: Optional[str] = None,
) -> List[Document]:
    """
    Load resumes from Resume.csv into Langchain Document objects.

    Args:
        csv_path: Path to Resume.csv.
        max_rows: If set, only load the first N rows (useful for testing).
        category_filter: If set, only load resumes matching this category.

    Returns:
        List of Langchain Documents with resume text as page_content
        and metadata containing id and category.
    """
    logger.info(f"Reading resumes from '{csv_path}'...")
    df = pd.read_csv(csv_path, nrows=max_rows)

    # Clean: drop rows with missing resume text
    before = len(df)
    df = df.dropna(subset=["Resume_str"])
    dropped = before - len(df)
    if dropped:
        logger.warning(f"Dropped {dropped} rows with empty Resume_str.")

    # Optional category filter
    if category_filter:
        df = df[df["Category"].str.lower() == category_filter.lower()]
        logger.info(f"Filtered to category '{category_filter}': {len(df)} resumes.")

    documents = []
    for idx, row in df.iterrows():
        doc = Document(
            page_content=row["Resume_str"].strip(),
            metadata={
                "id": str(row.get("ID", idx)),
                "category": str(row.get("Category", "Unknown")),
            },
        )
        documents.append(doc)

    logger.info(f"Loaded {len(documents)} resume documents.")
    return documents


# ── Job Loading ─────────────────────────────────────────────────

def load_jobs(csv_path: str) -> pd.DataFrame:
    """
    Load job descriptions from job_dataset.csv.

    Returns:
        DataFrame with columns: JobID, Title, ExperienceLevel,
        YearsOfExperience, Skills, Responsibilities, Keywords.
    """
    logger.info(f"Reading jobs from '{csv_path}'...")
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["Title"])
    logger.info(f"Loaded {len(df)} job descriptions.")
    return df


def get_job_titles(jobs_df: pd.DataFrame) -> List[str]:
    """Return a deduplicated, sorted list of job titles."""
    titles = jobs_df["Title"].dropna().unique().tolist()
    return sorted(titles)


def job_to_query(job_row: pd.Series) -> str:
    """
    Convert a single job row into a rich text query string
    for similarity search against the resume vector store.
    """
    parts = [
        f"Job Title: {job_row.get('Title', 'N/A')}",
        f"Experience Level: {job_row.get('ExperienceLevel', 'N/A')}",
        f"Years of Experience: {job_row.get('YearsOfExperience', 'N/A')}",
        f"Required Skills: {job_row.get('Skills', 'N/A')}",
        f"Responsibilities: {job_row.get('Responsibilities', 'N/A')}",
        f"Keywords: {job_row.get('Keywords', 'N/A')}",
    ]
    return "\n".join(parts)
