"""
evaluator.py — LLM-based candidate evaluation with structured output.

Uses Langchain Expression Language (LCEL) and Pydantic to force
the Gemini LLM to return validated, structured JSON evaluations.
This replaces the fragile regex-based JSON parsing in the original notebook.
"""

import logging
from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)


# ── Pydantic Schema for Structured Output ───────────────────────

class CandidateEvaluation(BaseModel):
    """Schema enforced on every LLM evaluation response."""

    relevance_score: float = Field(
        ...,
        ge=0,
        le=10,
        description="How relevant the resume is to the job description (0-10)",
    )
    skill_match_score: float = Field(
        ...,
        ge=0,
        le=10,
        description="How well the candidate's skills match the job requirements (0-10)",
    )
    experience_score: float = Field(
        ...,
        ge=0,
        le=10,
        description="How well the candidate's experience level aligns (0-10)",
    )
    strengths: List[str] = Field(
        ...,
        description="3-5 specific strengths of this candidate for the role",
    )
    weaknesses: List[str] = Field(
        ...,
        description="2-4 gaps or weaknesses for this role",
    )
    summary: str = Field(
        ...,
        description="A 2-3 sentence overall assessment of the candidate",
    )

    @property
    def overall_score(self) -> float:
        """Weighted overall score (skill match weighted highest)."""
        return round(
            self.relevance_score * 0.3
            + self.skill_match_score * 0.4
            + self.experience_score * 0.3,
            2,
        )


# ── Prompt Template ─────────────────────────────────────────────

EVALUATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert HR recruiter and talent acquisition specialist. "
            "Your job is to evaluate a candidate's resume against a job description. "
            "Be specific, fair, and data-driven in your assessment. "
            "Reference exact skills and experiences from the resume.",
        ),
        (
            "human",
            "## Job Description\n"
            "{job_description}\n\n"
            "---\n\n"
            "## Candidate Resume\n"
            "{resume_text}\n\n"
            "---\n\n"
            "Evaluate this candidate for the above job. "
            "Provide numerical scores (0-10) for relevance, skill match, and "
            "experience alignment. List specific strengths and weaknesses.",
        ),
    ]
)


# ── LLM Initialization ─────────────────────────────────────────

def get_llm(
    api_key: str,
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.3,
) -> ChatGroq:
    """Initialize the Groq LLM via langchain-groq."""
    return ChatGroq(
        model=model,
        api_key=api_key,
        temperature=temperature,
    )


# ── Single Candidate Evaluation (LCEL Chain) ───────────────────

def evaluate_candidate(
    llm: ChatGroq,
    job_description: str,
    resume_text: str,
) -> CandidateEvaluation:
    """
    Evaluate one candidate using an LCEL pipeline with structured output.

    Pipeline:  prompt → LLM.with_structured_output(Pydantic) → validated result
    """
    structured_llm = llm.with_structured_output(CandidateEvaluation)
    chain = EVALUATION_PROMPT | structured_llm

    result = chain.invoke(
        {
            "job_description": job_description,
            "resume_text": resume_text,
        }
    )
    return result


# ── Batch Evaluation & Ranking ──────────────────────────────────

def evaluate_candidates(
    llm: ChatGroq,
    job_description: str,
    retrieved_docs: List[Document],
    progress_callback=None,
) -> List[dict]:
    """
    Evaluate a list of retrieved resume Documents and return ranked results.

    Args:
        llm: The configured Groq LLM.
        job_description: The full job description text.
        retrieved_docs: Documents returned by the retriever.
        progress_callback: Optional callable(current, total) for UI progress.

    Returns:
        List of result dicts sorted by overall_score descending.
    """
    results = []
    total = len(retrieved_docs)

    for i, doc in enumerate(retrieved_docs):
        if progress_callback:
            progress_callback(i, total)

        try:
            evaluation = evaluate_candidate(llm, job_description, doc.page_content)
            results.append(
                {
                    "rank": 0,  # set after sorting
                    "resume_id": doc.metadata.get("id", f"doc_{i}"),
                    "category": doc.metadata.get("category", "Unknown"),
                    "overall_score": evaluation.overall_score,
                    "relevance_score": evaluation.relevance_score,
                    "skill_match_score": evaluation.skill_match_score,
                    "experience_score": evaluation.experience_score,
                    "strengths": evaluation.strengths,
                    "weaknesses": evaluation.weaknesses,
                    "summary": evaluation.summary,
                    "resume_snippet": doc.page_content[:500] + "...",
                }
            )
        except Exception as e:
            logger.warning(f"Failed to evaluate candidate {i + 1}/{total}: {e}")
            continue

    if progress_callback:
        progress_callback(total, total)

    # Rank by overall score
    results.sort(key=lambda x: x["overall_score"], reverse=True)
    for rank, r in enumerate(results, start=1):
        r["rank"] = rank

    logger.info(f"Evaluated {len(results)}/{total} candidates successfully.")
    return results
