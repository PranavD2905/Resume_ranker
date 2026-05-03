"""
app.py — Resume Ranker AI: Streamlit Web Interface
====================================================

A premium, interactive dashboard for AI-powered resume ranking.
Matches candidates from Resume.csv against job descriptions from
job_dataset.csv using RAG retrieval + Groq LLM evaluation.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import os
import logging

from src.config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    FAISS_INDEX_PATH,
    JOB_CSV_PATH,
    RESUME_CSV_PATH,
    TOP_K_RESULTS,
)
from src.data_loader import load_jobs, load_resumes, get_job_titles, job_to_query
from src.embeddings import get_embeddings, load_faiss_index
from src.retrieval import (
    create_hybrid_retriever,
    create_mmr_retriever,
    create_multi_query_retriever,
    create_compression_retriever,
)
from src.evaluator import get_llm, evaluate_candidates

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Page Configuration ──────────────────────────────────────────

st.set_page_config(
    page_title="Resume Ranker AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Premium CSS Styling ────────────────────────────────────────

st.markdown(
    """
<style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown label,
    section[data-testid="stSidebar"] .stMarkdown span {
        color: #e0e0ff;
    }

    /* ── Header gradient ── */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        font-size: 1.05rem;
        margin: 0.5rem 0 0 0;
        font-weight: 300;
    }

    /* ── Candidate cards ── */
    .candidate-card {
        background: linear-gradient(135deg, #1e1e2f 0%, #2a2a4a 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 1.8rem;
        margin-bottom: 1.2rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .candidate-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(102, 126, 234, 0.2);
    }
    .candidate-rank {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 4px 14px;
        border-radius: 20px;
        margin-bottom: 0.8rem;
    }
    .score-badge {
        display: inline-block;
        background: rgba(102, 126, 234, 0.15);
        border: 1px solid rgba(102, 126, 234, 0.3);
        color: #a5b4fc;
        font-weight: 600;
        font-size: 1.3rem;
        padding: 6px 16px;
        border-radius: 12px;
    }
    .score-label {
        font-size: 0.75rem;
        color: rgba(255,255,255,0.5);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 2px;
    }
    .strength-tag {
        display: inline-block;
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.3);
        color: #86efac;
        padding: 3px 10px;
        border-radius: 8px;
        font-size: 0.8rem;
        margin: 2px 4px 2px 0;
    }
    .weakness-tag {
        display: inline-block;
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.3);
        color: #fca5a5;
        padding: 3px 10px;
        border-radius: 8px;
        font-size: 0.8rem;
        margin: 2px 4px 2px 0;
    }

    /* ── Stats row ── */
    .stat-box {
        background: linear-gradient(135deg, #1e1e2f, #2a2a4a);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1.4rem;
        text-align: center;
    }
    .stat-box h2 {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .stat-box p {
        color: rgba(255,255,255,0.5);
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 0.3rem 0 0 0;
    }

    /* ── Retrieval strategy selector ── */
    div[data-testid="stRadio"] > label {
        font-weight: 600;
    }

    /* ── Hide default streamlit branding ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)


# ── Cached Resource Loaders ────────────────────────────────────

@st.cache_resource(show_spinner="Loading embedding model...")
def cached_embeddings():
    return get_embeddings(EMBEDDING_MODEL)


@st.cache_resource(show_spinner="Loading FAISS index from disk...")
def cached_vectorstore(_embeddings):
    return load_faiss_index(FAISS_INDEX_PATH, _embeddings)


@st.cache_data(show_spinner="Loading job database...")
def cached_jobs():
    return load_jobs(JOB_CSV_PATH)


@st.cache_data(show_spinner="Loading resume documents for hybrid search...")
def cached_resume_docs(max_rows=5000):
    """Load a subset of resume docs into memory for BM25."""
    return load_resumes(RESUME_CSV_PATH, max_rows=max_rows)


# ── Helper Functions ────────────────────────────────────────────

def score_color(score: float) -> str:
    """Return a gradient color based on the score."""
    if score >= 8:
        return "#22c55e"
    elif score >= 6:
        return "#667eea"
    elif score >= 4:
        return "#f59e0b"
    else:
        return "#ef4444"


def render_candidate_card(result: dict):
    """Render a single candidate result as a premium card."""
    color = score_color(result["overall_score"])

    strengths_html = "".join(
        f'<span class="strength-tag">✓ {s}</span>' for s in result["strengths"]
    )
    weaknesses_html = "".join(
        f'<span class="weakness-tag">✗ {w}</span>' for w in result["weaknesses"]
    )

    st.markdown(
        f"""
        <div class="candidate-card">
            <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                <div>
                    <span class="candidate-rank">#{result['rank']}</span>
                    <span style="color: rgba(255,255,255,0.5); font-size: 0.85rem; margin-left: 8px;">
                        ID: {result['resume_id']} · {result['category']}
                    </span>
                </div>
                <div class="score-badge" style="border-color: {color}40; color: {color};">
                    {result['overall_score']}/10
                </div>
            </div>

            <p style="color: rgba(255,255,255,0.8); margin: 0.8rem 0; font-size: 0.95rem; line-height: 1.5;">
                {result['summary']}
            </p>

            <div style="display: flex; gap: 1.5rem; margin: 1rem 0;">
                <div>
                    <div class="score-label">Relevance</div>
                    <span style="color: {score_color(result['relevance_score'])}; font-weight: 600;">
                        {result['relevance_score']}/10
                    </span>
                </div>
                <div>
                    <div class="score-label">Skill Match</div>
                    <span style="color: {score_color(result['skill_match_score'])}; font-weight: 600;">
                        {result['skill_match_score']}/10
                    </span>
                </div>
                <div>
                    <div class="score-label">Experience</div>
                    <span style="color: {score_color(result['experience_score'])}; font-weight: 600;">
                        {result['experience_score']}/10
                    </span>
                </div>
            </div>

            <div style="margin-top: 0.8rem;">
                <div class="score-label" style="margin-bottom: 4px;">Strengths</div>
                {strengths_html}
            </div>
            <div style="margin-top: 0.6rem;">
                <div class="score-label" style="margin-bottom: 4px;">Weaknesses</div>
                {weaknesses_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ═══════════════════════════════════════════════════════════════

def main():
    # ── Header ──────────────────────────────────────────────────
    st.markdown(
        """
        <div class="main-header">
            <h1>🎯 Resume Ranker AI</h1>
            <p>Intelligent candidate screening powered by RAG retrieval &amp; Groq LLM evaluation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar Configuration ───────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")

        # API Key — from .env OR manual input
        env_key = os.getenv("GROQ_API_KEY", "")
        has_env_key = bool(env_key) and env_key != "your_groq_api_key_here"

        if has_env_key:
            st.success("✓ API key loaded from `.env`")
            api_key = env_key
        else:
            api_key = st.text_input(
                "Groq API Key",
                type="password",
                placeholder="Paste your Groq API key",
                help="Get one at https://console.groq.com/keys",
            )

        st.divider()

        # Retrieval strategy
        st.markdown("### 🔍 RAG Strategy")
        strategy = st.radio(
            "Retrieval Algorithm",
            options=[
                "Hybrid (BM25 + FAISS-MMR)",
                "MMR Only",
                "Multi-Query",
                "Multi-Query + Compression",
            ],
            index=0,
            help=(
                "**Hybrid**: Best overall — combines keyword + semantic search.\n\n"
                "**MMR**: Fast, diverse semantic results.\n\n"
                "**Multi-Query**: LLM expands your query for broader coverage.\n\n"
                "**Multi-Query + Compression**: Most accurate but slowest."
            ),
        )

        st.divider()

        # Number of results
        top_k = st.slider(
            "Candidates to retrieve",
            min_value=3,
            max_value=25,
            value=TOP_K_RESULTS,
            help="More candidates = better coverage but slower LLM evaluation.",
        )

        st.divider()
        st.markdown(
            "<p style='color: rgba(255,255,255,0.3); font-size: 0.75rem; text-align: center;'>"
            "Resume Ranker AI v1.0<br/>Powered by Langchain + Groq</p>",
            unsafe_allow_html=True,
        )

    # ── Preflight Checks ────────────────────────────────────────
    if not api_key:
        st.info("👈 Enter your Groq API key in the sidebar to get started.")
        return

    if not os.path.exists(FAISS_INDEX_PATH):
        st.error(
            "⚠️ **FAISS index not found.** Run the embedding script first:\n\n"
            "```bash\n"
            "python embed_resumes.py            # all resumes\n"
            "python embed_resumes.py --max-rows 200  # quick test\n"
            "```"
        )
        return

    # ── Load Resources ──────────────────────────────────────────
    try:
        embeddings = cached_embeddings()
        vectorstore = cached_vectorstore(embeddings)
        jobs_df = cached_jobs()
    except Exception as e:
        st.error(f"Failed to load resources: {e}")
        return

    # ── Stats Bar ───────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f'<div class="stat-box"><h2>{vectorstore.index.ntotal:,}</h2>'
            f'<p>Indexed Resumes</p></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="stat-box"><h2>{len(jobs_df):,}</h2>'
            f'<p>Job Profiles</p></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="stat-box"><h2>{EMBEDDING_MODEL.split("/")[-1]}</h2>'
            f'<p>Embedding Model</p></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="stat-box"><h2>{strategy.split("(")[0].strip()}</h2>'
            f'<p>RAG Strategy</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    # ── Job Selection ───────────────────────────────────────────
    st.markdown("### 📋 Select a Job Profile")

    titles = get_job_titles(jobs_df)
    selected_title = st.selectbox(
        "Job Title",
        options=titles,
        index=0,
        label_visibility="collapsed",
    )

    # Get all rows for this title and let user pick a specific posting
    matching_jobs = jobs_df[jobs_df["Title"] == selected_title]

    if len(matching_jobs) > 1:
        job_options = {
            f"{row['JobID']} — {row.get('ExperienceLevel', 'N/A')} ({row.get('YearsOfExperience', 'N/A')} yrs)": idx
            for idx, row in matching_jobs.iterrows()
        }
        selected_key = st.selectbox("Specific Posting", options=list(job_options.keys()))
        job_row = matching_jobs.loc[job_options[selected_key]]
    else:
        job_row = matching_jobs.iloc[0]

    # Show the job description
    with st.expander("📄 View Full Job Description", expanded=False):
        job_query = job_to_query(job_row)
        st.code(job_query, language=None)

    # ── Rank Button ─────────────────────────────────────────────
    st.markdown("<br/>", unsafe_allow_html=True)

    if st.button("🚀 Find & Rank Candidates", type="primary", use_container_width=True):
        job_query = job_to_query(job_row)
        llm = get_llm(api_key, model=LLM_MODEL)

        # ── Step 1: Retrieve ────────────────────────────────────
        with st.status("🔍 Retrieving candidates...", expanded=True) as status:
            try:
                if strategy == "Hybrid (BM25 + FAISS-MMR)":
                    st.write("Loading resume documents for BM25...")
                    docs_for_bm25 = cached_resume_docs()
                    st.write("Building hybrid retriever (BM25 + FAISS-MMR)...")
                    retriever = create_hybrid_retriever(
                        vectorstore, docs_for_bm25, k=top_k
                    )
                    retrieved = retriever.invoke(job_query)

                elif strategy == "MMR Only":
                    st.write("Running MMR retrieval...")
                    retriever = create_mmr_retriever(vectorstore, k=top_k)
                    retrieved = retriever.invoke(job_query)

                elif strategy == "Multi-Query":
                    st.write("Generating query variations with LLM...")
                    retriever = create_multi_query_retriever(
                        vectorstore, llm, k=top_k
                    )
                    retrieved = retriever.invoke(job_query)

                elif strategy == "Multi-Query + Compression":
                    st.write("Generating query variations...")
                    mq_retriever = create_multi_query_retriever(
                        vectorstore, llm, k=top_k
                    )
                    st.write("Applying contextual compression...")
                    retriever = create_compression_retriever(mq_retriever, llm)
                    retrieved = retriever.invoke(job_query)

                # Deduplicate by content
                seen = set()
                unique_docs = []
                for doc in retrieved:
                    content_hash = hash(doc.page_content[:200])
                    if content_hash not in seen:
                        seen.add(content_hash)
                        unique_docs.append(doc)
                retrieved = unique_docs[:top_k]

                status.update(
                    label=f"✅ Retrieved {len(retrieved)} candidates",
                    state="complete",
                )
            except Exception as e:
                status.update(label=f"❌ Retrieval failed: {e}", state="error")
                st.error(f"Retrieval error: {e}")
                return

        if not retrieved:
            st.warning("No candidates found. Try a different job or RAG strategy.")
            return

        # ── Step 2: Evaluate with LLM ──────────────────────────
        st.markdown("### 🤖 Evaluating Candidates with Groq...")
        progress_bar = st.progress(0, text="Starting evaluation...")

        def update_progress(current, total):
            pct = current / total if total > 0 else 0
            progress_bar.progress(pct, text=f"Evaluating candidate {current}/{total}...")

        results = evaluate_candidates(
            llm=llm,
            job_description=job_query,
            retrieved_docs=retrieved,
            progress_callback=update_progress,
        )

        progress_bar.progress(1.0, text="✅ Evaluation complete!")

        if not results:
            st.warning("No candidates could be evaluated. Check LLM API key.")
            return

        # ── Step 3: Display Results ─────────────────────────────
        st.markdown(f"### 🏆 Top {len(results)} Candidates")

        # Summary metrics
        avg_score = sum(r["overall_score"] for r in results) / len(results)
        best = results[0]

        mcol1, mcol2, mcol3 = st.columns(3)
        with mcol1:
            st.metric("Best Score", f"{best['overall_score']}/10")
        with mcol2:
            st.metric("Avg Score", f"{avg_score:.1f}/10")
        with mcol3:
            st.metric("Evaluated", f"{len(results)} candidates")

        st.markdown("<br/>", unsafe_allow_html=True)

        # Render each candidate card
        for result in results:
            render_candidate_card(result)

        # ── Export to CSV ───────────────────────────────────────
        st.markdown("<br/>", unsafe_allow_html=True)
        export_data = []
        for r in results:
            export_data.append({
                "Rank": r["rank"],
                "Resume ID": r["resume_id"],
                "Category": r["category"],
                "Overall Score": r["overall_score"],
                "Relevance": r["relevance_score"],
                "Skill Match": r["skill_match_score"],
                "Experience": r["experience_score"],
                "Summary": r["summary"],
                "Strengths": "; ".join(r["strengths"]),
                "Weaknesses": "; ".join(r["weaknesses"]),
            })
        export_df = pd.DataFrame(export_data)

        st.download_button(
            label="📥 Export Results as CSV",
            data=export_df.to_csv(index=False),
            file_name=f"ranking_{selected_title.replace(' ', '_').lower()}.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
