<div align="center">
  <h1>🎯 Resume Ranker AI</h1>
  <p><em>Intelligent candidate screening powered by RAG retrieval & Groq LLM evaluation.</em></p>
</div>

---

## 📖 Project Overview

**Resume Ranker AI** is an advanced, production-ready RAG (Retrieval-Augmented Generation) application designed to modernize the talent acquisition pipeline. By ingesting massive datasets of raw candidate resumes, the system semantically maps and matches candidate skills, experiences, and qualifications against specific job descriptions. 

It replaces manual, biased screening with a highly precise, AI-driven evaluation process that returns structured scorecards—highlighting exact candidate strengths and weaknesses within seconds.

---

## ✨ Key Features

- **Advanced RAG Retrieval Algorithms**: 
  - **Hybrid Search**: Combines BM25 (exact keyword match for technical skills) with FAISS (semantic similarity).
  - **MMR (Maximal Marginal Relevance)**: Ensures diversity in candidate retrieval to prevent returning near-identical profiles.
  - **Multi-Query Expansion**: Uses the LLM to auto-generate multiple search queries for broader intent coverage.
  - **Contextual Compression**: Strips irrelevant background noise from resumes before evaluation to reduce LLM hallucination and token costs.
- **Structured AI Evaluation**: Utilizes LangChain's LCEL and Pydantic schemas to force strict, parsable JSON outputs from the LLM, eliminating regex parsing errors.
- **Asynchronous High-Speed Indexing**: Custom `asyncio` & `ThreadPoolExecutor` batch-embedding scripts capable of indexing thousands of documents locally.
- **Interactive UI Dashboard**: Premium, dark-mode Streamlit web application providing sortable candidate scorecards, metrics, and CSV export functionality.

---

## 🛠️ Tech Stack

**Frontend / UI**
- [Streamlit](https://streamlit.io/) (Python-based Web UI)
- Custom CSS / HTML / Markdown injections for premium styling

**Backend / Core Logic**
- [Python 3.10+](https://www.python.org/)
- [LangChain](https://www.langchain.com/) (RAG Pipelines, LCEL)
- [Pandas](https://pandas.pydata.org/) (Data Processing & Loading)

**Database / Vector Store**
- [FAISS](https://github.com/facebookresearch/faiss) (Local Vector Indexing)

**AI & Embeddings**
- [Groq API](https://groq.com/) (Llama 3.3 70B Versatile for high-speed evaluation)
- [HuggingFace](https://huggingface.co/) (`all-MiniLM-L6-v2` for localized sentence embeddings)

---

## 🚀 Getting Started

### Prerequisites
Before you begin, ensure you have the following installed:
- Python 3.10 or higher
- Git

### Step-by-Step Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR-USERNAME/resume-ranker.git
   cd resume-ranker
   ```

2. **Set up a Virtual Environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**
   Copy the example environment file and add your credentials:
   ```bash
   cp .env.example .env
   ```
   Open the `.env` file and replace the placeholder with your actual Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   # Optional configurations:
   # EMBEDDING_MODEL=all-MiniLM-L6-v2
   # LLM_MODEL=llama-3.3-70b-versatile
   # TOP_K_RESULTS=10
   ```

---

## 💻 Usage

### 1. Build the Vector Index
Before running the app, you need to embed the dataset into a FAISS index. Run the asynchronous embedding script:

```bash
# Embed all resumes (takes time depending on dataset size)
python embed_resumes.py

# For a quick test, limit the rows:
python embed_resumes.py --max-rows 100
```

### 2. Run the Development Server
Launch the interactive Streamlit dashboard:

```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## 🗂️ Project Structure

```text
resume_ranker/
├── .env.example            # Template for environment variables
├── .gitignore              # Ignored files and directories
├── app.py                  # Main Streamlit Web Application
├── embed_resumes.py        # Async batch script to generate FAISS vector index
├── requirements.txt        # Python dependencies
├── job_dataset.csv         # Database of available Job Descriptions
├── Resume.csv              # Database of raw Candidate Resumes
├── faiss_index/            # Generated Vector Store (Created dynamically)
└── src/                    # Core Application Logic
    ├── __init__.py
    ├── config.py           # Environment management
    ├── data_loader.py      # Pandas & LangChain Document loaders
    ├── embeddings.py       # HuggingFace & FAISS integration
    ├── evaluator.py        # LangChain LCEL & Pydantic structured output
    └── retrieval.py        # Advanced RAG optimization algorithms
```

---

## 📬 Contact

**Pranav**  
[LinkedIn](https://www.linkedin.com/in/pranav2905/) • [GitHub](https://github.com/pranavd2905)
