# 🧠 Career & Research Copilot

An end-to-end **Self-Correcting Agentic RAG** and **ATS Resume Matcher** built with **LangGraph**, **FAISS**, **Groq**, and **Streamlit**.

Upload your own PDFs (including scanned documents via automatic OCR fallback), ask research or career questions with strict inline citations, or compare your resume against a job description to generate structured skill-gap feedback—and send missing skills straight into the RAG assistant to learn them.

---

## ✨ Features

### 1. Self-Correcting RAG Copilot (`Research Copilot (RAG)`)
* **Local Knowledge Base with OCR Fallback:** Indexes uploaded PDFs into a local **FAISS** vector store using `PyPDFLoader`. If a PDF is scanned or image-based with no extractable text, it automatically falls back to **Poppler + Tesseract OCR** (`pdf2image` + `pytesseract`).
* **LangGraph Relevance Grading:** A fast LLM grader checks whether the retrieved local PDF chunks actually answer the question before generating.
* **Intelligent External Fallback:** When local PDFs aren't enough, the graph rewrites the query and routes it automatically:
  * **Wikipedia** for general concepts, definitions, and algorithms.
  * **arXiv** for academic and AI/ML research papers.
  * **DuckDuckGo (`ddgs`) Safety Net** when Wikipedia/arXiv return empty or irrelevant results for niche tools (e.g., `MLflow`).
* **Anti-Hallucination & Inline Citations:** Enforces strict prompt rules so every claim cites its source inline using `[local_pdf: ...]`, `[wikipedia: ...]`, `[arxiv: ...]`, or `[web: ...]`.

### 2. ATS Resume Matcher (`ATS Resume Matcher`)
* Compares an uploaded **Resume PDF** against a pasted **Job Description**.
* Uses **Pydantic + JSON Mode** (`openai/gpt-oss-20b` via Groq) for reliable structured output: match score, matched skills, missing skills, and actionable improvement tips.
* Includes a one-click **Explain Missing Skills (via RAG Copilot)** flow that sends identified skill gaps straight into the RAG pipeline for instant upskilling.

---

## 🛠️ Tech Stack

* **UI:** Streamlit
* **Orchestration:** LangGraph, LangChain (`langchain-core`, `langchain-community`, `langchain-groq`)
* **LLM Inference:** Groq (`openai/gpt-oss-20b`)
* **Vector Store & Embeddings:** FAISS (`faiss-cpu`), Hugging Face (`sentence-transformers`)
* **External Retrieval:** Wikipedia (`wikipedia`), arXiv (`arxiv`), DuckDuckGo (`ddgs`)
* **PDF & OCR:** `pypdf`, `pdf2image`, `pytesseract`, `pillow`, Poppler, Tesseract OCR
* **Structured Output & Config:** Pydantic, `python-dotenv`

---

## 📁 Project Structure

```text
career_research_copilot/
├── app.py                # Streamlit UI (Research Copilot + ATS Matcher tabs)
├── core/
│   ├── ats_matcher.py    # Pydantic + JSON mode ATS resume analysis
│   ├── llms.py           # Centralized Groq LLM configuration
│   ├── loaders.py        # PyPDFLoader + automatic OCR fallback (Poppler/Tesseract)
│   ├── rag_graph.py      # LangGraph self-correcting RAG workflow & web fallback
│   └── vectorstore.py    # FAISS vector store builder
├── requirements.txt      # Python dependencies
├── .env                  # API keys (ignored by Git)
└── README.md