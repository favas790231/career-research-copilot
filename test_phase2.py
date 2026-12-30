from langchain_core.documents import Document
from core.vectorstore import build_vectorstore
from core.rag_graph import build_rag_graph
from core.ats_matcher import analyze_resume_against_jd

# 1. Test self-correcting RAG (starts with an unrelated local doc so fallback triggers!)
dummy_vs = build_vectorstore([
    Document(
        page_content="Internal note: office coffee machine is on the 3rd floor.",
        metadata={"source_type": "local_pdf", "source": "office_notes.pdf"},
    )
])
app = build_rag_graph(dummy_vs)

print("1. Testing LangGraph Self-Correcting RAG...")
result = app.invoke({
    "question": "What is Retrieval-Augmented Generation?",
    "search_query": "",
    "documents": [],
    "relevant": "",
    "fallback_source": "",
    "retries": 0,
    "answer": "",
})
print("Fallback used:", result["fallback_source"], "| Search query:", result["search_query"])
print("Answer:\n", result["answer"])

# 2. Test ATS Matcher
print("\n2. Testing ATS Matcher...")
ats = analyze_resume_against_jd(
    resume_text="Skills: Python, SQL, Pandas, PyTorch, LangChain, RAG, Streamlit. Built CiteVault hybrid RAG app.",
    job_description="Looking for an AI/ML Engineer with Python, PyTorch, FastAPI, Docker, RAG, and SQL.",
)
print(f"Score: {ats.match_score}/100")
print("Matched:", ats.matched_skills)
print("Missing:", ats.missing_skills)