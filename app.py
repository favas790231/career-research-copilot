import os
import tempfile
import streamlit as st
from langchain_core.documents import Document

from core.loaders import load_pdf_documents
from core.vectorstore import build_vectorstore
from core.rag_graph import build_rag_graph
from core.ats_matcher import analyze_resume_against_jd

st.set_page_config(
    page_title="Career & Research Copilot",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Career & Research Copilot")
st.caption("Self-Correcting RAG (Local PDF + Wikipedia + arXiv + Web Search) & ATS Resume Matcher — Powered by Groq")

# Session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "rag_graph" not in st.session_state:
    st.session_state.rag_graph = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ats_result" not in st.session_state:
    st.session_state.ats_result = None


def _ensure_graph():
    """Ensure a FAISS index and LangGraph instance exist even without uploaded PDFs."""
    if st.session_state.rag_graph is None:
        if st.session_state.vectorstore is None:
            st.session_state.vectorstore = build_vectorstore([
                Document(
                    page_content="No local PDFs uploaded yet. Use external sources to answer.",
                    metadata={"source_type": "system", "source": "empty_index"},
                )
            ])
        st.session_state.rag_graph = build_rag_graph(st.session_state.vectorstore)


def _save_temp_pdf(uploaded_file) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name


tab_rag, tab_ats = st.tabs(["📚 Research Copilot (RAG)", "📄 ATS Resume Matcher"])

# ──────────────────────────────────────────
# TAB 1: SELF-CORRECTING RAG
# ──────────────────────────────────────────
with tab_rag:
    with st.sidebar:
        st.header("Knowledge Base")
        uploaded_pdfs = st.file_uploader(
            "Upload PDFs (optional — falls back to Wikipedia, arXiv & Web Search automatically)",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("Build / Update Index", use_container_width=True):
            if uploaded_pdfs:
                all_docs = []
                with st.spinner("Loading and indexing PDFs locally..."):
                    for pdf in uploaded_pdfs:
                        tmp_path = _save_temp_pdf(pdf)
                        try:
                            docs = load_pdf_documents(tmp_path, doc_type="research")
                            for d in docs:
                                d.metadata["source"] = pdf.name
                            all_docs.extend(docs)
                        finally:
                            os.remove(tmp_path)

                    try:
                        st.session_state.vectorstore = build_vectorstore(all_docs)
                        st.session_state.rag_graph = build_rag_graph(st.session_state.vectorstore)
                        st.success(f"Indexed {len(all_docs)} page(s) from {len(uploaded_pdfs)} PDF(s)!")
                    except ValueError as e:
                        st.error(str(e))
            else:
                st.warning("Upload at least one PDF, or just ask a question directly to use Wikipedia, arXiv & Web Search.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    question = st.chat_input("Ask about your PDFs, a general concept, or an AI/ML paper...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        _ensure_graph()
        with st.chat_message("assistant"):
            with st.spinner("Thinking (Local FAISS → Groq Grader → Wikipedia/arXiv/Web Search → Groq Answer)..."):
                result = st.session_state.rag_graph.invoke({
                    "question": question,
                    "search_query": "",
                    "documents": [],
                    "relevant": "",
                    "fallback_source": "",
                    "retries": 0,
                    "answer": "",
                })
            answer = result["answer"]
            if result["retries"] > 0:
                meta = f"Fallback triggered: `{result['fallback_source']}` | Query: `{result['search_query']}`"
            else:
                meta = "Answered directly from local PDFs."

            st.markdown(answer)
            st.caption(meta)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "meta": meta,
        })

# ──────────────────────────────────────────
# TAB 2: ATS RESUME MATCHER
# ──────────────────────────────────────────
with tab_ats:
    col1, col2 = st.columns(2)
    with col1:
        resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"], key="resume_pdf")
        resume_text_input = st.text_area("Or paste resume text", height=220)
    with col2:
        jd_text = st.text_area("Paste Job Description", height=300)

    if st.button("Analyze Match", type="primary", use_container_width=True):
        final_resume = resume_text_input.strip()
        if resume_file is not None:
            tmp_path = _save_temp_pdf(resume_file)
            try:
                docs = load_pdf_documents(tmp_path, doc_type="resume")
                final_resume = "\n".join(d.page_content for d in docs)
            finally:
                os.remove(tmp_path)

        if not final_resume or not jd_text.strip():
            st.warning("Provide both a resume and a job description.")
        else:
            with st.spinner("Analyzing resume against job description with Groq..."):
                st.session_state.ats_result = analyze_resume_against_jd(final_resume, jd_text)

    if st.session_state.ats_result:
        ats = st.session_state.ats_result
        st.divider()
        st.metric("ATS Match Score", f"{ats.match_score}/100")
        st.progress(ats.match_score / 100)
        st.write(ats.summary)

        m_col, miss_col = st.columns(2)
        with m_col:
            st.subheader("✅ Matched Skills")
            for s in ats.matched_skills:
                st.markdown(f"- {s}")
        with miss_col:
            st.subheader("⚠️ Missing Skills")
            for s in ats.missing_skills:
                st.markdown(f"- {s}")

        st.subheader("💡 Improvement Tips")
        for tip in ats.improvement_tips:
            st.markdown(f"- {tip}")

        if ats.missing_skills:
            if st.button("Explain Missing Skills (via RAG Copilot)"):
                _ensure_graph()
                for skill in ats.missing_skills[:3]:
                    with st.spinner(f"Fetching overview for {skill}..."):
                        res = st.session_state.rag_graph.invoke({
                            "question": f"{skill}",
                            "search_query": "",
                            "documents": [],
                            "relevant": "",
                            "fallback_source": "",
                            "retries": 0,
                            "answer": "",
                        })
                    st.info(f"**{skill}**\n\n{res['answer']}")