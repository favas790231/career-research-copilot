from typing import Literal, TypedDict
from ddgs import DDGS
from langchain_community.retrievers import ArxivRetriever, WikipediaRetriever
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from core.llm import fast_llm, smart_llm


class GraphState(TypedDict):
    question: str
    search_query: str
    documents: list[Document]
    relevant: str
    fallback_source: str
    retries: int
    answer: str


def _fetch_web_search(query: str, max_results: int = 3) -> list[Document]:
    """Keyless metasearch fallback via ddgs for niche tools missing from Wikipedia."""
    docs: list[Document] = []
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results, backend="auto")
            for r in results or []:
                title = r.get("title", "Web Result")
                body = r.get("body", "")
                if body:
                    docs.append(
                        Document(
                            page_content=f"{title}\n{body}",
                            metadata={
                                "source_type": "web",
                                "source": title,
                                "href": r.get("href", ""),
                            },
                        )
                    )
    except Exception:
        pass
    return docs


def _format_docs(docs: list[Document]) -> str:
    formatted = []
    for d in docs:
        source_type = d.metadata.get("source_type", "unknown")
        source = d.metadata.get("source") or d.metadata.get("title") or "unknown"
        formatted.append(f"[{source_type}: {source}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


def build_rag_graph(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    wiki_retriever = WikipediaRetriever(top_k_results=2, doc_content_chars_max=2000)
    arxiv_retriever = ArxivRetriever(load_max_docs=2, get_full_documents=False)

    def retrieve_local(state: GraphState):
        docs = retriever.invoke(state["question"])
        return {"documents": docs}

    def grade_documents(state: GraphState):
        docs = state["documents"]
        if not docs:
            return {"relevant": "no"}

        # Skip grading if the only document is the empty-index placeholder
        if all(d.metadata.get("source_type") == "system" for d in docs):
            return {"relevant": "no"}

        context = _format_docs(docs)
        prompt = f"""You are a strict relevance grader.
Does the retrieved context below contain enough useful information to directly answer the user's question?
Reply with ONLY "yes" or "no".

Question: {state['question']}

Context:
{context}
"""
        verdict = fast_llm.invoke(prompt).content.strip().lower()
        return {"relevant": "yes" if verdict.startswith("yes") else "no"}

    def route_after_grade(state: GraphState) -> Literal["generate", "rewrite_and_route"]:
        if state["relevant"] == "yes":
            return "generate"
        return "rewrite_and_route"

    def rewrite_and_route(state: GraphState):
        prompt = f"""You are a search query optimizer and source router.
Given the user's question:
1. Choose the best external source:
   - "arxiv" ONLY if the user asks for academic/research papers, recent studies, or specific AI/ML papers.
   - "wikipedia" for general concepts, definitions, algorithms, or tools.
2. Write a short, clean search query (2 to 6 keywords).

Respond in EXACTLY this format (two lines, nothing else):
SOURCE: wikipedia
QUERY: clean keywords here

Question: {state['question']}
"""
        raw = fast_llm.invoke(prompt).content.strip()
        source = "wikipedia"
        query = state["question"]

        for line in raw.splitlines():
            upper = line.upper()
            if upper.startswith("SOURCE:"):
                val = line.split(":", 1)[1].strip().lower()
                if val in ("arxiv", "wikipedia"):
                    source = val
            elif upper.startswith("QUERY:"):
                query = line.split(":", 1)[1].strip()

        return {
            "fallback_source": source,
            "search_query": query,
            "retries": state.get("retries", 0) + 1,
        }

    def fallback_retrieve(state: GraphState):
        source = state["fallback_source"]
        query = state["search_query"] or state["question"]
        external_docs: list[Document] = []

        if source == "arxiv":
            try:
                raw_docs = arxiv_retriever.invoke(query)
                for d in raw_docs:
                    title = d.metadata.get("Title", "arXiv paper")
                    d.metadata["source_type"] = "arxiv"
                    d.metadata["source"] = title
                    external_docs.append(d)
            except Exception:
                pass
        else:
            try:
                raw_docs = wiki_retriever.invoke(query)
                for d in raw_docs:
                    title = d.metadata.get("title", "Wikipedia")
                    d.metadata["source_type"] = "wikipedia"
                    d.metadata["source"] = title
                    external_docs.append(d)
            except Exception:
                pass

        # Check if Wikipedia/arXiv actually returned docs containing key terms from the question
        key_terms = [t.lower().strip("?.,!") for t in state["question"].split() if len(t) > 3]
        retrieved_text = " ".join(d.page_content.lower() for d in external_docs)
        has_relevant_external = bool(external_docs) and (
            not key_terms or any(term in retrieved_text for term in key_terms)
        )

        # Safety net: if Wikipedia/arXiv returned nothing OR missed the topic, query DuckDuckGo
        used_source = source
        if not has_relevant_external:
            web_docs = _fetch_web_search(query, max_results=3)
            if web_docs:
                external_docs = web_docs
                used_source = "web"

        # Keep real local PDF docs alongside external docs for blended answers
        local_docs = [
            d for d in state.get("documents", [])
            if d.metadata.get("source_type") == "local_pdf"
        ]
        return {
            "documents": local_docs + external_docs,
            "fallback_source": used_source,
        }

    def generate(state: GraphState):
        context = _format_docs(state["documents"])
        if not context.strip():
            return {
                "answer": "I could not find relevant information in your PDFs, Wikipedia, arXiv, or web search."
            }

        prompt = f"""You are a precise, anti-hallucination research assistant.
Answer the user's question using ONLY the provided context below.
Rules:
- Cite sources inline using the exact bracket tag from the context, e.g. [local_pdf: filename.pdf], [wikipedia: Title], [arxiv: Paper Title], or [web: Page Title].
- If the provided context does not contain information to answer the question, reply honestly that the provided context does not contain that information. Do NOT make up facts.

Question: {state['question']}

Context:
{context}
"""
        answer = smart_llm.invoke(prompt).content.strip()
        return {"answer": answer}

    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve_local", retrieve_local)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_and_route", rewrite_and_route)
    workflow.add_node("fallback_retrieve", fallback_retrieve)
    workflow.add_node("generate", generate)

    workflow.add_edge(START, "retrieve_local")
    workflow.add_edge("retrieve_local", "grade_documents")
    workflow.add_conditional_edges("grade_documents", route_after_grade)
    workflow.add_edge("rewrite_and_route", "fallback_retrieve")
    workflow.add_edge("fallback_retrieve", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()