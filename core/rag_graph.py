from typing import List, Literal, TypedDict
from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END

from core.llm import get_llm


class GraphState(TypedDict):
    question: str
    search_query: str
    documents: List[Document]
    relevant: str
    fallback_source: str
    retries: int
    answer: str


class GradeDocuments(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description="Are the retrieved documents relevant to answering the question? 'yes' or 'no'."
    )


class RouteQuery(BaseModel):
    source: Literal["wikipedia", "arxiv", "web"] = Field(
        description="Best external fallback source: 'wikipedia', 'arxiv', or 'web'."
    )
    clean_query: str = Field(
        description="Clean, concise search query without slashes or filler words."
    )


def _clean_search_query(query: str) -> str:
    return " ".join(query.replace("/", " ").replace("-", " ").split())


def build_rag_graph(vectorstore):
    """
    Build and compile the self-correcting RAG pipeline.
    Accepts a raw FAISS vectorstore (as passed by app.py).
    """
    llm = get_llm(temperature=0)
    grader_llm = get_llm(temperature=0, structured_schema=GradeDocuments)
    router_llm = get_llm(temperature=0, structured_schema=RouteQuery)

    # 1. Retrieve from local FAISS vectorstore
    def retrieve(state: GraphState):
        question = state["question"]
        if not vectorstore:
            docs = []
        elif hasattr(vectorstore, "similarity_search"):
            docs = vectorstore.similarity_search(question, k=4)
        else:
            docs = vectorstore.invoke(question)

        # Ignore the dummy placeholder document when no PDFs are uploaded
        docs = [
            d for d in docs
            if d.metadata.get("source_type") != "system"
        ]
        return {"documents": docs}

    # 2. Grade relevance
    def grade_documents(state: GraphState):
        question = state["question"]
        documents = state.get("documents", [])

        if not documents:
            return {"documents": [], "relevant": "no"}

        grade_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a strict relevance grader. Reply 'yes' if the document chunk "
                "contains useful facts to answer the question; otherwise reply 'no'.",
            ),
            ("human", "Question: {question}\n\nDocument Chunk:\n{document}"),
        ])
        grader_chain = grade_prompt | grader_llm

        filtered_docs = []
        for doc in documents:
            try:
                score = grader_chain.invoke({
                    "question": question,
                    "document": doc.page_content,
                })
                if score.binary_score == "yes":
                    filtered_docs.append(doc)
            except Exception:
                filtered_docs.append(doc)

        return {
            "documents": filtered_docs,
            "relevant": "yes" if filtered_docs else "no",
        }

    # 3. Route decision
    def decide_to_generate(state: GraphState) -> Literal["generate", "rewrite_and_fallback"]:
        if state.get("documents"):
            return "generate"
        return "rewrite_and_fallback"

    # 4. Fallback search (Wikipedia / arXiv / DuckDuckGo)
    def rewrite_and_fallback(state: GraphState):
        question = state["question"]

        route_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Pick the best external search source and write a clean query (no slashes '/'):\n"
                "- 'arxiv': AI/ML research papers, algorithms, or academic topics\n"
                "- 'wikipedia': well-known concepts, tools, definitions, or entities\n"
                "- 'web': tutorials, comparisons, recent updates, or practical guides",
            ),
            ("human", "Question: {question}"),
        ])

        try:
            decision = (route_prompt | router_llm).invoke({"question": question})
            source = decision.source
            clean_query = _clean_search_query(decision.clean_query)
        except Exception:
            source = "web"
            clean_query = _clean_search_query(question)

        docs: List[Document] = []

        try:
            if source == "wikipedia":
                wiki = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2500)
                content = wiki.run(clean_query)
                if content and content.strip():
                    docs.append(Document(
                        page_content=content,
                        metadata={"source": f"wikipedia: {clean_query}"},
                    ))
            elif source == "arxiv":
                arxiv = ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=2500)
                content = arxiv.run(clean_query)
                if content and content.strip():
                    docs.append(Document(
                        page_content=content,
                        metadata={"source": f"arxiv: {clean_query}"},
                    ))
        except Exception:
            pass

        if not docs:
            source = "web"
            try:
                ddg = DuckDuckGoSearchRun()
                content = ddg.run(clean_query)
                if content and content.strip():
                    docs.append(Document(
                        page_content=content,
                        metadata={"source": f"web: {clean_query}"},
                    ))
            except Exception:
                pass

        return {
            "documents": docs,
            "search_query": clean_query,
            "fallback_source": source,
            "retries": state.get("retries", 0) + 1,
        }

    # 5. Generate strictly grounded answer
    def generate(state: GraphState):
        question = state["question"]
        documents = state.get("documents", [])
        retries = state.get("retries", 0)

        if not documents:
            return {
                "answer": "I could not find relevant information in your PDFs, Wikipedia, arXiv, or web search."
            }

        formatted_chunks = []
        for doc in documents:
            src = doc.metadata.get("source", "source")
            tag = f"[local_pdf: {src}]" if retries == 0 else f"[{src}]"
            formatted_chunks.append(f"{tag}\n{doc.page_content}")

        context = "\n\n---\n\n".join(formatted_chunks)

        gen_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are the Career & Research Copilot AI assistant. "
                "Do not confuse yourself with candidates mentioned inside uploaded PDFs. "
                "Answer using ONLY the provided context and cite sources inline using the exact bracket tag provided "
                "(e.g., [local_pdf: filename.pdf], [wikipedia: ...], [arxiv: ...], [web: ...]). "
                "If the context does not contain the answer, say so clearly without guessing.",
            ),
            ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
        ])

        response = (gen_prompt | llm).invoke({
            "context": context,
            "question": question,
        })
        return {"answer": response.content}

    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_and_fallback", rewrite_and_fallback)
    workflow.add_node("generate", generate)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "generate": "generate",
            "rewrite_and_fallback": "rewrite_and_fallback",
        },
    )
    workflow.add_edge("rewrite_and_fallback", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()