from core.llm import fast_llm, smart_llm
from core.loaders import load_arxiv_documents, load_wikipedia_documents
from core.vectorstore import build_vectorstore

print("1. Testing Groq (20B)...")
print("Groq:", fast_llm.invoke("Reply with: Groq OK").content)

print("\n2. Testing Gemini...")
print("Gemini:", smart_llm.invoke("Reply with: Gemini OK").content)

print("\n3. Testing Wikipedia + arXiv loaders...")
wiki_docs = load_wikipedia_documents("Retrieval-augmented generation", max_docs=1)
arxiv_docs = load_arxiv_documents("retrieval augmented generation", max_docs=1)
print(f"Loaded {len(wiki_docs)} Wikipedia doc(s) and {len(arxiv_docs)} arXiv doc(s).")

all_docs = wiki_docs + arxiv_docs
if all_docs:
    print("\n4. Building local FAISS index...")
    vs = build_vectorstore(all_docs)
    hits = vs.similarity_search("What is RAG?", k=2)
    for i, h in enumerate(hits, 1):
        print(f"Hit {i} [{h.metadata.get('source_type')}]: {h.metadata.get('source')}")