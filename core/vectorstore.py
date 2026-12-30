from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def build_vectorstore(documents):
    """Build a local FAISS vector store from non-empty LangChain Documents."""
    non_empty_docs = [
        d for d in documents if d.page_content and d.page_content.strip()
    ]
    if not non_empty_docs:
        raise ValueError(
            "No extractable text found in the uploaded PDF(s). "
            "If this PDF is scanned or image-based, it needs OCR first."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(non_empty_docs)

    if not chunks:
        raise ValueError("PDF text could not be split into usable chunks.")

    return FAISS.from_documents(chunks, embeddings)