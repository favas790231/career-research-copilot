from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def _ocr_pdf(file_path: str, doc_type: str) -> list[Document]:
    """Fallback OCR for scanned/image-based PDFs using pdf2image + pytesseract."""
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except ImportError as exc:
        raise ValueError(
            "This PDF has no extractable text. Install pdf2image and pytesseract "
            "(plus Poppler & Tesseract binaries) to enable OCR."
        ) from exc

    # Explicit Windows path for UB-Mannheim Tesseract installation
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    images = convert_from_path(file_path, dpi=200)
    ocr_docs = []
    for i, img in enumerate(images):
        text = pytesseract.image_to_string(img)
        if text.strip():
            ocr_docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_type": "local_pdf",
                        "doc_type": doc_type,
                        "page": i,
                    },
                )
            )
    return ocr_docs


def load_pdf_documents(file_path: str, doc_type: str = "research") -> list[Document]:
    """Load a PDF via PyPDFLoader, automatically falling back to OCR if empty."""
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    has_text = any(d.page_content and d.page_content.strip() for d in docs)
    if has_text:
        for d in docs:
            d.metadata["source_type"] = "local_pdf"
            d.metadata["doc_type"] = doc_type
        return docs

    # Empty text layer -> try OCR fallback
    return _ocr_pdf(file_path, doc_type=doc_type)