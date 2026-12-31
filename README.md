# Career & Research Copilot

An AI-powered application combining **Agentic RAG (Retrieval-Augmented Generation)** and **ATS Resume Matching** to help users research topics, interact with documents, evaluate resumes, and identify skill gaps.

Built using Python, LangChain, LangGraph, FAISS, Groq, and Streamlit.

## Overview

Career & Research Copilot brings two AI-powered capabilities into one application:

- **Research Copilot:** An agentic RAG system that answers questions using uploaded PDF documents and external knowledge sources.
- **ATS Resume Matcher:** An AI-powered resume evaluation system that compares a resume against a job description and identifies matching skills, missing skills, and improvement opportunities.

The application uses LangGraph to coordinate retrieval, document relevance grading, query rewriting, and answer generation.

## Key Features

### 1. Agentic RAG Research Assistant

- Upload and process PDF documents.
- Extract text from PDFs using PyPDF.
- OCR support for scanned PDFs using Tesseract.
- Generate document embeddings using Hugging Face.
- Store and retrieve document chunks using FAISS.
- Grade retrieved documents for relevance.
- Rewrite queries when relevant information is not found.
- Retrieve additional information from Wikipedia and Arxiv.
- Use DuckDuckGo search as an additional fallback source.
- Generate context-based answers with source references.

### 2. ATS Resume Matcher

- Upload a resume in PDF format or paste resume text.
- Compare the resume against a job description.
- Generate an ATS-style match score.
- Identify matched skills.
- Identify missing skills.
- Generate actionable resume improvement suggestions.
- Explain missing skills using the Research Copilot.

### 3. Dual-Model Architecture

The application is configured to use Groq-hosted language models with a primary and fallback setup.

| Model | Purpose |
|---|---|
| GPT-OSS-120B (`openai/gpt-oss-120b`) | Primary model |
| GPT-OSS-20B (`openai/gpt-oss-20b`) | Fallback model |

The fallback model is intended to be used when the primary model encounters an execution error. Verify that these model IDs and fallback behavior match the current implementation in `core/llm.py` before publishing this description.

### 4. Intelligent Retrieval Workflow

1. Receive the user's question.
2. Retrieve relevant documents from the FAISS vector database.
3. Grade retrieved documents for relevance.
4. Generate an answer if relevant information is available.
5. Rewrite the query if the retrieved information is insufficient.
6. Retrieve additional information from external sources.
7. Generate a final answer using the available context.

## System Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Local FAISS Retrieval]
    B --> C[Document Relevance Grading]

    C -->|Relevant| D[Answer Generation]
    C -->|Not Relevant| E[Query Rewriting]

    E --> F[External Retrieval]

    F --> G[Wikipedia]
    F --> H[Arxiv]
    F --> I[DuckDuckGo]

    G --> J[Context Integration]
    H --> J
    I --> J

    J --> D
    D --> K[Final Answer with Sources]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM Provider | Groq |
| LLM Framework | LangChain |
| Agent Workflow | LangGraph |
| Vector Database | FAISS |
| Embeddings | Hugging Face |
| Interface | Streamlit |
| PDF Processing | PyPDF |
| OCR | Tesseract, Pytesseract |
| Data Validation | Pydantic |
| External Retrieval | Wikipedia, Arxiv, DuckDuckGo |

## Project Structure

```text
career_research_copilot/
├── app.py
├── core/
│   ├── llm.py
│   ├── rag_graph.py
│   ├── ats_matcher.py
│   ├── loaders.py
│   └── vectorstore.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Environment Configuration

Create a `.env` file and configure your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep your API key private. Do not upload your `.env` file to GitHub.

## Important Implementation Details

- LangGraph manages the conditional RAG workflow.
- FAISS enables similarity-based retrieval from uploaded documents.
- Hugging Face embeddings convert document chunks into vector representations.
- Pydantic structures the ATS evaluation output.
- OCR enables text extraction from scanned PDF documents.
- Groq provides the language models used for response generation.

**OCR requirement:** Scanned PDF processing requires the appropriate Tesseract and Poppler installations. The OCR executable path may need to be configured for your operating system.

## Future Improvements

- Implement RAG evaluation using faithfulness and answer-relevancy metrics.
- Improve semantic skill matching in the ATS module.
- Introduce conversational memory.
- Add automated testing and more robust error handling.
- Improve deployment and scalability.
- Expand agent capabilities with additional tools and autonomous workflows.

## Project Goals

The goal of this project is to explore practical applications of agentic AI by combining document intelligence, conditional retrieval, external knowledge integration, and AI-powered resume evaluation in a single application.
