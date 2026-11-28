"""End-to-end Retrieval-Augmented Generation (RAG) pipeline for PDF Question Answering.

Handles PDF validation, text extraction & cleaning, recursive chunking,
Google Gemini embeddings, ChromaDB vector storage, semantic retrieval,
and grounded answer generation via LangChain LCEL.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Protocol

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import Settings


# ---------------------------------------------------------------------------
# Custom Exceptions for Clear User-Facing Error Handling
# ---------------------------------------------------------------------------
class RAGPipelineError(Exception):
    """Base exception for errors raised inside the RAG pipeline."""


class PDFValidationError(RAGPipelineError):
    """Raised when an uploaded file fails type, size, or signature checks."""


class PDFExtractionError(RAGPipelineError):
    """Raised when a PDF is empty, encrypted, corrupted, or unreadable."""


class EmbeddingGenerationError(RAGPipelineError):
    """Raised when Gemini fails to generate vector embeddings."""


class VectorStoreError(RAGPipelineError):
    """Raised when ChromaDB fails to store, query, or reset vectors."""


class LLMGenerationError(RAGPipelineError):
    """Raised when Gemini fails to generate a response."""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
class UploadedFileLike(Protocol):
    """Minimal protocol matching Streamlit's UploadedFile for testability."""

    name: str
    size: int

    def getvalue(self) -> bytes: ...


@dataclass(frozen=True)
class SourceReference:
    """Represents a single retrieved PDF chunk cited in an answer."""

    source: str
    page: int
    score: float
    excerpt: str


@dataclass(frozen=True)
class IngestionResult:
    """Summary returned after processing and indexing uploaded PDFs."""

    processed_files: List[str]
    total_pages_with_text: int
    total_chunks: int
    skipped_files: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class RAGResponse:
    """Structured answer returned by the RAG pipeline."""

    answer: str
    sources: List[SourceReference]
    grounded: bool


# ---------------------------------------------------------------------------
# Error Classification Helper
# ---------------------------------------------------------------------------
def _classify_api_error(exc: Exception, operation: str) -> str:
    """Translate raw Gemini/network exceptions into beginner-friendly messages."""
    raw = str(exc).lower()

    if any(token in raw for token in ("api_key_invalid", "invalid api key", "api key not valid", "401", "403", "permission_denied")):
        return (
            f"Authentication failed during {operation}: your Gemini API key appears "
            "invalid, disabled, or lacks permission. Verify GOOGLE_API_KEY in your .env "
            f"file (or Streamlit Secrets) and try again.\n\nDetails: {exc}"
        )

    if any(token in raw for token in ("429", "resource_exhausted", "rate limit", "quota")):
        return (
            f"Gemini API rate limit or quota exceeded during {operation}. "
            f"Wait a minute and try again, or check your quota in Google AI Studio.\n\nDetails: {exc}"
        )

    if any(token in raw for token in ("connection", "timeout", "timed out", "network", "dns", "name resolution", "unavailable")):
        return (
            f"Network error during {operation}: could not reach the Google Gemini API. "
            f"Check your internet connection and firewall settings, then retry.\n\nDetails: {exc}"
        )

    if any(token in raw for token in ("not found", "404", "model")):
        return (
            f"Model configuration error during {operation}: {exc}. "
            "Check GEMINI_MODEL and GEMINI_EMBEDDING_MODEL in config.py or .env."
        )

    return f"Unexpected error during {operation}: {exc}"


# ---------------------------------------------------------------------------
# Step 1-3: PDF Validation, Extraction, Cleaning, and Chunking
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalize extracted PDF text by removing control characters and extra whitespace."""
    # Remove null bytes and non-printable control characters except newlines/tabs
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Collapse repeated spaces/tabs on the same line
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    # Collapse 3+ consecutive newlines into 2 newlines to preserve paragraph breaks
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def validate_pdf_bytes(filename: str, file_bytes: bytes, settings: Settings) -> str:
    """Validate uploaded PDF filename, size, and binary header."""
    safe_name = Path(filename).name.strip()
    if not safe_name:
        raise PDFValidationError("Uploaded file has an invalid or empty filename.")

    if not safe_name.lower().endswith(".pdf"):
        raise PDFValidationError(
            f"Unsupported file '{safe_name}'. Only PDF (.pdf) files are allowed."
        )

    if not file_bytes:
        raise PDFValidationError(f"The file '{safe_name}' is empty (0 bytes).")

    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise PDFValidationError(
            f"'{safe_name}' exceeds the {settings.max_file_size_mb} MB size limit."
        )

    if not file_bytes.lstrip().startswith(b"%PDF"):
        raise PDFValidationError(
            f"'{safe_name}' does not appear to be a valid PDF file (invalid header)."
        )

    return safe_name


def extract_documents_from_pdf(
    filename: str,
    file_bytes: bytes,
    settings: Settings,
    save_to_data_dir: bool = True,
) -> List[Document]:
    """Validate, optionally save, and extract cleaned page Documents from a PDF."""
    safe_name = validate_pdf_bytes(filename, file_bytes, settings)

    if save_to_data_dir:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        target_path = settings.data_dir / safe_name
        target_path.write_bytes(file_bytes)

    try:
        reader = PdfReader(BytesIO(file_bytes))
    except PdfReadError as exc:
        raise PDFExtractionError(
            f"Could not read '{safe_name}'. The PDF may be corrupted: {exc}"
        ) from exc
    except Exception as exc:
        raise PDFExtractionError(
            f"Failed to open '{safe_name}' as a PDF: {exc}"
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise PDFExtractionError(
                    f"'{safe_name}' is password-protected. Please upload an unlocked PDF."
                )
        except PDFExtractionError:
            raise
        except Exception as exc:
            raise PDFExtractionError(
                f"'{safe_name}' is encrypted and cannot be read: {exc}"
            ) from exc

    if len(reader.pages) == 0:
        raise PDFExtractionError(f"'{safe_name}' contains 0 pages.")

    page_documents: List[Document] = []
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise PDFExtractionError(
                f"Error extracting text from page {page_index} of '{safe_name}': {exc}"
            ) from exc

        cleaned = clean_text(raw_text)
        if cleaned:
            page_documents.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "source": safe_name,
                        "page": page_index,
                    },
                )
            )

    if not page_documents:
        raise PDFExtractionError(
            f"No readable text was found in '{safe_name}'. "
            "It may be an empty PDF or a scanned image-only PDF without OCR text."
        )

    return page_documents


def split_documents(documents: List[Document], settings: Settings) -> List[Document]:
    """Split page-level Documents into overlapping chunks for embedding and retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks


# ---------------------------------------------------------------------------
# Step 4-5: Gemini Embeddings & ChromaDB Vector Store
# ---------------------------------------------------------------------------
def create_embeddings(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    """Initialize Google Gemini embedding model via langchain-google-genai."""
    try:
        return GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.google_api_key,
            vertexai=False,
            request_options={"timeout": 30},
        )
    except Exception as exc:
        raise EmbeddingGenerationError(
            _classify_api_error(exc, "embedding model initialization")
        ) from exc


def get_vector_store(settings: Settings) -> Chroma:
    """Connect to (or create) the persistent ChromaDB collection using cosine space."""
    try:
        settings.chroma_db_dir.mkdir(parents=True, exist_ok=True)
        embeddings = create_embeddings(settings)
        return Chroma(
            collection_name=settings.collection_name,
            embedding_function=embeddings,
            persist_directory=str(settings.chroma_db_dir),
            collection_metadata={"hnsw:space": "cosine"},
            # Convert cosine distance (0 = identical) into relevance score (1 = identical)
            relevance_score_fn=lambda distance: 1.0 - distance,
        )
    except EmbeddingGenerationError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"Failed to initialize ChromaDB: {exc}") from exc


def _build_chunk_id(chunk: Document) -> str:
    """Generate a deterministic ID so re-uploading the same PDF avoids duplicates."""
    source = str(chunk.metadata.get("source", "unknown"))
    page = str(chunk.metadata.get("page", 0))
    chunk_index = str(chunk.metadata.get("chunk_index", 0))
    payload = f"{source}::{page}::{chunk_index}::{chunk.page_content}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True when an exception indicates a 429 / quota / rate-limit error."""
    raw = str(exc).lower()
    return any(token in raw for token in ("429", "resource_exhausted", "rate limit", "quota"))


def _is_daily_or_zero_quota_error(exc: Exception) -> bool:
    """Return True when retrying after a short wait will not help (daily or zero quota)."""
    raw = str(exc).lower()
    return any(token in raw for token in ("perday", "per_day", "daily", "limit: 0"))


def _parse_retry_delay_seconds(exc: Exception, default_seconds: float = 25.0) -> float:
    """Extract suggested retry delay from a Gemini 429 message if present."""
    raw = str(exc)
    match = re.search(r"retry(?:_delay| in)\D+(\d+(?:\.\d+)?)\s*s", raw, flags=re.IGNORECASE)
    if match:
        parsed = float(match.group(1))
        return max(5.0, min(parsed + 2.0, 65.0))
    return default_seconds


def _filter_new_chunks(
    vector_store: Chroma,
    chunks: List[Document],
    chunk_ids: List[str],
) -> tuple[List[Document], List[str]]:
    """Skip chunks already present in ChromaDB so re-uploads do not waste quota."""
    existing_ids: set[str] = set()
    try:
        for start in range(0, len(chunk_ids), 200):
            batch_ids = chunk_ids[start : start + 200]
            result = vector_store._collection.get(ids=batch_ids, include=[])
            existing_ids.update(result.get("ids") or [])
    except Exception:
        return chunks, chunk_ids

    new_chunks: List[Document] = []
    new_ids: List[str] = []
    seen_new_ids: set[str] = set()
    for chunk, chunk_id in zip(chunks, chunk_ids):
        if chunk_id not in existing_ids and chunk_id not in seen_new_ids:
            seen_new_ids.add(chunk_id)
            new_chunks.append(chunk)
            new_ids.append(chunk_id)
    return new_chunks, new_ids


def _add_batch_with_retry(
    vector_store: Chroma,
    batch_chunks: List[Document],
    batch_ids: List[str],
    batch_num: int,
    total_batches: int,
    progress_callback: Optional[Callable[[str], None]] = None,
    max_retries: int = 2,
) -> None:
    """Embed and store a single batch with automatic backoff on per-minute 429 limits."""
    for attempt in range(max_retries + 1):
        try:
            vector_store.add_documents(documents=batch_chunks, ids=batch_ids)
            return
        except Exception as exc:
            if "chromadb" in str(exc).lower() or "sqlite" in str(exc).lower():
                raise VectorStoreError(f"ChromaDB storage error: {exc}") from exc

            if _is_rate_limit_error(exc) and not _is_daily_or_zero_quota_error(exc) and attempt < max_retries:
                wait_seconds = _parse_retry_delay_seconds(exc, default_seconds=25.0)
                if progress_callback:
                    progress_callback(
                        f"Gemini free-tier rate limit reached on batch {batch_num}/{total_batches}. "
                        f"Waiting {int(wait_seconds)}s before resuming..."
                    )
                time.sleep(wait_seconds)
                continue

            raise EmbeddingGenerationError(
                _classify_api_error(exc, "embedding generation & vector indexing")
            ) from exc


def index_uploaded_pdfs(
    uploaded_files: Iterable[UploadedFileLike],
    settings: Settings,
    replace_existing: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> IngestionResult:
    """Process uploaded PDFs in rate-limit-friendly batches and store them in ChromaDB."""
    files = list(uploaded_files)
    if not files:
        raise PDFValidationError("Please upload at least one PDF file before processing.")

    if len(files) > settings.max_files_per_upload:
        raise PDFValidationError(
            f"You uploaded {len(files)} files. "
            f"Please upload at most {settings.max_files_per_upload} PDFs at once."
        )

    all_page_docs: List[Document] = []
    processed_files: List[str] = []
    validated_uploads: List[tuple[str, bytes]] = []

    # Validate and extract all PDFs first before modifying data/ or ChromaDB
    for uploaded_file in files:
        file_bytes = uploaded_file.getvalue()
        safe_name = validate_pdf_bytes(uploaded_file.name, file_bytes, settings)
        page_docs = extract_documents_from_pdf(
            filename=safe_name,
            file_bytes=file_bytes,
            settings=settings,
            save_to_data_dir=False,
        )
        all_page_docs.extend(page_docs)
        processed_files.append(safe_name)
        validated_uploads.append((safe_name, file_bytes))

    chunks = split_documents(all_page_docs, settings)
    if not chunks:
        raise PDFExtractionError("Failed to create text chunks from the uploaded PDFs.")

    vector_store = get_vector_store(settings)
    if replace_existing:
        try:
            vector_store.reset_collection()
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to reset existing ChromaDB collection: {exc}"
            ) from exc

        if settings.data_dir.exists():
            for existing_pdf in settings.data_dir.glob("*.pdf"):
                try:
                    existing_pdf.unlink()
                except OSError:
                    pass

    chunk_ids = [_build_chunk_id(chunk) for chunk in chunks]
    chunks_to_embed, ids_to_embed = _filter_new_chunks(vector_store, chunks, chunk_ids)

    if chunks_to_embed:
        batch_size = max(1, settings.embedding_batch_size)
        total_batches = (len(chunks_to_embed) + batch_size - 1) // batch_size

        for batch_index in range(total_batches):
            start = batch_index * batch_size
            end = min(start + batch_size, len(chunks_to_embed))
            batch_num = batch_index + 1

            if progress_callback:
                progress_callback(
                    f"Embedding batch {batch_num}/{total_batches} "
                    f"({end}/{len(chunks_to_embed)} new chunks)..."
                )

            _add_batch_with_retry(
                vector_store=vector_store,
                batch_chunks=chunks_to_embed[start:end],
                batch_ids=ids_to_embed[start:end],
                batch_num=batch_num,
                total_batches=total_batches,
                progress_callback=progress_callback,
            )

            # Gentle pacing between batches on large PDFs to stay below free-tier 30k TPM
            if batch_num < total_batches:
                pause_seconds = (
                    10.0 if total_batches >= 5 else settings.embedding_batch_delay_seconds
                )
                time.sleep(pause_seconds)
    elif progress_callback:
        progress_callback("All document chunks are already indexed in ChromaDB.")

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    for safe_name, file_bytes in validated_uploads:
        (settings.data_dir / safe_name).write_bytes(file_bytes)

    return IngestionResult(
        processed_files=processed_files,
        total_pages_with_text=len(all_page_docs),
        total_chunks=len(chunks),
    )


def clear_knowledge_base(settings: Settings, remove_saved_pdfs: bool = True) -> None:
    """Clear all vectors from ChromaDB and optionally remove saved PDFs in data/."""
    try:
        vector_store = get_vector_store(settings)
        vector_store.reset_collection()
    except RAGPipelineError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"Failed to clear ChromaDB knowledge base: {exc}") from exc

    if remove_saved_pdfs and settings.data_dir.exists():
        for pdf_path in settings.data_dir.glob("*.pdf"):
            try:
                pdf_path.unlink()
            except OSError:
                pass


def get_knowledge_base_summary(settings: Settings) -> tuple[List[str], int]:
    """Return (sorted_pdf_names, chunk_count) from ChromaDB in a single query."""
    try:
        vector_store = get_vector_store(settings)
        result = vector_store._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        sources = {
            str(meta["source"])
            for meta in metadatas
            if isinstance(meta, dict) and meta.get("source")
        }
        return sorted(sources), len(metadatas)
    except Exception:
        return [], 0


def get_indexed_chunk_count(settings: Settings) -> int:
    """Return the number of chunks currently stored in the ChromaDB collection."""
    try:
        vector_store = get_vector_store(settings)
        return int(vector_store._collection.count())
    except Exception:
        return 0


def list_saved_pdf_names(settings: Settings) -> List[str]:
    """Return sorted filenames of PDFs that actually have indexed chunks in ChromaDB."""
    try:
        vector_store = get_vector_store(settings)
        result = vector_store._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        sources = {
            str(meta["source"])
            for meta in metadatas
            if isinstance(meta, dict) and meta.get("source")
        }
        return sorted(sources)
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Step 6-12: Semantic Search, Context Filtering, and Grounded Answer Generation
# ---------------------------------------------------------------------------
RAG_SYSTEM_PROMPT = """You are a precise, helpful AI assistant that answers questions strictly using the provided PDF document context.

Rules you MUST follow:
1. Answer ONLY using facts explicitly stated in the <context> below.
2. Do NOT use outside or general world knowledge to fill in missing details.
3. If the <context> does not contain enough information to answer the question, respond clearly with:
   "I could not find enough information in the uploaded PDF documents to answer this question."
4. Keep your answer clear, well-structured, and beginner-friendly.
5. When citing information, mention the relevant document name and page number if available in the context.

<context>
{context}
</context>"""


def _format_retrieved_context(docs_with_scores: List[tuple[Document, float]]) -> str:
    """Format retrieved chunks with source and page metadata for the LLM prompt."""
    formatted_sections: List[str] = []
    for index, (doc, score) in enumerate(docs_with_scores, start=1):
        source = doc.metadata.get("source", "Unknown PDF")
        page = doc.metadata.get("page", "?")
        formatted_sections.append(
            f"[Excerpt {index} | Source: {source} | Page: {page} | Relevance: {score:.2f}]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted_sections)


def _normalize_llm_output(raw_output: object) -> str:
    """Ensure LLM output is converted cleanly into a plain string."""
    if isinstance(raw_output, str):
        return raw_output.strip()
    if isinstance(raw_output, list):
        parts: List[str] = []
        for item in raw_output:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(raw_output).strip()


def answer_question(question: str, settings: Settings) -> RAGResponse:
    """Retrieve relevant PDF chunks from ChromaDB and generate a grounded Gemini answer."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise RAGPipelineError("Please enter a non-empty question.")

    vector_store = get_vector_store(settings)

    try:
        chunk_count = int(vector_store._collection.count())
    except Exception as exc:
        raise VectorStoreError(f"Failed to inspect ChromaDB collection: {exc}") from exc

    if chunk_count == 0:
        return RAGResponse(
            answer=(
                "No PDF documents are currently indexed. "
                "Please upload one or more PDFs in the sidebar and click **Process Documents** first."
            ),
            sources=[],
            grounded=False,
        )

    # Step 7-9: Embed query and retrieve top-k semantically similar chunks
    try:
        docs_with_scores = vector_store.similarity_search_with_relevance_scores(
            cleaned_question,
            k=settings.retrieval_k,
        )
    except Exception as exc:
        err_msg = _classify_api_error(exc, "semantic search")
        if "chromadb" in str(exc).lower() or "sqlite" in str(exc).lower():
            raise VectorStoreError(f"ChromaDB query error: {exc}") from exc
        raise EmbeddingGenerationError(err_msg) from exc

    # Filter out irrelevant chunks below similarity_threshold so off-topic noise
    # is never sent to Gemini.
    relevant_docs = [
        (doc, max(0.0, min(1.0, float(score))))
        for doc, score in docs_with_scores
        if float(score) >= settings.similarity_threshold
    ]

    if not relevant_docs:
        return RAGResponse(
            answer=(
                "I could not find relevant information in the uploaded PDF documents "
                "to answer this question. Try rephrasing your question or uploading "
                "a document that covers this topic."
            ),
            sources=[],
            grounded=False,
        )

    # Step 10-11: Build LCEL chain and invoke Gemini with retrieved context
    context_text = _format_retrieved_context(relevant_docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )

    try:
        llm = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            api_key=settings.google_api_key,
            temperature=settings.temperature,
            vertexai=False,
            timeout=30.0,
            max_retries=1,
        )
        rag_chain = prompt | llm | StrOutputParser()
        raw_answer = rag_chain.invoke(
            {
                "context": context_text,
                "question": cleaned_question,
            }
        )
    except Exception as exc:
        raise LLMGenerationError(
            _classify_api_error(exc, "answer generation with Gemini")
        ) from exc

    answer_text = _normalize_llm_output(raw_answer)

    # Step 12: Package deduplicated source citations for display in Streamlit
    sources: List[SourceReference] = []
    seen_keys: set[tuple[str, int, str]] = set()
    for doc, score in relevant_docs:
        source_name = str(doc.metadata.get("source", "Unknown PDF"))
        page_num = int(doc.metadata.get("page", 0))
        excerpt = doc.page_content[:260].strip()
        if len(doc.page_content) > 260:
            excerpt += "..."
        dedup_key = (source_name, page_num, excerpt)
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            sources.append(
                SourceReference(
                    source=source_name,
                    page=page_num,
                    score=score,
                    excerpt=excerpt,
                )
            )

    return RAGResponse(
        answer=answer_text,
        sources=sources,
        grounded=True,
    )
