"""Document ingestion: parsing (PDF/TXT/MD), LangChain chunking, auto-classification, embedding."""
import io
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.ml.classifier import zero_shot
from app.providers.embeddings import embedding_cost
from app.rag.vectorstore import get_vector_store

DOC_CATEGORIES = ["technology", "finance", "health", "science", "legal", "education", "business", "sports"]


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="ignore")


def ingest_text(text: str, source: str) -> dict:
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)
    chunks = [c for c in splitter.split_text(text) if c.strip()]
    return ingest_chunks(chunks, [{} for _ in chunks], source, text)


def ingest_chunks(chunks: list[str], extra: list[dict], source: str, text: str) -> dict:
    """Embed pre-split chunks (e.g. Document AI's section and table chunks) as one knowledge-base document."""
    keep = [i for i, c in enumerate(chunks) if c.strip()]
    chunks, extra = [chunks[i] for i in keep], [extra[i] for i in keep]
    if not chunks:
        raise ValueError("No text could be extracted from the document")
    category = zero_shot(text[:2000], DOC_CATEGORIES)[0]["label"]
    doc_id = str(uuid.uuid4())
    metas = [{"doc_id": doc_id, "source": source, "chunk": i, "category": category, **extra[i]} for i in range(len(chunks))]
    get_vector_store().add(chunks, metas)
    return {"doc_id": doc_id, "source": source, "chunks": len(chunks), "category": category,
            "characters": len(text), "embedding_cost_usd": embedding_cost(chunks)}
