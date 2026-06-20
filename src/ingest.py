"""Load documents, chunk them, embed, and persist to a Chroma vector store."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


def _load_documents(docs_dir: str) -> list:
    """Load every .md/.txt/.pdf under docs_dir, stamping each with its filename."""
    docs = []
    for path in sorted(Path(docs_dir).rglob("*")):
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            loader = TextLoader(str(path), encoding="utf-8")
        elif suffix == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            continue
        for doc in loader.load():
            doc.metadata["source"] = path.name
            docs.append(doc)
    return docs


def build_vectorstore() -> Chroma:
    """Connect to the persistent Chroma store (reads existing data if present)."""
    embeddings = OpenAIEmbeddings(model=config.EMBED_MODEL, api_key=config.OPENAI_API_KEY)
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=embeddings,
        persist_directory=config.VECTOR_DIR,
    )


def ingest(docs_dir: str | None = None) -> int:
    """Chunk and index all documents in docs_dir. Returns the number of chunks added."""
    docs_dir = docs_dir or config.DOCS_DIR
    raw = _load_documents(docs_dir)
    if not raw:
        return 0
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(raw)
    build_vectorstore().add_documents(chunks)
    return len(chunks)
