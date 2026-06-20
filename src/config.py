"""Central configuration, loaded from the environment (.env)."""
import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")
VECTOR_DIR = os.environ.get("VECTOR_DIR", ".chroma")
DOCS_DIR = os.environ.get("DOCS_DIR", "data/sample_docs")
COLLECTION = "documents"
TOP_K = int(os.environ.get("TOP_K", "4"))
