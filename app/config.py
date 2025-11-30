import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2"
)
VECTOR_STORE_PATH = os.getenv(
    "VECTOR_STORE_PATH",
    "embeddings/vector_store.faiss"
)
DOCS_PATH = os.getenv("DOCS_PATH", "data/sample_docs")
