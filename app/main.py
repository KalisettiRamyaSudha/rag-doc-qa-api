from fastapi import FastAPI
from .routes import router

app = FastAPI(
    title="RAG Document QA API",
    description="Retrieval-Augmented Generation over local PDF documents.",
    version="0.1.0"
)

app.include_router(router, prefix="/api")

# Run with: uvicorn app.main:app --reload
