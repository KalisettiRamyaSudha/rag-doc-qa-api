import os
import glob
from typing import List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from .config import EMBEDDING_MODEL_NAME, VECTOR_STORE_PATH, DOCS_PATH

class RAGPipeline:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = None
        self.text_chunks: List[str] = []
        self._load_or_build_index()

    def _load_documents(self) -> List[str]:
        pdf_files = glob.glob(os.path.join(DOCS_PATH, "*.pdf"))
        docs = []
        for pdf in pdf_files:
            loader = PyPDFLoader(pdf)
            pages = loader.load()
            docs.extend(pages)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(docs)
        return [c.page_content for c in chunks]

    def _build_index(self):
        self.text_chunks = self._load_documents()
        embeddings = self.model.encode(self.text_chunks, convert_to_numpy=True)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        faiss.write_index(self.index, VECTOR_STORE_PATH)

    def _load_or_build_index(self):
        if os.path.exists(VECTOR_STORE_PATH):
            self.index = faiss.read_index(VECTOR_STORE_PATH)
            # In a more advanced version, you'd store & load chunks separately
            self.text_chunks = self._load_documents()
        else:
            self._build_index()

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        query_emb = self.model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_emb, top_k)
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.text_chunks):
                results.append((self.text_chunks[idx], float(dist)))
        return results

    def generate_answer(self, query: str, top_k: int = 5) -> Tuple[str, list[str]]:
        # Minimal version: just concatenate context.
        # You can plug-in OpenAI/HF for real generation.
        retrieved = self.retrieve(query, top_k)
        contexts = [c for c, _ in retrieved]
        context_block = "\n\n".join(contexts)

        # Stub answer — replace with LLM call
        answer = (
            f"Query: {query}\n\n"
            f"Based on the retrieved context, here is a concise answer:\n\n"
            f"{contexts[0] if contexts else 'No relevant context found.'}"
        )
        return answer, contexts
