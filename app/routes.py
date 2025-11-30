from fastapi import APIRouter
from .models import QueryRequest, AnswerResponse
from .rag_pipeline import RAGPipeline

router = APIRouter()
rag = RAGPipeline()

@router.post("/ask", response_model=AnswerResponse)
def ask_question(payload: QueryRequest):
    answer, ctx = rag.generate_answer(payload.query, payload.top_k)
    return AnswerResponse(answer=answer, context=ctx)
