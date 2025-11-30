from pydantic import BaseModel

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class AnswerResponse(BaseModel):
    answer: str
    context: list[str]
