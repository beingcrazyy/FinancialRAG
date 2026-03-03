from fastapi import FastAPI
from financial_rag.models.query import QuestionRequest, AnswerResponse
from financial_rag.orchestration.rag_pipeline import answer

app = FastAPI(title="Financial RAG")

@app.post("/ask", response_model= AnswerResponse)

def ask_question (req: QuestionRequest):
    return answer(req.question)

