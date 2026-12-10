from fastapi import FastAPI
from pydantic import BaseModel
from app.llm import answer, PROMPT_VERSION

app = FastAPI()

class Query(BaseModel):
    question: str
    context: str

@app.post("/ask")
def ask(q: Query):
    return {**answer(q.question, q.context), "prompt_version": PROMPT_VERSION}