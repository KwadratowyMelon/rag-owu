import psycopg
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import agent
from app.answer import answer
from app.config import DATABASE_URL
from app.llm import LLMError

app = FastAPI(title="rag-owu")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    """200 tylko wtedy, gdy baza odpowiada i ma rozszerzenie vector."""
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
            row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    except psycopg.OperationalError:
        raise HTTPException(503, "baza niedostępna")
    if row is None:
        raise HTTPException(503, "brak rozszerzenia vector")
    return {"status": "ok", "pgvector": row[0]}


def respond(handler, question: str) -> dict:
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
            return handler(conn, question)
    except psycopg.OperationalError:
        raise HTTPException(503, "baza niedostępna")
    except LLMError as exc:
        raise HTTPException(502, str(exc))


@app.post("/ask")
def ask(body: Question):
    """Odpowiedź z numerami cytowanych fragmentów i ich źródłami (plik, strona)."""
    return respond(answer, body.question)


@app.post("/agent")
def ask_agent(body: Question):
    """Jak /ask, ale agent sam wywołuje wyszukiwanie i czytanie stron; "steps" pokazuje narzędzia."""
    return respond(agent.run, body.question)
