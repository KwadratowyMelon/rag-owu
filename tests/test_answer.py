from fastapi.testclient import TestClient

from app.answer import NO_ANSWER, REFUSAL_MARK, answer
from app.main import app
from tests.conftest import vector


def fake_embed(texts):
    return [vector(1, 0) for _ in texts], 0


def add_chunks(conn):
    for page, (content, first) in enumerate([("zalanie jest objęte", 1.0), ("pożar jest objęty", 0.5)], start=1):
        conn.execute(
            "INSERT INTO chunks (source, page, chunk_index, content, embedding) VALUES ('t.pdf', %s, 0, %s, %s::vector)",
            (page, content, str(vector(first, 1 - first))),
        )


def test_answer_returns_only_cited_sources(conn):
    add_chunks(conn)
    prompts = []

    def fake_chat(system, user):
        prompts.append(user)
        return "Pożar jest objęty ochroną [F2]. Fragment spoza listy [F7] i punkt OWU [1] nie są cytatami."

    result = answer(conn, "czy pożar jest objęty?", fake_embed, fake_chat)

    assert result["sources"] == [{"id": 2, "source": "t.pdf", "page": 2, "content": "pożar jest objęty"}]
    assert result["answer"].startswith("Pożar jest objęty ochroną [F2].")
    assert "[F1] t.pdf, str. 1\nzalanie jest objęte" in prompts[0]
    assert prompts[0].endswith("Pytanie: czy pożar jest objęty?")


def test_answer_refuses(conn):
    add_chunks(conn)
    for reply in (REFUSAL_MARK, "Odpowiedź bez numeru fragmentu.", "Sam numer punktu OWU [1]."):
        result = answer(conn, "pytanie", fake_embed, lambda system, user: reply)
        assert result == {"answer": NO_ANSWER, "sources": []}


def test_answer_without_chunks_skips_model(conn):
    def fail_chat(system, user):
        raise AssertionError("model nie powinien być wołany")

    assert answer(conn, "pytanie", fake_embed, fail_chat) == {"answer": NO_ANSWER, "sources": []}


def test_ask_validates_question():
    client = TestClient(app)
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422
    assert client.post("/agent", json={"question": "x"}).status_code == 422


def test_finish_normalizes_gpt_oss_citations():
    from app.answer import finish

    fragments = [("t.pdf", 1, "a"), ("t.pdf", 2, "b")]
    result = finish("Termin to 7 dni [​F1]. Druga rzecz【F2】.", fragments)
    assert result["answer"] == "Termin to 7 dni [F1]. Druga rzecz[F2]."
    assert [s["id"] for s in result["sources"]] == [1, 2]
    result = finish("Pies jest objęty [F2, pkt 70.7]. Reszta też [F1, F2].", fragments)
    assert result["answer"] == "Pies jest objęty [F2]. Reszta też [F1][F2]."
    assert finish("Limit to 1800 zł\u202f[\u202fF2\u202f].", fragments)["answer"] == "Limit to 1800 zł [F2]."


def test_cut_off_answer_is_an_error_not_a_refusal(monkeypatch):
    import pytest

    from app import llm

    monkeypatch.setenv("CHAT_MODEL", "m")
    monkeypatch.setenv("MAX_ANSWER_TOKENS", "50")
    body = {"choices": [{"finish_reason": "length", "message": {"content": "Pożar jest obj"}}]}
    monkeypatch.setattr(llm, "post", lambda path, payload, label: body)
    with pytest.raises(llm.LLMError, match="po 50 tokenach"):
        llm.chat("s", "u")
    body["choices"][0]["finish_reason"] = "stop"
    assert llm.chat("s", "u") == "Pożar jest obj"
    body["choices"][0]["message"] = {"content": "\n\n"}
    with pytest.raises(llm.LLMError, match="pusta odpowiedź"):
        llm.chat("s", "u")
    body["choices"][0]["message"] = {"content": None, "tool_calls": [{"id": "c1"}]}
    assert llm.complete([])["tool_calls"]  # wywołanie narzędzia bez treści jest poprawne
