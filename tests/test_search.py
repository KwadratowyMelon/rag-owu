import json
import re

import pytest

from app.answer import NO_ANSWER
from app.embed import embed_missing
from app.evaluate import QUESTIONS, check_answer, first_hit
from app.search import search
from tests.conftest import vector


def test_first_hit():
    results = [("Przewodnik x.pdf", 3), ("Informacje y.pdf", 2)]
    assert first_hit(results, [["Informacje", 2]]) == 2
    assert first_hit(results, [["Przewodnik", 2]]) is None


def test_embed_missing_then_search(conn):
    vectors = {"pożar": vector(1, 0), "zalanie": vector(0, 1), "kradzież": vector(-1, 0)}
    for page, content in enumerate(vectors, start=1):
        conn.execute(
            "INSERT INTO chunks (source, page, chunk_index, content) VALUES ('t.pdf', %s, 0, %s)",
            (page, content),
        )

    def fake_embed(texts):
        return [vectors[text] for text in texts], len(texts)

    assert search(conn, vector(1, 0)) == []  # bez embeddingów nie ma wyników
    assert embed_missing(conn, fake_embed) == (3, 3)
    assert embed_missing(conn, fake_embed) == (0, 0)  # drugi raz nic nie kosztuje

    conn.execute("UPDATE chunks SET section = 'Ryzyka' WHERE content = 'pożar'")
    results = search(conn, vector(0.2, 1), k=2)
    # sekcja trafia do treści dla modelu, choć embedding liczono bez niej
    assert [content for _, _, content, _ in results] == ["zalanie", "Sekcja: Ryzyka\npożar"]
    assert results[0][3] == pytest.approx(0.98, abs=0.01)


def test_check_answer():
    case = {"expected": [["Przewodnik", 46]], "must": ["7 dni", "zawiadom"]}
    good = {"answer": "Trzeba zawiadomić w ciągu 7 dni [F1].", "sources": [{"id": 1, "source": "Przewodnik.pdf", "page": 46}]}
    assert check_answer(case, good) == {
        "ok": True, "refused": False, "missing": [], "cites_expected": True, "extra": [], "bad": []
    }

    wrong_page = {"answer": "W ciągu 7 dni [F2] [67] [F9].", "sources": [{"id": 2, "source": "Przewodnik.pdf", "page": 51}]}
    check = check_answer(case, wrong_page)
    assert not check["ok"] and check["missing"] == ["zawiadom"] and check["extra"] == [51]
    assert check["bad"] == ["[67]", "[F9]"]

    refusal = {"answer": NO_ANSWER, "sources": []}
    assert check_answer(case, refusal)["refused"] and not check_answer(case, refusal)["ok"]
    assert check_answer({"expected": []}, refusal) == {"ok": True, "refused": True}
    assert check_answer({"expected": []}, good) == {"ok": False, "refused": False}


def test_questions_file():
    cases = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    for case in cases:
        assert case["question"] and isinstance(case["expected"], list)
        for pattern in case.get("must", []):
            re.compile(pattern)
    assert any(not case["expected"] for case in cases)  # są pytania, na które trzeba odmówić
