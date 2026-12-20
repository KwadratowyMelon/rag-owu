import json
import re

import pytest

from app.answer import NO_ANSWER
from app.embed import embed_missing
from app.evaluate import check_answer, first_hit, load_cases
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


def test_check_answer_needs_every_group():
    groups = [[["Przewodnik", 14], ["Informacje", 2]], [["Przewodnik", 31]]]
    case = {"groups": groups, "expected": sum(groups, [])}
    sources = [{"id": 1, "source": "Informacje.pdf", "page": 2}, {"id": 2, "source": "Przewodnik.pdf", "page": 31}]
    assert check_answer(case, {"answer": "Nie [F1]. Tak [F2].", "sources": sources})["ok"]
    one_chapter = check_answer(case, {"answer": "Nie [F1].", "sources": sources[:1]})
    assert not one_chapter["ok"] and not one_chapter["cites_expected"] and one_chapter["extra"] == []


def test_questions_file():
    cases = load_cases()
    for case in cases:
        assert case["question"] and isinstance(case["expected"], list)
        assert all(case.get("groups", [True]))  # pusta grupa: odpowiedź nigdy nie byłaby poprawna
        for pattern in case.get("must", []):
            re.compile(pattern)
    assert any(not case["expected"] for case in cases)  # są pytania, na które trzeba odmówić


def test_evaluate_answers_asks_only_missing(tmp_path, monkeypatch):
    from app import evaluate
    from app.llm import LLMError

    monkeypatch.setattr(evaluate, "ANSWERS", tmp_path / "answers.json")
    cases = [{"question": "a", "expected": []}, {"question": "b", "expected": []}]
    asked = []

    def fake_answer(conn, question):
        asked.append(question)
        if question == "b" and asked.count("b") == 1:
            raise LLMError("limit")  # pierwszy przebieg: "b" dostaje błąd API
        return {"answer": NO_ANSWER, "sources": []}

    monkeypatch.setattr(evaluate, "answer", fake_answer)
    evaluate.evaluate_answers(None, cases)
    evaluate.evaluate_answers(None, cases)  # "a" z zapisu, pytamy tylko o "b"
    evaluate.evaluate_answers(None, cases)  # wszystko z zapisu
    assert asked == ["a", "b", "b"]

    evaluate.evaluate_answers(None, cases, fresh=True)
    assert asked == ["a", "b", "b", "a", "b"]


def test_judge_parses_verdict():
    from app.evaluate import judge
    from app.llm import LLMError

    result = {"answer": "Tak [F1].", "sources": [{"id": 1, "source": "t.pdf", "page": 3, "content": "pożar objęty"}]}
    prompts = []

    def fake_ask(system, user, model_setting, max_tokens):
        prompts.append((user, model_setting))
        return 'Ocena:\n```json\n{"unsupported": ["Tak [F1]."], "answers_question": true}\n```'

    assert judge("czy pożar?", result, fake_ask) == {"unsupported": ["Tak [F1]."], "answers_question": True}
    assert "[F1] t.pdf, str. 3\npożar objęty" in prompts[0][0] and prompts[0][1] == "JUDGE_MODEL"
    with pytest.raises(LLMError):
        judge("czy pożar?", result, lambda system, user, model_setting, max_tokens: "nie wiem")


def test_judge_verdict_is_saved(tmp_path, monkeypatch):
    from app import evaluate

    monkeypatch.setattr(evaluate, "ANSWERS", tmp_path / "answers.json")
    cases = [{"question": "q", "expected": [["t", 1]], "must": []}, {"question": "odmowa", "expected": []}]
    results = {
        "q": {"answer": "Tak [F1].", "sources": [{"id": 1, "source": "t.pdf", "page": 1, "content": "x"}]},
        "odmowa": {"answer": NO_ANSWER, "sources": []},
    }
    monkeypatch.setattr(evaluate, "answer", lambda conn, question: results[question])
    judged = []

    def fake_judge(question, result):
        judged.append(question)
        return {"unsupported": [], "answers_question": True}

    monkeypatch.setattr(evaluate, "judge", fake_judge)
    evaluate.evaluate_answers(None, cases, use_judge=True)
    evaluate.evaluate_answers(None, cases, use_judge=True)  # werdykt z zapisu
    assert judged == ["q"]  # odmowy sędzia nie ocenia
    saved = json.loads((tmp_path / "answers.json").read_text(encoding="utf-8"))
    assert saved["answers"]["q"]["judge"]["unsupported"] == []


def test_check_answer_accepts_typographic_hyphen():
    case = {"expected": [["Przewodnik", 56]], "must": ["7-dniow"]}
    result = {"answer": "Dostaniesz 7‑dniowy termin [F1].", "sources": [{"id": 1, "source": "Przewodnik.pdf", "page": 56}]}
    assert check_answer(case, result)["ok"]


def test_query_words_lift_fragment(conn):
    texts = ["pożar domu", "pożar garażu", "pożar altany", "pożar szopy", "ugody z poszkodowanym"]
    for page, content in enumerate(texts, start=1):
        conn.execute(
            "INSERT INTO chunks (source, page, chunk_index, content, embedding) VALUES ('t.pdf', %s, 0, %s, %s)",
            (page, content, str(vector(1, page / 10))),
        )
    assert [page for _, page, *_ in search(conn, vector(1, 0))] == [1, 2, 3, 4, 5]
    # „ugoda” i „ugody” mają wspólny początek, więc strona 5 wyprzedza dalsze strony bez tego słowa
    assert [page for _, page, *_ in search(conn, vector(1, 0), query="ugoda")] == [1, 2, 3, 5, 4]
