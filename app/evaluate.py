"""Ocena na pytaniach z eval/questions.json.

python -m app.evaluate            wyszukiwanie: czy oczekiwana strona jest w top 5 (szybko)
python -m app.evaluate --answers  także odpowiedzi z /ask (wolno: limity darmowego planu)
python -m app.evaluate --answers --fresh  odpowiedzi od nowa, bez eval/answers.json

Odpowiedzi trafiają do eval/answers.json zaraz po otrzymaniu. Kolejne --answers pyta model
tylko o brakujące, a zapisane ocenia ponownie, np. po poprawieniu wzorców "must".

Pytanie z pustym "expected" nie ma odpowiedzi w dokumentach i powinno dostać odmowę.
"must" to wyrażenia regularne (bez rozróżniania wielkości liter), które musi zawierać
dobra odpowiedź. To prosty test faktów, nie ocena całej odpowiedzi: nie wyłapie zdań
nie na temat ani twierdzeń, których cytowany fragment nie potwierdza.
"""

import hashlib
import json
import re
import sys

import psycopg

from app.answer import NO_ANSWER, SYSTEM, answer
from app.config import DATABASE_URL, ROOT, setting
from app.llm import LLMError, embed_texts
from app.search import TOP_K, search

QUESTIONS = ROOT / "eval" / "questions.json"
ANSWERS = ROOT / "eval" / "answers.json"


def first_hit(results: list[tuple], expected: list[list]) -> int | None:
    """Pozycja (od 1) pierwszego wyniku z oczekiwanej strony albo None."""
    for rank, (source, page, *_) in enumerate(results, start=1):
        if any(source.startswith(prefix) and page == wanted for prefix, wanted in expected):
            return rank
    return None


def check_answer(case: dict, result: dict) -> dict:
    """Ocena jednej odpowiedzi z app.answer; "ok" to wynik całościowy."""
    refused = result["answer"] == NO_ANSWER
    if not case["expected"]:
        return {"ok": refused, "refused": refused}
    cited = [(source["source"], source["page"]) for source in result["sources"]]
    missing = [pattern for pattern in case.get("must", []) if not re.search(pattern, result["answer"], re.IGNORECASE)]
    cites_expected = first_hit(cited, case["expected"]) is not None
    # strony spoza oczekiwanych nie muszą być błędem, ale często oznaczają zdania nie na temat
    extra = [page for source, page in cited if first_hit([(source, page)], case["expected"]) is None]
    # numer w nawiasie, który nie wskazuje żadnego fragmentu, np. [67] (numer punktu OWU) albo [F9]
    valid = {f"[F{source['id']}]" for source in result["sources"]}
    bad = [mark for mark in re.findall(r"\[F?\d+\]", result["answer"]) if mark not in valid]
    return {
        "ok": not refused and not missing and cites_expected,
        "refused": refused,
        "missing": missing,
        "cites_expected": cites_expected,
        "extra": extra,
        "bad": bad,
    }


def evaluate_search(conn: psycopg.Connection, cases: list[dict]) -> None:
    vectors, tokens = embed_texts([case["question"] for case in cases])
    ranks = []
    for case, vector in zip(cases, vectors):
        results = search(conn, vector)
        rank = first_hit(results, case["expected"])
        ranks.append(rank)
        found = ", ".join(f"{source[:10]} {page}" for source, page, *_ in results)
        status = f"OK  poz. {rank}" if rank else "BRAK      "
        print(f"{status} | {case['question']}\n           znalezione: {found}")
    found = [rank for rank in ranks if rank]
    # MRR: średnia z 1/pozycja (0, gdy brak); rośnie, gdy właściwa strona przesuwa się wyżej
    mrr = sum(1 / rank for rank in found) / len(cases)
    print(f"\nhit@1: {found.count(1)}/{len(cases)}, hit@{TOP_K}: {len(found)}/{len(cases)}, MRR: {mrr:.2f}, tokeny pytań: {tokens}")


def load_answers(config: dict) -> dict:
    """Zapisane odpowiedzi {pytanie: wynik}, jeśli powstały przy tej samej konfiguracji."""
    if not ANSWERS.is_file():
        return {}
    saved = json.loads(ANSWERS.read_text(encoding="utf-8"))
    if saved.get("config") != config:
        print(f"{ANSWERS.name}: inny model albo prompt, odpowiedzi liczę od nowa")
        return {}
    return saved["answers"]


def evaluate_answers(conn: psycopg.Connection, cases: list[dict], fresh: bool = False) -> None:
    # ponytail: zmiana danych (ponowny app.ingest) nie unieważnia zapisu, wtedy trzeba --fresh
    config = {
        "chat_model": setting("CHAT_MODEL"),
        "embed_model": setting("EMBED_MODEL"),
        "prompt": hashlib.sha256(SYSTEM.encode()).hexdigest()[:12],
    }
    saved = {} if fresh else load_answers(config)
    reused = sum(case["question"] in saved for case in cases)
    checks = []
    for case in cases:
        result = saved.get(case["question"])
        if result is None:
            try:
                result = answer(conn, case["question"])
            except LLMError as exc:  # limit darmowego planu nie przerywa całej oceny
                print(f"\nBŁĄD | {case['question']}\n       {exc}")
                checks.append((case, None))
                continue
            saved[case["question"]] = result  # zapis od razu: przerwany przebieg nie traci odpowiedzi
            ANSWERS.write_text(
                json.dumps({"config": config, "answers": saved}, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        check = check_answer(case, result)
        checks.append((case, check))
        details = []
        if case["expected"]:
            details.append("cytowane strony: " + (", ".join(str(s["page"]) for s in result["sources"]) or "-"))
            if check["missing"]:
                details.append("brak faktów: " + "; ".join(check["missing"]))
            if not check["cites_expected"] and not check["refused"]:
                details.append("nie cytuje oczekiwanej strony")
            if check["bad"]:
                details.append("błędne oznaczenia: " + " ".join(check["bad"]))
        print(f"\n{'OK  ' if check['ok'] else 'ŹLE '} | {case['question']}\n       {result['answer']}")
        if details:
            print("       " + " | ".join(details))

    answered = [(case, check) for case, check in checks if check]
    inside = [check for case, check in answered if case["expected"]]
    outside = [check for case, check in answered if not case["expected"]]
    print(
        f"\nOdpowiedzi poprawne: {sum(c['ok'] for _, c in answered)}/{len(answered)}"
        f" (z zapisu: {reused}, błędy API: {len(checks) - len(answered)})"
        f"\n  pytania z odpowiedzią w OWU: {sum(c['ok'] for c in inside)}/{len(inside)}"
        f", w tym niepotrzebne odmowy: {sum(c['refused'] for c in inside)}"
        f", z wszystkimi faktami: {sum(not c['missing'] for c in inside)}"
        f", cytuje oczekiwaną stronę: {sum(c['cites_expected'] for c in inside)}"
        f", cytaty spoza oczekiwanych stron: {sum(len(c['extra']) for c in inside)}"
        f", błędne oznaczenia cytatów: {sum(len(c['bad']) for c in inside)}"
        f"\n  pytania spoza OWU, poprawna odmowa: {sum(c['refused'] for c in outside)}/{len(outside)}"
    )


def main() -> None:
    cases = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    with psycopg.connect(DATABASE_URL) as conn:
        evaluate_search(conn, [case for case in cases if case["expected"]])
        if "--answers" in sys.argv[1:]:
            evaluate_answers(conn, cases, fresh="--fresh" in sys.argv[1:])


if __name__ == "__main__":
    main()
