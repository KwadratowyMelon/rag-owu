"""Mierzy, czy właściwa strona trafia do top 5: python -m app.evaluate

Sprawdza stronę, nie konkretny fragment, i nie ocenia odpowiedzi modelu.
"""

import json

import psycopg

from app.config import DATABASE_URL, ROOT
from app.llm import embed_texts
from app.search import TOP_K, search

QUESTIONS = ROOT / "eval" / "questions.json"


def first_hit(results: list[tuple], expected: list[list]) -> int | None:
    """Pozycja (od 1) pierwszego wyniku z oczekiwanej strony albo None."""
    for rank, (source, page, *_) in enumerate(results, start=1):
        if any(source.startswith(prefix) and page == wanted for prefix, wanted in expected):
            return rank
    return None


def main() -> None:
    cases = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    vectors, tokens = embed_texts([case["question"] for case in cases])
    ranks = []
    with psycopg.connect(DATABASE_URL) as conn:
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


if __name__ == "__main__":
    main()
