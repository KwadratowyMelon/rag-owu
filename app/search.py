"""Pokazuje najbliższe fragmenty dla pytania: python -m app.search "czy zalanie jest objęte?" """

import math
import re
import sys

import psycopg

from app.config import DATABASE_URL
from app.llm import embed_texts

TOP_K = 5
CONTENT = "CASE WHEN section = '' THEN content ELSE 'Sekcja: ' || section || E'\\n' || content END"


def stems(text: str) -> set[str]:
    # ponytail: początek słowa, najwyżej 5 liter, bez ostatniej („ugoda”, „ugody” → „ugod”) zamiast lematyzacji;
    # polski słownik, gdy to za mało
    return {word[: min(5, len(word) - 1)] for word in re.findall(r"\w{4,}", text.lower())}


def search(conn: psycopg.Connection, query_vector: list[float], k: int = TOP_K, query: str = "") -> list[tuple]:
    """Wiersze (source, page, content, podobieństwo cosinusowe), od najbliższego.
    Treść zaczyna się od początku sekcji: embedding go nie zawiera, ale model ma kontekst.
    Z tekstem zapytania kolejność łączy podobieństwo ze wspólnymi słowami (reciprocal rank fusion, słowa z wagą 0,5).
    Podaje go tylko agent: jego zapytania to słowa kluczowe, a przy zalaniu sąsiada str. 47 o ugodzie była
    dopiero 5. w wyszukiwaniu semantycznym. Dla całych pytań klienta (/ask, ocena) wyniki były gorsze."""
    # ponytail: dokładne przeszukanie i słowa liczone w Pythonie dla całej tabeli; indeks HNSW i tsvector przy dziesiątkach tysięcy fragmentów
    rows = conn.execute(
        f"""
        SELECT source, page, {CONTENT},
               1 - (embedding <=> %(query)s::vector) AS similarity
        FROM chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %(query)s::vector
        """,
        {"query": str(query_vector)},
    ).fetchall()
    if not query:
        return rows[:k]
    found = [stems(row[2]) for row in rows]
    # rzadkie słowa ważą więcej: „ubezpieczenie” czy „szkoda” są prawie w każdym fragmencie
    weight = {word: math.log(len(rows) / (1 + sum(word in f for f in found))) for word in stems(query)}
    by_words = sorted(range(len(rows)), key=lambda i: -sum(w for word, w in weight.items() if word in found[i]))
    score = [1 / (60 + i) for i in range(len(rows))]
    for rank, i in enumerate(by_words):
        score[i] += 0.5 / (60 + rank)
    return [rows[i] for i in sorted(range(len(rows)), key=lambda i: -score[i])[:k]]


def find_points(conn: psycopg.Connection, query: str) -> list[tuple]:
    """Wiersze (source, page, content) z punktami OWU, których numer jest w zapytaniu, np. „30.2”.
    Wyszukiwanie semantyczne słabo rozróżnia numery, a OWU odsyła nimi do limitów w innych rozdziałach."""
    # ponytail: tylko punkty z wyliczeń („• 30.2.”); same numery ustępów („46.”) łatwo pomylić z kwotą lub liczbą dni
    rows = []
    for number in dict.fromkeys(re.findall(r"\b\d+\.\d+\b", query)):
        pattern = r"•\s*" + number.replace(".", r"\s*\.\s*") + r"\s*\."  # PDF ma też zapis „• 57. 2 .”
        rows += conn.execute(
            f"SELECT source, page, {CONTENT} FROM chunks WHERE content ~ %s ORDER BY source, page, chunk_index LIMIT 1",
            (pattern,),
        ).fetchall()
    return rows


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit('Użycie: python -m app.search "pytanie"')
    [vector], _ = embed_texts([question])
    with psycopg.connect(DATABASE_URL) as conn:
        results = search(conn, vector)
    if not results:
        sys.exit("Brak fragmentów z embeddingami, uruchom najpierw: python -m app.embed")
    for source, page, content, similarity in results:
        print(f"\n[{similarity:.3f}] {source}, str. {page}\n{content[:300]}")


if __name__ == "__main__":
    main()
