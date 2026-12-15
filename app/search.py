"""Pokazuje najbliższe fragmenty dla pytania: python -m app.search "czy zalanie jest objęte?" """

import re
import sys

import psycopg

from app.config import DATABASE_URL
from app.llm import embed_texts

TOP_K = 5
CONTENT = "CASE WHEN section = '' THEN content ELSE 'Sekcja: ' || section || E'\\n' || content END"


def search(conn: psycopg.Connection, query_vector: list[float], k: int = TOP_K) -> list[tuple]:
    """Wiersze (source, page, content, podobieństwo cosinusowe), od najbliższego.
    Treść zaczyna się od początku sekcji: embedding go nie zawiera, ale model ma kontekst."""
    # ponytail: dokładne przeszukanie całej tabeli; indeks HNSW przy dziesiątkach tysięcy fragmentów
    return conn.execute(
        f"""
        SELECT source, page, {CONTENT},
               1 - (embedding <=> %(query)s::vector) AS similarity
        FROM chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %(query)s::vector
        LIMIT %(k)s
        """,
        {"query": str(query_vector), "k": k},
    ).fetchall()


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
