"""Pokazuje najbliższe fragmenty dla pytania: python -m app.search "czy zalanie jest objęte?" """

import sys

import psycopg

from app.config import DATABASE_URL
from app.llm import embed_texts

TOP_K = 5


def search(conn: psycopg.Connection, query_vector: list[float], k: int = TOP_K) -> list[tuple]:
    """Wiersze (source, page, content, podobieństwo cosinusowe), od najbliższego.
    Treść dostaje na początku tytuł sekcji: embedding go nie zawiera, ale model ma kontekst."""
    # ponytail: dokładne przeszukanie całej tabeli; indeks HNSW przy dziesiątkach tysięcy fragmentów
    return conn.execute(
        """
        SELECT source, page,
               CASE WHEN section = '' THEN content ELSE 'Sekcja: ' || section || E'\\n' || content END,
               1 - (embedding <=> %(query)s::vector) AS similarity
        FROM chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %(query)s::vector
        LIMIT %(k)s
        """,
        {"query": str(query_vector), "k": k},
    ).fetchall()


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
