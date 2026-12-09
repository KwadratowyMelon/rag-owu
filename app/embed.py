"""Liczy embeddingi dla fragmentów, które ich nie mają: python -m app.embed"""

from collections.abc import Callable

import psycopg

from app.config import DATABASE_URL
from app.ingest import SCHEMA
from app.llm import embed_texts

BATCH = 20  # ok. 13 tys. tokenów: darmowy plan Gemini odrzuca duże partie (limit tokenów na minutę)

Embed = Callable[[list[str]], tuple[list[list[float]], int]]


def embed_missing(conn: psycopg.Connection, embed: Embed = embed_texts) -> tuple[int, int]:
    """Zwraca (liczbę uzupełnionych fragmentów, zużyte tokeny)."""
    rows = conn.execute("SELECT id, content FROM chunks WHERE embedding IS NULL ORDER BY id").fetchall()
    tokens = 0
    for start in range(0, len(rows), BATCH):
        batch = rows[start : start + BATCH]
        vectors, used = embed([content for _, content in batch])
        conn.cursor().executemany(
            "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
            [(str(vector), chunk_id) for vector, (chunk_id, _) in zip(vectors, batch)],
        )
        conn.commit()  # opłacone embeddingi zostają, nawet jeśli następna partia się nie uda
        tokens += used
    return len(rows), tokens


def main() -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
        conn.commit()
        count, tokens = embed_missing(conn)
    print(f"Uzupełniono {count} fragmentów, zużyte tokeny: {tokens}")


if __name__ == "__main__":
    main()
