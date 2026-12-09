import pytest

from app.embed import embed_missing
from app.evaluate import first_hit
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

    results = search(conn, vector(0.2, 1), k=2)
    assert [content for _, _, content, _ in results] == ["zalanie", "pożar"]
    assert results[0][3] == pytest.approx(0.98, abs=0.01)
