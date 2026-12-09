import psycopg
import pytest

from app.config import DATABASE_URL
from app.ingest import SCHEMA


def vector(first: float, second: float) -> list[float]:
    return [first, second] + [0.0] * 1534


@pytest.fixture
def conn():
    # wymaga działającej bazy: docker compose up -d
    with psycopg.connect(DATABASE_URL) as connection:
        connection.execute(SCHEMA.read_text(encoding="utf-8"))
        connection.commit()
        # tymczasowa tabela przesłania prawdziwą "chunks" tylko w tym połączeniu
        connection.execute("CREATE TEMP TABLE chunks (LIKE public.chunks INCLUDING ALL)")
        yield connection
