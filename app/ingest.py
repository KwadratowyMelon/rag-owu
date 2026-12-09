"""Wczytuje PDF-y z data/ do tabeli chunks: python -m app.ingest"""

import re
import sys
from pathlib import Path

import psycopg
from pypdf import PdfReader

from app.config import DATABASE_URL, ROOT

DATA_DIR = ROOT / "data"
SCHEMA = ROOT / "db" / "init.sql"

# ponytail: rozmiar liczony w znakach (ok. 600-700 tokenów po polsku, szacunek).
# Do strojenia na zestawie testowym; tiktoken, jeśli potrzebny będzie dokładny limit tokenów.
CHUNK_CHARS = 2000
OVERLAP_CHARS = 300


def clean_text(raw: str) -> str:
    text = raw.replace("\x00", "")  # PostgreSQL nie przyjmuje NUL w tekście
    # sklejenie wyrazów przeniesionych do nowej linii: "ubezpie-\nczenie"
    text = re.sub(r"(?<=[^\W\d_])-[ \t]*\n\s*(?=[a-ząćęłńóśźż])", "", text)
    return " ".join(text.split())


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Tnie na granicach słów; kolejny fragment powtarza ok. `overlap` znaków poprzedniego."""
    chunks = []
    start = 0
    while len(text) - start > size:
        end = text.rfind(" ", start, start + size + 1)
        if end <= start:  # słowo dłuższe niż cały fragment
            end = start + size
        chunks.append(text[start:end].strip())
        space = text.find(" ", max(start + 1, end - overlap), end)
        start = space + 1 if space != -1 else end
    if rest := text[start:].strip():
        chunks.append(rest)
    return chunks


def ingest_file(conn: psycopg.Connection, path: Path) -> tuple[int, int]:
    """Zastępuje fragmenty jednego pliku. Zwraca (fragmenty, strony bez tekstu). Commit po stronie wywołującego."""
    rows = []
    empty_pages = 0
    # ponytail: fragment nie przekracza granicy strony, dzięki temu źródło to zawsze jedna strona
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        pieces = split_text(clean_text(page.extract_text()))
        empty_pages += not pieces
        rows += [(path.name, page_no, i, piece) for i, piece in enumerate(pieces)]
    if rows:  # plik bez tekstu nie kasuje tego, co już jest w bazie
        conn.execute("DELETE FROM chunks WHERE source = %s", (path.name,))
        conn.cursor().executemany(
            "INSERT INTO chunks (source, page, chunk_index, content) VALUES (%s, %s, %s, %s)", rows
        )
    return len(rows), empty_pages


def main() -> None:
    files = sorted(DATA_DIR.glob("*.pdf"))
    if not files:
        sys.exit(f"Brak plików PDF w {DATA_DIR}")
    failed = False
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
        conn.commit()
        for path in files:
            try:
                count, empty_pages = ingest_file(conn, path)
                conn.commit()
            except Exception as exc:  # jeden uszkodzony plik nie zatrzymuje pozostałych
                conn.rollback()
                failed = True
                print(f"{path.name}: BŁĄD {type(exc).__name__}: {exc}")
                continue
            if count:
                print(f"{path.name}: {count} fragmentów, stron bez tekstu: {empty_pages}")
            else:
                failed = True
                print(f"{path.name}: brak tekstu (skan?), nic nie zapisano")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
