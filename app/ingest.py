"""Wczytuje PDF-y z data/ do tabeli chunks: python -m app.ingest"""

import re
import sys
from collections import Counter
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
SECTION_CHARS = 400  # początek sekcji (tytuł i pierwsze zdania), który dostają jej dalsze fragmenty
TITLE_SCALE = 1.5  # tytuł sekcji: czcionka co najmniej 1,5 raza większa niż tekst główny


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


def read_pages(path: Path) -> list[tuple[str, list[tuple[float, str]]]]:
    """Tekst każdej strony i jej kawałki tekstu z rozmiarem czcionki."""
    pages = []
    for page in PdfReader(path).pages:
        runs = []

        def visit(text, cm, tm, font, size, runs=runs):
            if text.strip():  # rozmiar na stronie = rozmiar fontu x skala macierzy tekstu
                runs.append((round(size * (tm[0] or 1), 1), " ".join(text.split())))

        pages.append((page.extract_text(visitor_text=visit), runs))
    return pages


def find_titles(runs: list[tuple[float, str]], body: float) -> list[str]:
    """Sąsiednie kawałki tej samej dużej czcionki sklejone w tytuły.
    Pomija numery rozdziałów i litery słownika, zdania wstępu (kropka na końcu) i akapity wprowadzające."""
    # ponytail: heurystyka pod PDF-y z tytułami większą czcionką; skany i jednolite PDF-y nie dostaną sekcji
    titles, current, current_size = [], [], None
    for size, text in runs + [(0.0, "")]:
        big = size >= TITLE_SCALE * body
        if big and size == current_size:
            current.append(text)
            continue
        title = " ".join(current)
        if sum(c.isalpha() for c in title) > 1 and len(title) <= 120 and not title.endswith("."):
            titles.append(title)
        current, current_size = ([text], size) if big else ([], None)
    return titles


def ingest_file(conn: psycopg.Connection, path: Path) -> tuple[int, int]:
    """Zastępuje fragmenty jednego pliku. Zwraca (fragmenty, strony bez tekstu). Commit po stronie wywołującego.
    Zapisuje początek sekcji, w której zaczyna się fragment, bo strona często zaczyna się w środku listy,
    a zasada dla całej listy (limit, „nie obejmujemy…”) stoi tylko w pierwszych zdaniach sekcji."""
    pages = read_pages(path)
    sizes = Counter()
    for _, runs in pages:
        for size, text in runs:
            sizes[size] += len(text)
    body = sizes.most_common(1)[0][0] if sizes else 0.0

    rows = []
    empty_pages = 0
    section = ""  # początek sekcji przechodzi na kolejne strony
    # ponytail: fragment nie przekracza granicy strony, dzięki temu źródło to zawsze jedna strona
    for page_no, (raw, runs) in enumerate(pages, start=1):
        text = clean_text(raw)
        marks, pos = [], 0  # (pozycja w tekście strony, początek sekcji)
        for title in find_titles(runs, body):
            found = text.find(title, pos)
            pos = found if found != -1 else len(text)
            opening = split_text(text[pos:], SECTION_CHARS, 0) or [title]
            marks.append((pos, opening[0] + " […]" * (len(opening) > 1)))
        pieces = split_text(text)
        empty_pages += not pieces
        offset = 0
        for i, piece in enumerate(pieces):
            offset = text.find(piece, offset)
            current = section
            for at, opening in marks:
                if at <= offset:
                    current = opening
            # tytuł tuż na początku (zwykle po nagłówku strony): fragment sam mówi, czego dotyczy
            if any(offset <= at < offset + 100 for at, _ in marks):
                current = ""
            rows.append((path.name, page_no, i, current, piece))
        if marks:
            section = marks[-1][1]
    if rows:  # plik bez tekstu nie kasuje tego, co już jest w bazie
        conn.execute("DELETE FROM chunks WHERE source = %s", (path.name,))
        conn.cursor().executemany(
            "INSERT INTO chunks (source, page, chunk_index, section, content) VALUES (%s, %s, %s, %s, %s)", rows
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
