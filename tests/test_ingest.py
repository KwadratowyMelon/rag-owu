import psycopg

from app import ingest
from app.config import DATABASE_URL
from app.ingest import SCHEMA, clean_text, ingest_file, split_text


def make_pdf(pages: list[str | tuple[str, str]]) -> bytes:
    """Najprostszy PDF z jedną linią tekstu ASCII na stronę; krotka (tytuł, tekst) daje tytuł czcionką 24."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {len(pages)} /Kids [{kids}] >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        if isinstance(text, tuple):
            stream = f"BT /F1 24 Tf 50 800 Td ({text[0]}) Tj /F1 12 Tf 0 -30 Td ({text[1]}) Tj ET"
        else:
            stream = f"BT /F1 12 Tf 50 800 Td ({text}) Tj ET" if text else ""
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def test_clean_text():
    assert clean_text("ubezpie-\nczenie\x00  od\n\nognia") == "ubezpieczenie od ognia"
    assert clean_text("Bielsko-\nBiała, 2020-\n2021") == "Bielsko- Biała, 2020- 2021"


def test_split_text_keeps_every_word_and_overlaps():
    words = [f"słowo{i}" for i in range(500)]
    chunks = split_text(" ".join(words), size=200, overlap=50)

    assert all(len(chunk) <= 200 for chunk in chunks)
    assert {word for chunk in chunks for word in chunk.split()} == set(words)  # nic nie zginęło ani nie pękło
    for previous, following in zip(chunks, chunks[1:]):
        assert following.split()[0] in previous.split()


def test_split_text_edge_cases():
    assert split_text("") == []
    assert split_text("krótki tekst") == ["krótki tekst"]
    assert split_text("x" * 25, size=10, overlap=3) == ["x" * 10, "x" * 10, "x" * 5]


def test_ingest_file(tmp_path):
    # wymaga działającej bazy: docker compose up -d
    path = tmp_path / "test-ingest.pdf"
    path.write_bytes(make_pdf(["Zakres ochrony obejmuje pozar", "", "Wylaczenia"]))

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
        assert ingest_file(conn, path) == (2, 1)
        ingest_file(conn, path)  # ponowne wczytanie nie dubluje
        rows = conn.execute(
            "SELECT page, content FROM chunks WHERE source = %s ORDER BY page", (path.name,)
        ).fetchall()
        conn.rollback()  # test nie zostawia śladów w bazie

    assert rows == [(1, "Zakres ochrony obejmuje pozar"), (3, "Wylaczenia")]


def test_ingest_file_adds_section_opening(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "SECTION_CHARS", 20)
    path = tmp_path / "test-sekcje.pdf"
    pages = [("Pozar", "Obejmujemy ogien i dym"), "70.7. posiadania psa", ("Wstep do rozdzialu.", "dalej")]
    path.write_bytes(make_pdf(pages))

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
        ingest_file(conn, path)
        rows = conn.execute(
            "SELECT section, content FROM chunks WHERE source = %s ORDER BY page", (path.name,)
        ).fetchall()
        conn.rollback()

    assert rows == [
        ("", "Pozar Obejmujemy ogien i dym"),  # fragment zaczyna się od tytułu
        ("Pozar Obejmujemy […]", "70.7. posiadania psa"),  # początek sekcji z poprzedniej strony
        ("Pozar Obejmujemy […]", "Wstep do rozdzialu. dalej"),  # zdanie z kropką to nie tytuł
    ]
