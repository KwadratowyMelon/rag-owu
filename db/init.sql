-- Uruchamiane przy tworzeniu bazy i przez app.ingest, więc wszystko musi być "IF NOT EXISTS".
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source      text NOT NULL,  -- nazwa pliku
    page        int  NOT NULL,  -- numer strony w PDF, od 1
    chunk_index int  NOT NULL,  -- kolejność na stronie
    content     text NOT NULL,
    UNIQUE (source, page, chunk_index)
);

-- długość = DIMENSIONS w app/embed.py; NULL do czasu uruchomienia app.embed
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector(1536);

-- początek sekcji (tytuł i pierwsze zdania), w której zaczyna się fragment; widzi go model, ale nie wchodzi do embeddingu
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section text NOT NULL DEFAULT '';
