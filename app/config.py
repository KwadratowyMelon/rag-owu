"""Ustawienia: zmienna środowiskowa, potem plik .env w głównym folderze, potem wartość domyślna."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "DATABASE_URL": "postgresql://rag:rag@127.0.0.1:5432/rag",
    "LLM_BASE_URL": "https://api.openai.com/v1",
    "EMBED_MODEL": "text-embedding-3-small",
    # limit długości odpowiedzi: koszt, a w darmowych planach także rezerwacja limitu tokenów na minutę
    "MAX_ANSWER_TOKENS": "1000",
    # agent, łączna długość wyników narzędzi, ok. 6000 tokenów: darmowy Groq odrzuca zapytania powyżej
    # ok. 8000 tokenów (HTTP 413). Jedno wywołanie narzędzia dostaje najwyżej połowę, więc mieszczą się co najmniej dwa
    "MAX_TOOL_CHARS": "18000",
}


def setting(name: str) -> str:
    value = os.getenv(name, "")
    env_file = ROOT / ".env"
    if not value and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, _, raw = line.partition("=")
            if key.strip() == name:
                value = raw.strip().strip("\"'")
    return value or DEFAULTS.get(name, "")


DATABASE_URL = setting("DATABASE_URL")
