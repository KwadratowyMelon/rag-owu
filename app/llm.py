"""Klient dowolnego API zgodnego z OpenAI: embeddingi i czat. README opisuje dostawców."""

import time

import httpx

from app.config import setting

DIMENSIONS = 1536  # tyle samo co kolumna w db/init.sql; zmiana wymaga przeliczenia wszystkiego
RETRIES = 4
MAX_WAIT = 60  # sekund; darmowe plany liczą limity tokenów na minutę


class LLMError(RuntimeError):
    """Błąd konfiguracji lub odpowiedzi API. Komunikat nigdy nie zawiera klucza."""


def api_key() -> str:
    key = setting("LLM_API_KEY")
    if not key:
        raise LLMError("Brak LLM_API_KEY (plik .env lub zmienna środowiskowa)")
    if not key.isascii() or any(char.isspace() for char in key):
        # bez tego błąd biblioteki HTTP mógłby wypisać klucz
        raise LLMError("LLM_API_KEY zawiera niedozwolone znaki")
    return key


def post(path: str, payload: dict, label: str) -> dict:
    for attempt in range(1, RETRIES + 1):
        try:
            response = httpx.post(
                setting("LLM_BASE_URL").rstrip("/") + path,
                headers={"Authorization": f"Bearer {api_key()}"},
                json=payload,
                timeout=120,
            )
        except httpx.HTTPError as exc:  # np. przekroczony czas: błąd jednego pytania nie przerywa całej oceny
            raise LLMError(f"{label}: {type(exc).__name__}") from None
        if response.status_code != 429 or attempt == RETRIES:
            break
        # Retry-After bywa zawyżony: FreeLLMAPI podaje najbliższy koniec blokady dowolnego modelu,
        # czasem za dobę. Limity na minutę mijają szybciej, więc czekamy najwyżej MAX_WAIT.
        # ponytail: proste czekanie; kolejka zadań, gdy dokumentów będą tysiące
        wait = min(float(response.headers.get("retry-after") or MAX_WAIT), MAX_WAIT)
        print(f"{label}: limit zapytań (429), czekam {wait:.0f} s")
        time.sleep(wait)
    if response.is_error:
        # bez treści "message": przy błędnym kluczu zawiera jego fragment
        try:
            code = response.json().get("error", {}).get("code")
        except ValueError:
            code = None
        hint = ": limit darmowego planu, spróbuj za kilka minut" if response.status_code == 429 else ""
        raise LLMError(f"{label}: HTTP {response.status_code} ({code}){hint}")
    return response.json()


def embed_texts(texts: list[str]) -> tuple[list[list[float]], int]:
    """Zwraca wektory w kolejności tekstów oraz liczbę zużytych tokenów (0, gdy API jej nie podaje)."""
    model = setting("EMBED_MODEL")
    # modele z MRL (OpenAI v3, Gemini) skracają wektor do żądanej długości
    body = post("/embeddings", {"model": model, "input": texts, "dimensions": DIMENSIONS}, f"Embeddingi ({model})")
    vectors = [item["embedding"] for item in sorted(body["data"], key=lambda item: item["index"])]
    if len(vectors) != len(texts) or any(len(vector) != DIMENSIONS for vector in vectors):
        raise LLMError(f"Embeddingi ({model}): zła liczba lub długość wektorów, oczekiwano {DIMENSIONS}")
    usage = body.get("usage") or {}
    return vectors, usage.get("total_tokens") or usage.get("prompt_tokens") or 0


def complete(messages: list[dict], model_setting: str = "CHAT_MODEL", **extra) -> dict:
    """Wiadomość asystenta z /chat/completions. model_setting: nazwa ustawienia z modelem,
    np. JUDGE_MODEL; extra: dodatkowe pola zapytania, np. tools dla agenta."""
    model = setting(model_setting)
    if not model:
        raise LLMError(f"Brak {model_setting} (plik .env lub zmienna środowiskowa)")
    payload = {"model": model, "temperature": 0, "max_tokens": int(setting("MAX_ANSWER_TOKENS")), "messages": messages, **extra}
    choice = post("/chat/completions", payload, f"Czat ({model})")["choices"][0]
    # ucięta odpowiedź nie ma cytatu albo końca: bez tego błędu udawałaby odmowę „Nie wiem”
    if choice.get("finish_reason") == "length":
        raise LLMError(f"Czat ({model}): odpowiedź ucięta po {payload['max_tokens']} tokenach, zwiększ MAX_ANSWER_TOKENS")
    message = choice["message"]
    if not (message.get("content") or "").strip() and not message.get("tool_calls"):
        raise LLMError(f"Czat ({model}): pusta odpowiedź")  # to też nie jest odmowa
    return message


def chat(system: str, user: str, model_setting: str = "CHAT_MODEL", **extra) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return complete(messages, model_setting, **extra).get("content") or ""
