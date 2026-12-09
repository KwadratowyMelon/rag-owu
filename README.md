# rag-owu

Asystent RAG odpowiadający na pytania o ogólne warunki ubezpieczenia (OWU). Projekt własny, w trakcie. Działa: wczytywanie PDF, wyszukiwanie semantyczne w PostgreSQL (pgvector) i endpoint `/ask`, który odpowiada z podaniem źródeł albo odmawia.

## Uruchomienie (PowerShell)

Wymaga Pythona 3.10+ i uruchomionego Docker Desktop.

```powershell
docker compose up -d --wait
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --reload
```

Sprawdzenie: http://127.0.0.1:8000/health. Testy: `.venv\Scripts\python -m pytest`.

## Dane

Publiczne pliki OWU w `data/` (poza repozytorium). Wczytanie do bazy:

```powershell
.venv\Scripts\python -m app.ingest
```

Tekst jest czyszczony i dzielony na fragmenty po ok. 2000 znaków z zakładką 300, osobno dla każdej strony. Ponowne uruchomienie zastępuje fragmenty tych samych plików. Skany bez warstwy tekstowej są zgłaszane i pomijane.

## Dostawca modeli

Embeddingi i odpowiedzi pochodzą z dowolnego API zgodnego z OpenAI (`/embeddings`, `/chat/completions`), ustawianego w pliku `.env` w głównym folderze. Plik nie trafia do repozytorium. Wektory mają zawsze 1536 wymiarów (parametr `dimensions`).

| Wariant | `LLM_BASE_URL` | `EMBED_MODEL` | `CHAT_MODEL` | `LLM_API_KEY` |
|---|---|---|---|---|
| OpenAI (płatny) | pomiń | pomiń | np. model z rodziny GPT | klucz OpenAI |
| Gemini bezpośrednio (darmowy plan) | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-embedding-001` | model Gemini | klucz z Google AI Studio |
| Lokalny [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi) | `http://127.0.0.1:3001/v1` | `gemini-embedding-001` | np. `qwen/qwen3.8-27b` | klucz FreeLLMAPI |

```
LLM_BASE_URL=http://127.0.0.1:3001/v1
EMBED_MODEL=gemini-embedding-001
CHAT_MODEL=qwen/qwen3.8-27b
LLM_API_KEY=twój-klucz
```

Treść fragmentów i pytań trafia do wybranego dostawcy, więc w `data/` trzymaj tylko dokumenty bez danych osobowych. Darmowe plany mogą wykorzystywać przesłane dane do ulepszania usług.

Embeddingi liczone są tylko dla fragmentów, które ich nie mają. Po ponownym `app.ingest` trzeba uruchomić to jeszcze raz. Wektory różnych modeli nie są porównywalne, więc po zmianie `EMBED_MODEL` wyczyść stare (`UPDATE chunks SET embedding = NULL`) i policz wszystko od nowa.

```powershell
.venv\Scripts\python -m app.embed
```

```powershell
.venv\Scripts\python -m app.search "czy zalanie przez sąsiada jest objęte ochroną?"
```

Trafność na 10 pytaniach z `eval/questions.json`: czy właściwa strona jest na 1. miejscu (hit@1), w pierwszych 5 (hit@5) i średnia odwrotność jej pozycji (MRR). Wynik bazowy (gemini-embedding-001, fragmenty 2000 znaków): hit@1 4/10, hit@5 10/10, MRR 0,63.

```powershell
.venv\Scripts\python -m app.evaluate
```

## Odpowiedzi

Endpoint `POST /ask` przyjmuje `{"question": "..."}` (3–500 znaków). Pytanie jest zamieniane na wektor, 5 najbliższych fragmentów trafia do modelu jako ponumerowany kontekst, a model ma odpowiedzieć tylko na ich podstawie i po każdym zdaniu podać numer fragmentu, np. `[2]`. Wynik:

```json
{"answer": "Szkodę należy zgłosić ... nie później niż w ciągu 7 dni ... [4].",
 "sources": [{"id": 4, "source": "Przewodnik po ubezpieczeniu Mój dom - PPU01.pdf", "page": 46}]}
```

`sources` zawiera tylko fragmenty, które model zacytował. Jeśli model uzna, że fragmenty nie zawierają odpowiedzi, albo nie poda żadnego numeru fragmentu, API odpowiada „Nie wiem” z pustą listą źródeł. Treść fragmentów jest w prompcie oznaczona jako dane, nie polecenia. Odpowiedź ma limit 1000 tokenów.

Z wiersza poleceń:

```powershell
.venv\Scripts\python -m app.answer "Ile mam czasu na zgłoszenie szkody?"
```

Albo w przeglądarce, po uruchomieniu `uvicorn`: http://127.0.0.1:8000/docs.

Darmowe plany mają niskie limity. Przy Groq przez FreeLLMAPI to ok. 7000 tokenów wejścia na minutę, czyli mniej więcej 2 pytania na minutę. Przy przekroczeniu `/ask` zwraca błąd 502 z informacją o limicie.

## Podgląd fragmentów

```powershell
docker compose exec db psql -U rag -c "SELECT source, page, left(content, 150) FROM chunks ORDER BY id LIMIT 5"
```
