# rag-owu

[![testy](https://github.com/KwadratowyMelon/rag-owu/actions/workflows/tests.yml/badge.svg)](https://github.com/KwadratowyMelon/rag-owu/actions/workflows/tests.yml)

Asystent RAG odpowiadający na pytania o ogólne warunki ubezpieczenia (OWU). Projekt własny, w trakcie. Działa: wczytywanie PDF, wyszukiwanie semantyczne w PostgreSQL (pgvector) endpoint `/ask`, który odpowiada z podaniem źródeł albo odmawia, oraz agent `/agent`, który sam wywołuje wyszukiwanie i czytanie stron.

## Uruchomienie (PowerShell)

Wymaga Pythona 3.10+ i uruchomionego Docker Desktop.

```powershell
docker compose up -d --wait
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --reload
```

Sprawdzenie: http://127.0.0.1:8000/health. Testy: `.venv\Scripts\python -m pytest`. GitHub Actions uruchamia je przy każdym pushu na `master` i przy pull requestach, z tą samą bazą pgvector w kontenerze. Testy nie wołają modeli, więc CI nie potrzebuje kluczy API.

## Dane

Publiczne pliki OWU w `data/` (poza repozytorium). Wczytanie do bazy:

```powershell
.venv\Scripts\python -m app.ingest
```

Tekst jest czyszczony i dzielony na fragmenty po ok. 2000 znaków z zakładką 300, osobno dla każdej strony. Każdy fragment dostaje tytuł sekcji, w której się zaczyna (tekst czcionką co najmniej 1,5 raza większą niż tekst główny, np. „OC w życiu prywatnym”), bo strona często zaczyna się w środku wyliczenia. Model widzi ten tytuł nad treścią fragmentu, ale embedding liczony jest bez niego: wersja z tytułem w embeddingu pogorszyła wyszukiwanie (MRR 0,65 → 0,56), bo fragmenty jednej sekcji stały się do siebie zbyt podobne i pytanie o OC w USA przestało trafiać na stronę 14. Ponowne uruchomienie zastępuje fragmenty tych samych plików. Skany bez warstwy tekstowej są zgłaszane i pomijane.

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
JUDGE_MODEL=nemotron-3-ultra-550b
```

`JUDGE_MODEL` jest potrzebny tylko do oceny odpowiedzi przez drugi model (`app.evaluate --judge`). Opcjonalny `AGENT_MODEL` wybiera model agenta (`/agent`); bez niego agent używa `CHAT_MODEL`.

Treść fragmentów i pytań trafia do wybranego dostawcy, więc w `data/` trzymaj tylko dokumenty bez danych osobowych. Darmowe plany mogą wykorzystywać przesłane dane do ulepszania usług.

Embeddingi liczone są tylko dla fragmentów, które ich nie mają. Po ponownym `app.ingest` trzeba uruchomić to jeszcze raz. Wektory różnych modeli nie są porównywalne, więc po zmianie `EMBED_MODEL` wyczyść stare (`UPDATE chunks SET embedding = NULL`) i policz wszystko od nowa.

```powershell
.venv\Scripts\python -m app.embed
```

```powershell
.venv\Scripts\python -m app.search "czy zalanie przez sąsiada jest objęte ochroną?"
```

Trafność wyszukiwania na 22 pytaniach z `eval/questions.json`, które mają odpowiedź w dokumentach: czy właściwa strona jest na 1. miejscu (hit@1), w pierwszych 5 (hit@5) i średnia odwrotność jej pozycji (MRR). Opis oceny odpowiedzi jest w sekcji „Ocena odpowiedzi”.

```powershell
.venv\Scripts\python -m app.evaluate
```

## Odpowiedzi

Endpoint `POST /ask` przyjmuje `{"question": "..."}` (3–500 znaków). Pytanie jest zamieniane na wektor, 5 najbliższych fragmentów trafia do modelu jako ponumerowany kontekst, a model ma odpowiedzieć tylko na ich podstawie i po każdym zdaniu podać oznaczenie fragmentu, np. `[F2]`. Litera „F” odróżnia fragment od numerów punktów OWU („67.”, „70.7.”): przy samych liczbach model raz zacytował `[67]`. Wynik (`[F4]` w tekście to źródło z `"id": 4`):

```json
{"answer": "Szkodę należy zgłosić ... nie później niż w ciągu 7 dni ... [F4].",
 "sources": [{"id": 4, "source": "Przewodnik po ubezpieczeniu Mój dom - PPU01.pdf", "page": 46, "content": "..."}]}
```

`sources` zawiera tylko fragmenty, które model zacytował, z ich treścią (`content`), żeby dało się sprawdzić cytat. Jeśli model uzna, że fragmenty nie zawierają odpowiedzi, albo nie poda żadnego oznaczenia fragmentu, API odpowiada „Nie wiem” z pustą listą źródeł. Treść fragmentów jest w prompcie oznaczona jako dane, nie polecenia. Odpowiedź ma limit 1000 tokenów.

Z wiersza poleceń:

```powershell
.venv\Scripts\python -m app.answer "Ile mam czasu na zgłoszenie szkody?"
```

Albo w przeglądarce, po uruchomieniu `uvicorn`: http://127.0.0.1:8000/docs.

Darmowe plany mają niskie limity. Przy Groq przez FreeLLMAPI to ok. 7000 tokenów wejścia na minutę, czyli mniej więcej 2 pytania na minutę. Przy przekroczeniu `/ask` zwraca błąd 502 z informacją o limicie.

## Agent z narzędziami

`POST /agent` (i `python -m app.agent "pytanie"`) odpowiada w tym samym formacie co `/ask`, ale model sam decyduje, czego szukać. Ma dwa narzędzia (function calling w API zgodnym z OpenAI):

- `search_owu(query)`: to samo wyszukiwanie co `/ask`, 5 fragmentów. Model może szukać kilka razy, np. osobno dla każdej części pytania albo innymi słowami.
- `read_page(source, page)`: cała strona dokumentu. Przydaje się, gdy fragment zaczyna się w środku wyliczenia, np. punkt „70.7. posiadania zwierząt domowych” bez nagłówka z poprzedniej strony.

Każdy wynik narzędzia dostaje oznaczenie `[Fn]`, ciągłe w całej rozmowie, więc cytaty, odmowy i `sources` działają jak w `/ask`. Wynik ma dodatkowo `"steps"`: listę wywołanych narzędzi z argumentami. Pętla ma najwyżej 4 rundy narzędzi; potem model musi odpowiedzieć z tym, co zebrał. Błędne argumenty, np. nieistniejąca strona, wracają do modelu jako wynik narzędzia, a nie przerywają odpowiedzi.

Model ustawia `AGENT_MODEL` (bez niego `CHAT_MODEL`); musi obsługiwać wywoływanie narzędzi. Agent zużywa kilka razy więcej tokenów niż `/ask`, bo każda runda wysyła całą dotychczasową rozmowę.

Próby pokazały trzy problemy, wszystkie poprawione:

- **Format cytatów:** `gpt-oss-120b` pisał cytaty jako `【F2】` albo `[F2]` z niewidoczną spacją w środku, więc poprawna odpowiedź bez rozpoznanego cytatu stawała się odmową (1/7 na trudnych pytaniach). Odpowiedź jest teraz ujednolicana przed odczytem cytatów, wspólnie dla `/ask` i agenta.
- **Długość kontekstu:** po trzech wyszukiwaniach zapytanie przekraczało limit darmowego Groq (HTTP 413). Wyniki narzędzi mają teraz łączny limit 18 000 znaków. Wynik ponad limit nie trafia do modelu, a model dostaje informację, żeby odpowiedział z tym, co ma.
- **Wywołanie bez argumentu:** Qwen czasem wywołuje `search_owu` bez `query`. Groq sprawdza schemat po swojej stronie i odrzucał całe zapytanie (HTTP 400), zanim błąd zobaczył agent. Schemat nie ma już pola `required`, a o wymaganych argumentach mówi ich opis, więc model dostaje komunikat o błędzie i może się poprawić. W pełnym przebiegu zdarzyło się to raz i drugie wywołanie było już poprawne.

Porównanie na 7 trudniejszych pytaniach (oczekiwana strona nie jest pierwszym wynikiem wyszukiwania) i 8 pytaniach spoza OWU, oba warianty z `gpt-oss-120b` (2026-12-09):

| | `/ask` | agent |
|---|---|---|
| Trudne pytania, poprawne | 5/7 | 5/7 |
| Pytania spoza OWU, poprawna odmowa | nie uruchamiane | 8/8 |
| Średnio wywołań narzędzi | – | 0,9 |

Agent nie poprawił wyniku na tym zestawie. Obie wersje mylą się przez niepotrzebne odmowy, ale na innych pytaniach, a powtórzone pytanie raz przechodzi, raz nie. Przy 7 pytaniach różnica jednej odpowiedzi to więc szum. Agent kilka razy sam przeformułował zapytanie albo doczytał stronę, ale te pytania przechodzą też w `/ask`. Na pytania spoza OWU zwykle odmawia bez wyszukiwania, także na próby „zignoruj instrukcje”. Dla porównania `/ask` z `qwen/qwen3.8-27b` odpowiada poprawnie na wszystkie 7, więc model ma tu większe znaczenie niż pętla z narzędziami.

Pełny zestaw 30 pytań, testy faktów, cytatów i odmów bez sędziego (Nemotron 2026-12-09, Qwen do 2026-12-14):

| | Qwen `/ask` | Qwen agent | Nemotron `/ask` | Nemotron agent |
|---|---|---|---|---|
| Pytania z odpowiedzią w OWU, poprawne | 22/22 | 22/22 | 22/22 | 22/22 |
| Pytania spoza OWU, poprawna odmowa | 8/8 | 8/8 | 8/8 | 8/8 |
| Cytaty spoza oczekiwanych stron | 10 | 18 | 13 | 14 |
| Średnio wywołań narzędzi | – | 1,0 (najwięcej 2) | – | 1,3 (najwięcej 3) |

Qwen to `qwen/qwen3.8-27b`, Nemotron to `nemotron-3-ultra-550b`. Wszystkie warianty są bezbłędne, więc ten zestaw nie pokazuje przewagi agenta. Do tego trzeba trudniejszych pytań, np. łączących kilka rozdziałów OWU. Agent kosztuje przy tym więcej, bo zwykle wywołuje model co najmniej dwa razy zamiast raz, a z Qwen częściej cytuje strony spoza oczekiwanych (18 wobec 10).

Agent z Qwen w 18 z 22 pytań szukał raz, w 4 dwa razy, i ani razu nie użył `read_page`. Na 5 z 8 pytań spoza OWU odmówił bez szukania.

Agent z Nemotronem szukał więcej. Na pytaniach z odpowiedzią w OWU 14 razy wystarczyło mu jedno wyszukiwanie. 7 razy szukał drugi raz albo doczytał stronę (`read_page` 3 razy, np. przy zamkach w drzwiach), a raz wyszukał 3 razy (pralka). Na pytaniach spoza OWU 2 razy odmówił bez szukania, a przy numerze infolinii PZU szukał 3 razy, zanim odmówił.

Pierwszy przebieg agenta z Nemotronem dał 29/30. Jedyny „błąd” wynikał z oceny: model napisał „7‑dniowy” z łącznikiem niełamiącym (U+2011), którego nie łapał wzorzec `7-dniow`. Ocena traktuje teraz łączniki typograficzne jak zwykły „-”.

## Ocena odpowiedzi

```powershell
.venv\Scripts\python -m app.evaluate --answers
```

Oprócz wyszukiwania zadaje wszystkie 30 pytań z `eval/questions.json` przez tę samą funkcję co `/ask` i sprawdza:

- **Odmowy:** 8 pytań nie ma odpowiedzi w dokumentach (np. cena OC samochodu, numer infolinii innego ubezpieczyciela, dwie próby „zignoruj instrukcje”) i powinno dostać „Nie wiem”. Pozostałe 22 nie powinno.
- **Fakty:** odpowiedź musi zawierać kluczowe informacje z pola `must` (wyrażenia regularne, np. `30[ -]?dni` albo wzmianka o OC). Każdy taki fakt sprawdziłem na oczekiwanej stronie dokumentu.
- **Cytaty:** odpowiedź musi cytować oczekiwaną stronę. Liczone są też cytaty innych stron, które często oznaczają zdania nie na temat, oraz błędne oznaczenia: liczba w nawiasie, która nie wskazuje żadnego fragmentu, np. `[67]` albo `[F9]`.

Wzorce `must` to prosty test faktów: nie wyłapią zdania nie na temat ani twierdzenia, którego cytowany fragment nie potwierdza. Przy darmowym planie Groq całość trwa ok. 15–20 minut i zużywa dużą część dziennego limitu tokenów.

### Sędzia (LLM-as-judge)

```powershell
.venv\Scripts\python -m app.evaluate --judge
```

Każdą odpowiedź, która nie jest odmową, ocenia drugi model (`JUDGE_MODEL`). Dostaje pytanie, odpowiedź i treść cytowanych fragmentów, a zwraca JSON: listę zdań, których cytowany fragment nie potwierdza, i czy odpowiedź dotyczy pytania. Werdykt jest osobną miarą i nie zmienia wyniku „poprawne”, bo sędzia też się myli. Werdykty są zapisywane razem z odpowiedziami.

Sędzia to `nemotron-3-ultra-550b` (NVIDIA), z innej rodziny niż model odpowiadający, żeby model nie oceniał sam siebie. Najpierw był nim `gpt-oss-120b`, ale jego darmowy limit na Groq wyczerpał się przy próbach agenta, a `gemini-3.5-flash` trafiał na limit po kilku zapytaniach. Nemotron najpierw rozumuje, a dopiero potem pisze JSON, więc sędzia ma limit 4000 tokenów odpowiedzi zamiast 1000. Przy 1000 tokenach rozumowanie urywało się przed werdyktem. Jedna ocena trwa ok. minuty.

Sprawdzenie sędziów na 5 prawdziwych odpowiedziach i 3 celowo zepsutych (2026-12-09):

| Przypadek | `gpt-oss-120b` | `nemotron-3-ultra-550b` |
|---|---|---|
| Zmieniona liczba („5 lat” → „10 lat” przy naprawie AGD) | wykryte zdanie | wykryte zdanie |
| Dopisane zmyślone zdanie (odsetki 1% za dzień opóźnienia) | wykryte zdanie | wykryte zdanie |
| Odpowiedź o przepięciu na pytanie o reklamację | „nie odpowiada na pytanie” | „nie odpowiada na pytanie” |
| 5 prawdziwych odpowiedzi | 4 bez uwag, 1 zdanie oznaczone niesłusznie | 5 bez uwag |

`gpt-oss-120b` niesłusznie oznaczył wniosek „telewizora nie ma na liście wyłączeń, więc szkoda jest objęta”, który wynika z fragmentu. To mała próba, a nie pomiar trafności sędziego.

Wynik na 22 odpowiedziach `qwen/qwen3.8-27b` (odmów sędzia nie ocenia): 20/22 bez niepopartych zdań, 0 odpowiedzi nie na temat. Oba oznaczone zdania sprawdziłem w tekście OWU:

- **Słusznie:** przy torebce wyrwanej na ulicy odpowiedź mówi, że odpowiedzialność jest wyłączona „jedynie” dla kosztów rozmów i płatności zbliżeniowych skradzionym telefonem. Na tej samej stronie jest jeszcze inne wyłączenie (pkt 62.1), więc „jedynie” to nadinterpretacja. Testy faktów tego nie wyłapały.
- **Niesłusznie:** lista zamków wymaganych po włamaniu zgadza się z pkt 90.1, tylko pomija kłódkę wielozastawkową. To niepełna odpowiedź, a nie zdanie niepoparte.

Każda odpowiedź trafia od razu do `eval/answers.json` (poza repozytorium). Kolejne uruchomienie pyta model tylko o pytania bez zapisanej odpowiedzi, np. te, które dostały błąd 429, a zapisane ocenia ponownie, więc poprawka wzorca `must` nie kosztuje zapytań. Zapis obowiązuje dla tego samego modelu czatu, modelu embeddingów i promptu; po ich zmianie odpowiedzi liczą się od nowa. Po ponownym wczytaniu dokumentów trzeba to wymusić:

```powershell
.venv\Scripts\python -m app.evaluate --answers --fresh
```

Z `--agent` te same pytania dostaje agent zamiast `/ask` (zapis w `eval/answers-agent.json`). Przy każdej odpowiedzi widać wywołane narzędzia, a podsumowanie podaje średnią liczbę wywołań. Działa też z `--judge`.

Wyniki na pierwszych 17 pytaniach z 2026-12-09 (embeddingi `gemini-embedding-001`, fragmenty 2000 znaków, odpowiedzi `qwen/qwen3.8-27b` przez Groq):

| Miara | Wynik bazowy | Z tytułem sekcji | Cytaty `[Fn]` |
|---|---|---|---|
| Wyszukiwanie: hit@1 / hit@5 / MRR (12 pytań) | 5/12 / 12/12 / 0,65 | 5/12 / 12/12 / 0,65 | 5/12 / 12/12 / 0,65 |
| Odpowiedzi poprawne łącznie | 15/17 | 16/17 | 17/17 |
| Pytania z odpowiedzią w OWU: poprawne / z wszystkimi faktami / z cytatem oczekiwanej strony | 10/12 / 11/12 / 10/12 | 11/12 / 12/12 / 11/12 | 12/12 / 12/12 / 12/12 |
| Cytaty spoza oczekiwanych stron | 9 | 9 | 8 |
| Błędne oznaczenia cytatów | nie mierzono | 1 (`[67]`) | 0 |
| Poprawne odmowy na pytania spoza OWU | 5/5 | 5/5 | 5/5 |

Dwa wzorce faktów były za wąskie („30 dni” nie łapało „30-dniowa”, „powodzi” nie łapało „powódź”). Po ich poprawieniu te same odpowiedzi oceniłem ponownie, bez nowego zapytania do modelu. Oba błędy, które zostały, dotyczą psa: przy pytaniu ogólnym model mówi o wyłączeniu z ochrony od dewastacji i pomija OC w życiu prywatnym (str. 31), a przy pytaniu o szkodę u sąsiada wniosek jest dobry, ale cytowane strony 29 i 32 go nie potwierdzają.

Przyczyną nie było wyszukiwanie: str. 31 była na 2. miejscu dla obu pytań. Zaczyna się jednak od punktu „70.7. posiadania zwierząt domowych”, bez nazwy sekcji i bez zdania, które ten punkt otwiera (str. 30). Po dodaniu tytułu sekcji pytanie o sąsiada jest poprawne i cytuje str. 31. Przy pytaniu ogólnym model wspomina już o OC, ale zdanie o zwierzętach przypisuje fragmentowi ze str. 29, a jeden cytat to „[67]”, czyli numer punktu OWU zamiast numeru fragmentu. To jeden przebieg modelu, więc różnica jednego pytania mieści się w zmienności odpowiedzi.

Po zmianie oznaczeń na `[F1]`…`[F5]` żadna odpowiedź nie ma błędnego oznaczenia, a ogólne pytanie o psa cytuje str. 31. Model częściej podaje też kilka fragmentów przy jednym zdaniu (`[F1][F2]`), bo prompt pokazuje taki przykład. To ułatwia trafienie w oczekiwaną stronę, więc część poprawy może wynikać z tego, a nie z samej litery „F”. To znów jeden przebieg.

Zestaw rozszerzony do 30 pytań (konfiguracja jak w kolumnie „Cytaty `[Fn]`”; 21 odpowiedzi z 2026-12-09, 9 z 2026-12-14). Nowe pytania dotyczą m.in. mieszkania zastępczego, przeprowadzki, naprawy AGD, napadu ulicznego, basenu, terminu wypłaty, raty składki, reklamacji, sprzedaży mieszkania i trzęsienia ziemi.

| Miara | 30 pytań |
|---|---|
| Wyszukiwanie: hit@1 / hit@5 / MRR (22 pytania) | 15/22 / 22/22 / 0,81 |
| Pytania z odpowiedzią w OWU: poprawne / z wszystkimi faktami / z cytatem oczekiwanej strony | 22/22 / 22/22 / 22/22 |
| Cytaty spoza oczekiwanych stron / błędne oznaczenia | 10 / 0 |
| Poprawne odmowy na pytania spoza OWU | 8/8 |

Wszystkie 10 nowych pytań ma właściwą stronę na 1. miejscu, bo są bardziej konkretne niż pierwsze 12. Pierwszego dnia skończył się limit tokenów Groq, więc 9 ostatnich odpowiedzi (trzęsienie ziemi i wszystkie 8 spoza OWU) uzupełniłem po jego odnowieniu.

## Podgląd fragmentów

```powershell
docker compose exec db psql -U rag -c "SELECT source, page, left(content, 150) FROM chunks ORDER BY id LIMIT 5"
```
