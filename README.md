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

Tekst jest czyszczony i dzielony na fragmenty po ok. 2000 znaków z zakładką 300, osobno dla każdej strony. Każdy fragment dostaje początek sekcji, w której się zaczyna: jej tytuł (tekst czcionką co najmniej 1,5 raza większą niż tekst główny, np. „OC w życiu prywatnym”) i ok. 400 pierwszych znaków. Strona często zaczyna się w środku wyliczenia, a warunki całego wyliczenia, np. odwołanie do limitu w innym punkcie, stoją w jego pierwszym zdaniu. Model widzi ten początek nad treścią fragmentu, ale embedding liczony jest bez niego: wersja z tytułem w embeddingu pogorszyła wyszukiwanie (MRR 0,65 → 0,56), bo fragmenty jednej sekcji stały się do siebie zbyt podobne i pytanie o OC w USA przestało trafiać na stronę 14. Ponowne uruchomienie zastępuje fragmenty tych samych plików. Skany bez warstwy tekstowej są zgłaszane i pomijane.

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

Dwa limity mają wartości dobrane do darmowego planu Groq. Przy innym dostawcy warto je zwiększyć:

- `MAX_ANSWER_TOKENS` (domyślnie 1000): długość odpowiedzi. Modele rozumujące potrzebują więcej, np. 4000 dla Nemotrona. Odpowiedź ucięta przez ten limit jest błędem, a nie odmową.
- `MAX_TOOL_CHARS` (domyślnie 18000): łączna długość wyników narzędzi agenta. Jedno wywołanie narzędzia dostaje najwyżej połowę, więc mieszczą się co najmniej dwa wyszukiwania.

Treść fragmentów i pytań trafia do wybranego dostawcy, więc w `data/` trzymaj tylko dokumenty bez danych osobowych. Darmowe plany mogą wykorzystywać przesłane dane do ulepszania usług.

`gemini-embedding-2` wymaga, żeby zadanie było dopisane do tekstu: `task: search result | query: ` przed pytaniem i `title: none | text: ` przed fragmentem ([dokumentacja Google](https://ai.google.dev/gemini-api/docs/embeddings)). Aplikacja tego nie robi, więc domyślnym modelem zostaje `gemini-embedding-001`. Porównanie na tych samych pytaniach (2026-12-14):

| Embeddingi | hit@1 / hit@5 / MRR, 23 zwykłe pytania | Pytania łączące rozdziały, wszystkie strony w top 5 |
|---|---|---|
| `gemini-embedding-001` | 15/23 / 23/23 / 0,80 | 7/11 |
| `gemini-embedding-2` | 11/23 / 17/23 / 0,61 | 5/11 |
| `gemini-embedding-2` z dopisanym zadaniem | 15/23 / 22/23 / 0,77 | 8/11 |

Sama zmiana nazwy modelu na nowszy pogorszyłaby więc wyszukiwanie.

Embeddingi liczone są tylko dla fragmentów, które ich nie mają. Po ponownym `app.ingest` trzeba uruchomić to jeszcze raz. Wektory różnych modeli nie są porównywalne, więc po zmianie `EMBED_MODEL` wyczyść stare (`UPDATE chunks SET embedding = NULL`) i policz wszystko od nowa.

```powershell
.venv\Scripts\python -m app.embed
```

```powershell
.venv\Scripts\python -m app.search "czy zalanie przez sąsiada jest objęte ochroną?"
```

Trafność wyszukiwania na 34 pytaniach z `eval/questions.json`, które mają odpowiedź w dokumentach: czy właściwa strona jest na 1. miejscu (hit@1), w pierwszych 5 (hit@5) i średnia odwrotność jej pozycji (MRR). Dla pytań łączących rozdziały: czy w pierwszych 5 są wszystkie potrzebne strony. Opis oceny odpowiedzi jest w sekcji „Ocena odpowiedzi”.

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

- `search_owu(query)`: to samo wyszukiwanie co `/ask`, 5 fragmentów. Model może szukać kilka razy, np. osobno dla każdej części pytania albo innymi słowami. Jeśli zapytanie zawiera numer punktu, np. „30.2”, na początku wyników jest fragment z tym punktem, znaleziony wyszukiwaniem tekstowym: embeddingi słabo rozróżniają numery.
- `read_page(source, page)`: cała strona dokumentu. Przydaje się, gdy fragment zaczyna się w środku wyliczenia, np. punkt „70.7. posiadania zwierząt domowych” bez nagłówka z poprzedniej strony.

Każdy wynik narzędzia dostaje oznaczenie `[Fn]`, ciągłe w całej rozmowie, więc cytaty, odmowy i `sources` działają jak w `/ask`. Wynik ma dodatkowo `"steps"`: listę wywołanych narzędzi z argumentami. Pętla ma najwyżej 4 rundy narzędzi; potem model musi odpowiedzieć z tym, co zebrał. Błędne argumenty, np. nieistniejąca strona, wracają do modelu jako wynik narzędzia, a nie przerywają odpowiedzi.

Model ustawia `AGENT_MODEL` (bez niego `CHAT_MODEL`); musi obsługiwać wywoływanie narzędzi. Agent zużywa kilka razy więcej tokenów niż `/ask`, bo każda runda wysyła całą dotychczasową rozmowę.

Próby pokazały siedem problemów, wszystkie poprawione:

- **Format cytatów:** `gpt-oss-120b` pisał cytaty jako `【F2】` albo `[F2]` z niewidoczną spacją w środku, więc poprawna odpowiedź bez rozpoznanego cytatu stawała się odmową (1/7 na trudnych pytaniach). Odpowiedź jest teraz ujednolicana przed odczytem cytatów, wspólnie dla `/ask` i agenta.
- **Długość kontekstu:** po trzech wyszukiwaniach zapytanie przekraczało limit darmowego Groq (HTTP 413). Wyniki narzędzi mają teraz łączny limit 18 000 znaków. Z wyniku, który się nie mieści, model dostaje tyle całych fragmentów, ile się zmieści, i informację, że resztę pominięto. Fragment, który już dostał, wraca tylko jako oznaczenie `[Fn]`, bez treści.
- **Wywołanie bez argumentu:** Qwen czasem wywołuje `search_owu` bez `query`. Groq sprawdza schemat po swojej stronie i odrzucał całe zapytanie (HTTP 400), zanim błąd zobaczył agent. Schemat nie ma już pola `required`, a o wymaganych argumentach mówi ich opis, więc model dostaje komunikat o błędzie i może się poprawić. W pełnym przebiegu zdarzyło się to raz i drugie wywołanie było już poprawne.
- **Ucięta odpowiedź udawała odmowę:** Nemotron najpierw rozumuje i czasem zużywał na to cały limit 1000 tokenów. Tekst bez cytatu zamieniał się wtedy w „Nie wiem”, także w `/ask`. Teraz ucięta odpowiedź jest błędem, a limit to ustawienie `MAX_ANSWER_TOKENS`.
- **Inne zapisy cytatu:** Nemotron pisał też `[F2, pkt 70.7]`, a `gpt-oss-120b` `[ F4 ]`, więc poprawne cytaty ginęły. Oba zapisy, podobnie jak `[F1, F2]`, są teraz rozpoznawane.
- **Pusta odpowiedź po limicie rund:** po 4. rundzie model nie może już wywołać narzędzia, ale często chciał szukać dalej i zwracał pusty tekst, który stawał się odmową. Samo `tool_choice: "none"` nie wystarcza, więc model dostaje teraz wiadomość, że ma odpowiedzieć na podstawie zebranych wyników i powiedzieć, czego w nich brakuje. Pusta odpowiedź jest błędem, a nie odmową. Na 8 pytań spoza OWU agent z Nemotronem po tej zmianie nadal odmawia.
- **Odwołanie do limitu w innym punkcie:** we wszystkich 6 przebiegach agent z Nemotronem napisał, że wynajem mieszkania zastępczego nie ma limitu kwotowego, a jest to 20% sumy ubezpieczenia (pkt 30.2, str. 18). Str. 25 z opisem mieszkania zaczyna się w środku wyliczenia, a zdanie „Chronimy je do wysokości sumy ubezpieczenia i określonego w ustępie 30.2. limitu…” jest na str. 24. Samo polecenie w prompcie, żeby szukać takich odwołań, nie pomogło (0 z 3). Pomogły trzy zmiany razem: początek sekcji nad fragmentem (agent widzi odwołanie), wyszukiwanie po numerze punktu (znajduje pkt 30.2) i oszczędniejszy limit wyników (drugie wyszukiwanie mieści się w 18 000 znaków). Po nich agent podał 20%, czyli 80 000 zł, w każdym z 4 przebiegów (wyniki niżej).

Porównanie na 7 trudniejszych pytaniach (oczekiwana strona nie jest pierwszym wynikiem wyszukiwania) i 8 pytaniach spoza OWU, oba warianty z `gpt-oss-120b` (2026-12-09):

| | `/ask` | agent |
|---|---|---|
| Trudne pytania, poprawne | 5/7 | 5/7 |
| Pytania spoza OWU, poprawna odmowa | nie uruchamiane | 8/8 |
| Średnio wywołań narzędzi | – | 0,9 |

Agent nie poprawił wyniku na tym zestawie. Obie wersje mylą się przez niepotrzebne odmowy, ale na innych pytaniach, a powtórzone pytanie raz przechodzi, raz nie. Przy 7 pytaniach różnica jednej odpowiedzi to więc szum. Agent kilka razy sam przeformułował zapytanie albo doczytał stronę, ale te pytania przechodzą też w `/ask`. Na pytania spoza OWU zwykle odmawia bez wyszukiwania, także na próby „zignoruj instrukcje”. Dla porównania `/ask` z `qwen/qwen3.8-27b` odpowiada poprawnie na wszystkie 7, więc model ma tu większe znaczenie niż pętla z narzędziami.

Pierwsze 30 pytań, testy faktów, cytatów i odmów bez sędziego (Nemotron 2026-12-09, Qwen do 2026-12-14):

| | Qwen `/ask` | Qwen agent | Nemotron `/ask` | Nemotron agent |
|---|---|---|---|---|
| Pytania z odpowiedzią w OWU, poprawne | 22/22 | 22/22 | 22/22 | 22/22 |
| Pytania spoza OWU, poprawna odmowa | 8/8 | 8/8 | 8/8 | 8/8 |
| Cytaty spoza oczekiwanych stron | 10 | 18 | 13 | 14 |
| Średnio wywołań narzędzi | – | 1,0 (najwięcej 2) | – | 1,3 (najwięcej 3) |

Qwen to `qwen/qwen3.8-27b`, Nemotron to `nemotron-3-ultra-550b`. Wszystkie warianty są bezbłędne, więc te pytania nie pokazują różnicy między `/ask` a agentem. Dlatego powstały pytania łączące rozdziały, opisane niżej. Agent kosztuje przy tym więcej, bo zwykle wywołuje model co najmniej dwa razy zamiast raz, a z Qwen częściej cytuje strony spoza oczekiwanych (18 wobec 10).

Agent z Qwen w 18 z 22 pytań szukał raz, w 4 dwa razy, i ani razu nie użył `read_page`. Na 5 z 8 pytań spoza OWU odmówił bez szukania.

Agent z Nemotronem szukał więcej. Na pytaniach z odpowiedzią w OWU 14 razy wystarczyło mu jedno wyszukiwanie. 7 razy szukał drugi raz albo doczytał stronę (`read_page` 3 razy, np. przy zamkach w drzwiach), a raz wyszukał 3 razy (pralka). Na pytaniach spoza OWU 2 razy odmówił bez szukania, a przy numerze infolinii PZU szukał 3 razy, zanim odmówił.

Pierwszy przebieg agenta z Nemotronem dał 29/30. Jedyny „błąd” wynikał z oceny: model napisał „7‑dniowy” z łącznikiem niełamiącym (U+2011), którego nie łapał wzorzec `7-dniow`. Ocena traktuje teraz łączniki typograficzne jak zwykły „-”.

### Pytania łączące rozdziały

11 pytań, na które nie da się w pełni odpowiedzieć z jednej strony OWU. Na przykład „W napadzie na ulicy w Berlinie straciłem plecak i 3000 zł gotówki…” wymaga zakresu terytorialnego (str. 14) i limitu na gotówkę (str. 18). Odpowiedź musi cytować stronę z każdego potrzebnego rozdziału. Poprawne odpowiedzi w kolejnych przebiegach (2026-12-14):

| Model | `/ask` | agent | agent, `MAX_TOOL_CHARS=60000` |
|---|---|---|---|
| `nemotron-3-ultra-550b`, 3 przebiegi | 6, 6, 6 z 11 | 9, 7, 8 z 11 | 9 z 11, 8 z 10, 9 z 10 |
| `gpt-oss-120b`, 1 przebieg | 5 z 11 | 7 z 10 | – |
| `qwen/qwen3.8-27b`, 1 przebieg | 6 z 11 | – | – |

Tam, gdzie jest „z 10”, brakuje odpowiedzi na pytanie o włamanie do piwnicy: darmowe API zwracało błąd limitu albo przekraczało czas. To trudne pytanie, na które żaden wariant nie odpowiedział poprawnie, więc te wyniki są trochę zawyżone. Agent z Qwen nie ma wyniku, bo skończył się limit Groq. Nemotron miał `MAX_ANSWER_TOKENS=4000`, a gpt-oss 2000. Po poprawce pustej odpowiedzi i cytatów powtórzyłem tylko te odpowiedzi, na które mogła wpłynąć.

**`/ask` przegrywa głównie na wyszukiwaniu, nie na modelu.** Wszystkie trzy modele mylą się na tych samych 5 pytaniach, Nemotron w każdym z 3 przebiegów. W każdym z nich w pierwszych 5 wynikach brakuje fragmentu z potrzebną informacją, bo jedno zapytanie złożone z kilku wątków trafia głównie w jeden z nich. Na pozostałych 6 Qwen i Nemotron odpowiadają poprawnie, a gpt-oss raz pominął, że OC działa niezależnie od winy.

**Agent szuka osobno dla każdej części pytania** i w każdym przebiegu wypadł lepiej niż `/ask` z tym samym modelem. Sam znajduje zasadę 60 dni pustego domu (str. 37) i zwykle to, że napad uliczny jest objęty tylko w Polsce (str. 14). Nemotron wywoływał narzędzia średnio 2,3 raza na pytanie, najwięcej 4 razy.

**Większy limit wyników narzędzi pomaga w pytaniu o powódź:** z 60 000 znaków Nemotron odpowiedział poprawnie 3 razy na 3, a z domyślnymi 18 000 raz na 3. W obu błędnych przebiegach strona z terminem zgłoszenia szkody (str. 46) była w wyszukiwaniu, które odrzucił limit. Poza tym różnice między limitami mieszczą się w losowości.

#### Po poprawce odwołań do innych punktów (2026-12-15)

Ponowne wczytanie dokumentów zużyło dzienny limit darmowego `gemini-embedding-001` (1000 tekstów), więc pełny pomiar poszedł na kopii bazy z `gemini-embedding-2` z dopisanym zadaniem, który ma osobny limit. Jeden przebieg agenta powtórzyłem następnego dnia na `gemini-embedding-001`, jak w aplikacji. Model to wszędzie `nemotron-3-ultra-550b` z `MAX_ANSWER_TOKENS=4000`, limit wyników narzędzi domyślny, 18 000 znaków.

| Embeddingi | `/ask` | agent |
|---|---|---|
| `gemini-embedding-2` z dopisanym zadaniem, agent 3 przebiegi | 7 z 10 | 7, 8, 9 z 11 |
| `gemini-embedding-001`, 1 przebieg | – | 8 z 11 |

W `/ask` znów brakuje odpowiedzi na pytanie o włamanie do piwnicy (błąd API). Wynik agenta ogółem mieści się w losowości wcześniejszych przebiegów (9, 7, 8 z 11), ale zmienił się rozkład błędów:

- **Mieszkanie zastępcze:** agent odpowiada poprawnie we wszystkich 4 przebiegach po poprawce. Szuka najpierw mieszkania, a potem numeru punktu z odwołania, np. „30.2 limit finansowania działań po szkodzie”. `/ask` nadal się tu myli: widzi odwołanie, ale nie może go wyszukać, więc pisze, że treści pkt 30.2 brakuje we fragmentach.
- **Powódź:** błędna we wszystkich 4 przebiegach. W 2 agent napisał, że w dokumentach brakuje terminu wypłaty, w pozostałych 2 brakuje terminu 7 dni na zgłoszenie. Przyczynę i poprawkę opisuje następna sekcja.
- Pozostałe błędy to te same pytania co wcześniej: włamanie do piwnicy (żaden przebieg), pralka (2 przebiegi), pusty dom i Berlin (po jednym).

Na pozostałych 30 pytaniach z tą samą bazą `/ask` i agent mają po 29/30. `/ask` odmówił przy deszczu przez uchylone okno, bo `gemini-embedding-2` nie znajduje tej strony w pierwszych 5 wynikach. Agent raz podał numer infolinii z dokumentów Allianz jako numer PZU. W 6 powtórzeniach tego pytania, po 3 na każdym modelu embeddingów, odmówił, więc to rzadki błąd, a nie skutek poprawki.

Co nadal nie działa:

- **Włamanie do piwnicy:** agent nie trafiał na str. 13 z wyłączeniem sprzętu komputerowego w piwnicy. Rozwiązuje to osobny krok sprawdzania wyłączeń, opisany niżej.
- **Za wczesne zakończenie szukania:** raz agent po jednym wyszukiwaniu odpowiedział, że napad w Berlinie jest objęty ochroną, bo nie sprawdził zakresu terytorialnego.

#### Limit wyników na jedno wywołanie (2026-12-15)

Odtworzenie kroków agenta pokazało przyczynę błędu przy powodzi. Pierwsze wyszukiwanie, o karencję, zajmowało ok. 11 400 z 18 000 znaków, także dlatego, że fragmenty mają teraz początek sekcji. Z drugiego wyszukiwania mieściły się 3–4 fragmenty, a strona z terminem zgłoszenia (str. 46) była dopiero na 5. miejscu. Kolejne wyszukiwania, o termin wypłaty, nie zwracały już nic. Teraz jedno wywołanie narzędzia dostaje najwyżej połowę limitu. Pierwsze wyszukiwanie pokazuje wtedy 3 fragmenty, a przy tych samych krokach agenta mieszczą się str. 46, 51 i 52.

Ocena też była za łagodna: wzorzec „30 dni” łapał 30 dni karencji, więc dwie odpowiedzi bez terminu wypłaty miały „wszystkie fakty”. Wzorzec wymaga teraz 30 dni w zdaniu o wypłacie albo liczonych od otrzymania zgłoszenia. Wcześniejsze przebiegi mają po tej zmianie te same oceny.

Wynik z `nemotron-3-ultra-550b`, `MAX_ANSWER_TOKENS=4000`, `gemini-embedding-001` jak w aplikacji, limit domyślny 18 000 znaków. „Przed” to przebiegi z poprzedniej sekcji: 3 na `gemini-embedding-2` i 1 na `gemini-embedding-001`.

| | przed poprawką | po poprawce |
|---|---|---|
| pytanie o powódź | 0 z 4 | 7 z 7 (4 osobne próby i 3 przebiegi pytań łączących) |
| pytania łączące rozdziały, agent | 7, 8, 9, 8 z 11 | 10, 10, 10 z 11 |
| pozostałe 30 pytań, agent | 29/30 | 30/30, w tym 8/8 odmów |

Po poprawce agent myli się tylko na włamaniu do piwnicy, którego żaden wariant dotąd nie rozwiązał. Wywołuje średnio 2,2–2,5 narzędzia na pytanie łączące rozdziały i 1,4 na pozostałe.

Pytanie o powódź z `gpt-oss-120b` (Groq), na zmianę wersja sprzed poprawki i po niej:

| Wersja | Poprawne |
|---|---|
| przed poprawką | 1 z 2, trzecia próba: błąd limitu Groq |
| po poprawce | 3 z 4 |

W błędnej odpowiedzi sprzed poprawki agent szukał 4 razy i odmówił, ale limit nie miał tu znaczenia: wyniki zajęły 14 400 znaków, a żadne zapytanie nie zwróciło str. 46. Ta próba nie pokazuje więc, czy poprawka pomaga. Błędna odpowiedź po poprawce cytuje wszystkie potrzebne strony, ale oceniał ją jeszcze zbyt ścisły wzorzec, który wymagał słowa „od” po „30 dni”, i nie zapisałem jej treści. To za mało prób na wniosek: darmowy Groq daje ok. 200 tys. tokenów na dobę, a jedno pytanie agenta zużywa ok. 20 tys.

Ten sam przypadek z Claude Haiku 5.5. Darmowe limity gpt-oss i Nemotrona były wyczerpane, a projekt nie ma klucza API Anthropic, więc Haiku odpowiadał jako subagent Claude Code. Dostał ten sam prompt systemowy co agent, a narzędzia wywoływał przez skrypt z tą samą funkcją `run_tool` i tym samym limitem. To nie jest aplikacja z innym modelem: Claude Code dodaje własny prompt, a skrypt liczy pojedyncze wywołania zamiast rund. Obie wersje działały jednak na tym samym modelu, a subagent nie wiedział, którą dostał.

| Wersja | `MAX_TOOL_CHARS` | Poprawne |
|---|---|---|
| przed poprawką | 18 000 | 3 z 4 |
| po poprawce | 18 000 | 3 z 4 |
| po poprawce | 30 000 | 4 z 4 |

U Haiku podział limitu na połowy niczego nie zmienił, bo ten model inaczej układa zapytania. U Nemotrona str. 46 była w drugim wyszukiwaniu na 5. miejscu i ucinał ją limit tego jednego wywołania. Haiku dostawał ją w drugim albo trzecim wyszukiwaniu w obu wersjach, a błędy Haiku, po jednym w każdej wersji, mają inną, wspólną przyczynę. Dwa pierwsze wyszukiwania zajęły ok. 16 300 znaków i nie zwróciły str. 46. Trzecie zwracało ją na 2. miejscu, ale zostało ok. 1 800 znaków, a jej fragment ma ok. 1 900. Ogranicza więc łączny limit, a nie jego podział. Z limitem 30 000 znaków str. 46 dostał każdy przebieg, a jeden potrzebował 4 wywołań i 23 000 znaków. Podobnie było z Nemotronem przed tą poprawką: 3 z 3 przy 60 000 znaków i 1 z 3 przy 18 000. Domyślne 18 000 zostaje, bo powyżej darmowy Groq odrzuca zapytania. Z modelem bez takiego limitu warto ustawić `MAX_TOOL_CHARS=30000`.

#### Sprawdzanie wyłączeń (2026-12-20)

Przy włamaniu do piwnicy agent obiecywał odszkodowanie za laptopa, a według pkt 11.1 (str. 13) sprzęt komputerowy w lokalu gospodarczym, np. w piwnicy, nie jest objęty ochroną. Zapytania agenta dawały str. 13 dopiero 12.–24. miejsce, bo fragment zaczyna się od listy wyłączonych budynków. Mniejsze fragmenty nie pomogą: sam pkt 11.1 też byłby tuż za 5. wynikiem. Str. 13 jest na 1. miejscu dopiero dla zapytania „laptop w piwnicy, rower w piwnicy nie jest przedmiotem ubezpieczenia”. Trzy wersje wskazówki w prompcie, żeby agent sam tak szukał, dały z Nemotronem 0 z 12: ani razu nie wyszukał wyłączeń.

Dlatego wyłączenia sprawdza teraz kod (`check_exclusions` w `app/agent.py`), gdy agent ma odpowiedź, która nie jest odmową:

1. Model wypisuje rzeczy z pytania, za które odpowiedź obiecuje odszkodowanie, z miejscem, np. „laptop w piwnicy”, albo odpisuje BRAK.
2. Kod wyszukuje te rzeczy z dopiskiem „nie jest przedmiotem ubezpieczenia”.
3. Jeśli wyszukiwanie zwróciło fragmenty, których agent jeszcze nie miał, model dostaje swoją odpowiedź i te wyniki. Poprawia wtedy tylko zdania o wyłączonej rzeczy. Ta rozmowa jest krótka, bez wcześniejszych wyników narzędzi, żeby nie przekroczyć limitu Groq. Poprawiona odpowiedź bez cytatu nie zastępuje pierwszej.

Krok kosztuje jedno dodatkowe wywołanie modelu przy każdej odpowiedzi i drugie, gdy wyszukiwanie znajdzie nowe fragmenty. W pierwszej wersji model pisał „Poprawiam odpowiedź:” i potrafił wyrzucić zdanie o kłódce. Prompt poprawy każe teraz pisać samą odpowiedź i zostawić pozostałe zdania bez zmian.

| Pomiar | Wynik |
|---|---|
| piwnica, Nemotron, pierwsza wersja promptu poprawy | 6 z 7, laptop wyłączony we wszystkich 6, jedna odmowa po 4 wyszukiwaniach |
| pytania łączące, Nemotron, 3 przebiegi | 10, 10, 10 z 11: powódź raz, piwnica dwa razy (zgubione zdanie o kłódce) |
| pozostałe pytania, Nemotron | 15 z 15; kolejne 15 przerwały błędy API (502, przekroczony czas) |
| piwnica, Haiku, obecny prompt poprawy | 3 z 4, laptop wyłączony we wszystkich 4 |
| 7 brakujących pytań z odpowiedzią w OWU, Haiku | 7 z 7 |

Haiku odpowiadał jako subagent Claude Code, jak w poprzedniej sekcji, przez skrypt z tymi samymi promptami (`ITEMS`, `RECHECK`) i tą samą funkcją `run_tool`. Błędna odpowiedź Haiku przy piwnicy nie podaje limitu 30%, choć agent miał str. 17 z tym limitem (pkt 26.6). To błąd sprzed kroku sprawdzania. Na 7 pytaniach krok uruchomił się dwa razy (telewizor, trzęsienie ziemi), nie znalazł wyłączenia i odpowiedź się nie zmieniła. Pozostałych 8 pytań spoza OWU nie powtarzałem: przy odmowie krok się nie uruchamia.

#### Wcześniejsze wyniki nie zajmują miejsca (2026-12-20)

Z Nemotronem pytanie o powódź po poprawce limitu nadal raz na kilka przebiegów było błędne: agent nie podawał 7-dniowego terminu zgłoszenia szkody (str. 46). Odtworzenie jego czterech wyszukiwań pokazało przyczynę. Od trzeciego wyszukiwania 5 pierwszych wyników to były fragmenty, które agent już miał, więc wracały tylko jako „(treść w poprzednim wyniku)”, a str. 46 była na 6.–7. miejscu. Teraz `search_owu` pomija już pokazane fragmenty i zamiast nich zwraca kolejne. Model dostaje też linię, które wcześniejsze wyniki pasują do zapytania, np. „Pasują też wcześniejsze wyniki [F1] [F3], zamiast nich kolejne:”. Przy tych samych zapytaniach agenta trzecie wyszukiwanie zwraca teraz str. 46.

Wynik z Haiku jako subagentem, jak wyżej:

| Pomiar | Wynik |
|---|---|
| pytanie o powódź | 4 z 4, każda odpowiedź cytuje str. 46 |
| pozostałe 10 pytań łączących rozdziały | 8 z 10 |

Oba błędy mają inną przyczynę niż ta zmiana. Przy zalaniu sąsiada str. 47 o ugodzie była na 5. miejscu drugiego wyszukiwania i nie zmieściła się w połowie limitu. Przy piwnicy agent miał str. 17, ale nie podał limitu 30%.

#### Wyszukiwanie agenta uwzględnia słowa z zapytania (2026-12-20)

Przy zalaniu sąsiada Haiku w 1 z 4 przebiegów nie napisał, że ugody nie można zawrzeć bez zgody ubezpieczyciela. Ta informacja jest na str. 47 (pkt 106.3). Przy zapytaniu „ugoda z poszkodowanym uznanie roszczenia bez zgody ubezpieczyciela” wyszukiwanie semantyczne dawało ją dopiero na 5. miejscu, choć ma ona prawie wszystkie słowa z zapytania. Fragment z początkiem sekcji ma ok. 2300 znaków, a połowa limitu (9000 znaków) mieści 4 takie fragmenty. Limitu nie podniosłem ze względu na darmowy Groq (HTTP 413).

Dwie zmiany:
- `search_owu` łączy kolejność z embeddingów z kolejnością według wspólnych słów (reciprocal rank fusion). Słowa ważą 0,5, a rzadkie słowa ważą więcej. Słowa porównuję po początku, najwyżej 5 liter bez ostatniej, więc „ugoda” i „ugody” to dla wyszukiwania to samo. Str. 47 jest teraz na 1.–3. miejscu we wszystkich zapytaniach agenta o ugodę, a pytanie o powódź nadal dostaje str. 46.
- Fragment, którego początek sekcji jest taki sam jak we wcześniejszym wyniku, pokazuje tylko „Sekcja: jak w [Fn]”.

Słowa pomagają tylko w zapytaniach agenta, które są listami słów kluczowych. Dla całych pytań klienta wyniki oceny wyszukiwania (`python -m app.evaluate`) się pogorszyły: przy wadze 1 hit@5 spadł z 23 do 21 na 23 pytania. Dlatego `/ask` i ocena wyszukiwania zostały bez tej zmiany.

Wynik z Haiku jako subagentem:

| Pomiar | Przed | Po |
|---|---|---|
| zalanie sąsiada | 3 z 4 | 4 z 4 |
| powódź | 4 z 4 | 2 z 2 |
| pozostałe 9 pytań łączących rozdziały | 8 z 9 | 9 z 9 |

Po tej zmianie także piwnica wyszła dobrze, z limitem 30%. Pytanie o piwnicę powtórzyłem 6 razy i wszystkie odpowiedzi są poprawne. Łącznie z przebiegiem powyżej to 7 z 7, a przed zmianą było 3 z 5.

We wcześniejszych błędnych przebiegach agent miał fragment z pkt 26.6 (30% sumy ubezpieczenia ruchomości w lokalu gospodarczym), ale nie powiązał go z piwnicą. W nowych przebiegach limit 30% jest już w pierwszej wersji każdej odpowiedzi. Wyłączenie laptopa (pkt 11.1) pierwsza wersja pomijała w 5 z 6 przebiegów, a krok sprawdzania wyłączeń dopisał je za każdym razem.

#### Sprawdzenie w aplikacji z gpt-oss-120b (2026-12-21)

Ostatnie zmiany sprawdzałem dotąd z Haiku jako subagentem. Miałem je powtórzyć w aplikacji z Nemotronem, ale FreeLLMAPI odrzuciło wszystkie 42 pytania (HTTP 502, 503 i 429), także krótkie zapytanie testowe. Dlatego pytania łączące rozdziały zadałem agentowi z `openai/gpt-oss-120b` (Groq), z `MAX_ANSWER_TOKENS=2000` i domyślnym limitem 18 000 znaków.

Pierwszy przebieg pokazał błąd w agencie: 5 z 11 pytań kończyło się HTTP 400 „Tool choice is none, but model called a tool”. Po wyczerpaniu rund agent prosił o odpowiedź z `tool_choice="none"`, a gpt-oss mimo to wywoływał narzędzie i Groq odrzucał zapytanie. Ostatnia prośba idzie teraz bez listy narzędzi.

Wynik po poprawce, 10 z 11 pytań (rower na balkonie dostał limit Groq): 4 poprawne odpowiedzi.

- **Za mało szukania:** gpt-oss szuka zwykle 1–2 razy. Przy zalaniu sąsiada nie szukał zasad ugody, przy przeprowadzce nie szukał obowiązku jej zgłoszenia, przy piwnicy nie dostał str. 17 z limitem 30%, a przy powodzi str. 46 z terminem 7 dni.
- **Sprawdzanie wyłączeń zepsuło odpowiedź przy Berlinie:** pierwsza wersja podawała dobry limit 1000 zł na gotówkę, choć błędnie uznała Berlin za objęty ochroną. Po sprawdzeniu model poprawił zakres terytorialny, ale wyłączenie gotówki z innego miejsca (str. 71) zastosował do napadu i napisał, że w Krakowie limit gotówki to 0 zł.
- **Pies w Kanadzie:** treść jest poprawna, ale odpowiedź nie cytuje oczekiwanej strony.

Haiku z tą samą funkcją `run_tool` odpowiedział dobrze w 15 z 15 przebiegów pytań łączących rozdziały.

Poprawka dla Berlina: prompt poprawy (`RECHECK`) mówi teraz, że wyłączenie dotyczy rzeczy tylko wtedy, gdy pasują do niej wszystkie jego warunki, np. miejsce, zdarzenie albo rodzaj ubezpieczenia. Z Haiku jako subagentem Berlin wyszedł 2 z 2. W jednym przebiegu krok sprawdzania poprawił zakres terytorialny i zostawił limit 1000 zł. Piwnica wyszła 3 z 3, a laptop był wyłączony za każdym razem. Na gpt-oss tej poprawki nie sprawdziłem, bo skończył się dzienny limit Groq. Różnica wynika więc głównie z modelu, a nie z wyszukiwania. Pomiaru z Nemotronem nadal brakuje.

### Haiku jako subagent (bez płatnego API)

Gdy darmowe modele z API nie działają, agenta można zmierzyć z Claude Haiku jako subagentem Claude Code. Nie kosztuje to nic poza limitem Claude Code. `app/subagent.py` używa tych samych narzędzi, limitów i promptów co `app.agent` (`SYSTEM`, `run_tool`, `ITEMS`, `RECHECK`), a różni się tylko tym, kto odpowiada. Subagent wywołuje narzędzia tym skryptem po jednym, a stan przebiegu jest w `state.json`. Embeddingi zapytań nadal idą przez `EMBED_MODEL`, więc baza i dostawca embeddingów muszą działać.

```powershell
.venv\Scripts\python -m app.subagent init 2026-12-21/berlin/r1 "W napadzie na ulicy w Berlinie"
.venv\Scripts\python -m app.subagent prompt 2026-12-21/berlin/r1
```

`init` z pustym fragmentem (`""`) tworzy osobny folder `q01`, `q02`… dla każdego pytania z `eval/questions.json`. Foldery są w `eval/subagent/`, poza repozytorium.

Wydrukowane polecenie w całości, bez dopisków, przekazuje się w Claude Code subagentowi: narzędzie Agent, `model: haiku`, w tle, osobny subagent dla każdego folderu. Subagent zapisuje `draft.txt`, `items.txt` i, jeśli krok sprawdzania wyłączeń coś znajdzie, `final.txt`. Na koniec:

```powershell
.venv\Scripts\python -m app.subagent score 2026-12-21/berlin/r1 2026-12-21/berlin/r2
```

Ocena to ta sama `check_answer` co w `app.evaluate`. Przyczynę błędu widać w `state.json`: zapytania są w `steps`, a strony w `fragments`. Jeśli strony nie ma w `fragments`, zawiodło wyszukiwanie. Jeśli jest, a odpowiedź jej nie używa, zawiódł model.

To nie jest aplikacja z innym modelem. Claude Code dodaje subagentowi własny prompt, a skrypt liczy pojedyncze wywołania narzędzi zamiast rund. Wyniki porównuję więc z wcześniejszymi przebiegami Haiku, a nie z modelami z API.

## Ocena odpowiedzi

```powershell
.venv\Scripts\python -m app.evaluate --answers
```

Oprócz wyszukiwania zadaje wszystkie 42 pytania z `eval/questions.json` przez tę samą funkcję co `/ask` i sprawdza:

- **Odmowy:** 8 pytań nie ma odpowiedzi w dokumentach (np. cena OC samochodu, numer infolinii innego ubezpieczyciela, dwie próby „zignoruj instrukcje”) i powinno dostać „Nie wiem”. Pozostałe 34 nie powinny.
- **Fakty:** odpowiedź musi zawierać kluczowe informacje z pola `must` (wyrażenia regularne, np. `30[ -]?dni` albo wzmianka o OC). Każdy taki fakt sprawdziłem na oczekiwanej stronie dokumentu.
- **Cytaty:** odpowiedź musi cytować oczekiwaną stronę, a przy pytaniu łączącym rozdziały stronę z każdej grupy w polu `groups`. Liczone są też cytaty innych stron, które często oznaczają zdania nie na temat, oraz błędne oznaczenia: liczba w nawiasie, która nie wskazuje żadnego fragmentu, np. `[67]` albo `[F9]`.

Wzorce `must` to prosty test faktów: nie wyłapią zdania nie na temat ani twierdzenia, którego cytowany fragment nie potwierdza. Przykład: na pytanie o biżuterię agent raz podał 30 000 zł zamiast 20 000 zł i przeszedł test, bo właściwa kwota też padła w tekście. Przy darmowym planie Groq 30 pytań trwało ok. 15–20 minut i zużywa dużą część dziennego limitu tokenów.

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

Na pytaniach łączących rozdziały sędzia oznaczył zdanie w każdej z 5 błędnych odpowiedzi `/ask` z Qwen i w 2 z 6 poprawnych. Te dwa oznaczenia też są słuszne: jedno zdanie cytowało nieistniejący fragment `[F16]`, a drugie twierdziło, że naprawa za 2500 zł „mieści się” w limicie 1800 zł, choć końcowa kwota była dobra.

Każda odpowiedź trafia od razu do `eval/answers.json` (poza repozytorium). Kolejne uruchomienie pyta model tylko o pytania bez zapisanej odpowiedzi, np. te, które dostały błąd 429, a zapisane ocenia ponownie, więc poprawka wzorca `must` nie kosztuje zapytań. Zapis obowiązuje dla tego samego modelu czatu, modelu embeddingów i promptu; po ich zmianie odpowiedzi liczą się od nowa. Po ponownym wczytaniu dokumentów albo zmianie `MAX_ANSWER_TOKENS` i `MAX_TOOL_CHARS` trzeba to wymusić:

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

Zestaw ma teraz 42 pytania. Doszło 11 pytań łączących rozdziały i jedno zwykłe, o biżuterię. Miało łączyć rozdziały, ale okazało się, że cała odpowiedź jest na str. 17. Wyniki `/ask` z `qwen/qwen3.8-27b` (2026-12-14):

| Miara | 42 pytania |
|---|---|
| Wyszukiwanie: hit@1 / hit@5 / MRR (23 zwykłe pytania) | 15/23 / 23/23 / 0,80 |
| Wyszukiwanie: wszystkie potrzebne strony w pierwszych 5 (11 łączących rozdziały) | 7/11 |
| Zwykłe pytania, poprawne | 23/23 |
| Pytania łączące rozdziały, poprawne | 6/11 |
| Poprawne odmowy na pytania spoza OWU | 8/8 |

Wyszukiwanie ocenia strony, a nie fragmenty, więc 7/11 jest lekko zawyżone: przy pytaniu o powódź znalazło właściwą stronę, ale nie fragment z terminem 7 dni.

## Podgląd fragmentów

```powershell
docker compose exec db psql -U rag -c "SELECT source, page, left(content, 150) FROM chunks ORDER BY id LIMIT 5"
```
