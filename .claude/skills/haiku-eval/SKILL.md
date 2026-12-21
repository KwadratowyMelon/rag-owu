---
name: haiku-eval
description: Ocena agenta RAG z Haiku jako subagentem Claude Code zamiast płatnego API. Użyj, gdy trzeba zmierzyć odpowiedzi agenta, np. po zmianie w app/agent.py albo app/search.py. Argumenty: fragment pytania z eval/questions.json albo "all", opcjonalnie liczba powtórzeń (domyślnie 1).
---

# Ocena agenta z Haiku jako subagentem

`app/subagent.py` używa tych samych narzędzi, limitów i promptów co `app.agent` (`SYSTEM`, `run_tool`, `ITEMS`, `RECHECK`). Zmienia się tylko to, kto odpowiada: zamiast modelu z API robi to subagent Claude Code z `model: haiku`. Pomiar nic nie kosztuje poza limitem Claude Code. Embeddingi zapytań nadal idą przez `EMBED_MODEL` z `.env`, więc baza (`docker compose up -d`) i dostawca embeddingów muszą działać.

Polecenia uruchamiaj w katalogu repozytorium, interpreterem z `.venv`.

## Kroki

1. Sprawdź, że baza działa: `docker exec rag-owu-db-1 pg_isready -U rag`. Jeśli nie działa, uruchom `docker compose up -d`.
2. Utwórz przebiegi. Jako nazwę przebiegu weź dzisiejszą datę i krótki opis, np. `2026-12-21/berlin`. Foldery trafiają do `eval/subagent/`, poza repozytorium.
   - Jedno pytanie, N powtórzeń: `python -m app.subagent init <nazwa>/r1 "<fragment pytania>"`, potem `r2`, `r3` i tak dalej.
   - Wszystkie pytania: `python -m app.subagent init <nazwa> ""`, które tworzy `q01`, `q02` i tak dalej, łącznie z pytaniami spoza OWU.
   Polecenie drukuje ścieżki folderów. Gdy fragment pasuje do kilku pytań, podaj dłuższy.
3. Dla każdego folderu wydrukuj polecenie: `python -m app.subagent prompt <folder>`.
4. Dla każdego folderu uruchom osobnego subagenta: narzędzie Agent, `subagent_type: general-purpose`, `model: haiku`, `run_in_background: true`. Jako prompt przekaż dokładnie wydrukowany tekst, bez dopisków. Subagent nie może znać oczekiwanej odpowiedzi ani wersji kodu. Uruchamiaj ich równolegle w jednej wiadomości, najwyżej ok. 15 naraz.
5. Poczekaj na powiadomienia o zakończeniu wszystkich subagentów. Nie czytaj ich plików wyjściowych i nie przewiduj wyników. Jeśli subagent zgłosi, że wywołał narzędzie spoza promptu, napisz o tym w podsumowaniu.
6. Oceń: `python -m app.subagent score <folder>...`. To ta sama `check_answer` co w `app.evaluate`: fakty z `must`, cytowanie oczekiwanych stron i poprawna odmowa.
7. Przy błędnych odpowiedziach sprawdź przyczynę w `state.json` (zapytania w `steps`, strony w `fragments`) oraz w `draft.txt` i `final.txt`. Odróżniaj błąd wyszukiwania, czyli brak potrzebnej strony w `fragments`, od błędu modelu, gdy strona była, a odpowiedź jej nie używa. Sprawdź też, czy krok sprawdzania wyłączeń poprawił odpowiedź, czy ją zepsuł: porównaj `draft.txt` z `final.txt`.
8. Podsumuj: wynik X z N, przyczynę każdego błędu oraz ścieżki folderów przebiegów.

## Zastrzeżenia do wyniku

- To nie jest aplikacja z innym modelem. Claude Code dodaje subagentowi własny prompt, a skrypt liczy pojedyncze wywołania narzędzi zamiast rund. Wynik porównuj z wcześniejszymi przebiegami Haiku, a nie z modelami z API.
- Kilka powtórzeń to mało: różnica 3 z 4 wobec 4 z 4 mieści się w losowości. Przy porównaniu dwóch wersji kodu uruchamiaj je na zmianę i po tyle samo razy.
- Subagent ma dostęp do wszystkich narzędzi Claude Code, a ograniczenie do poleceń z promptu to tylko instrukcja.
