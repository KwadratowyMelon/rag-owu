"""Agent z app/agent.py, w którym model zastępuje subagent Claude Code (np. Haiku), bez płatnego API.

Narzędzia, limity i prompty są te same co w app.agent; różni się tylko to, kto odpowiada. Subagent wywołuje
narzędzia tym skryptem po jednym, a stan przebiegu (fragmenty, kroki, zużyty limit) jest w pliku state.json.
Embeddingi zapytań nadal idą przez EMBED_MODEL, bo nimi są wektory w bazie. Jak to uruchomić: README, „Haiku jako subagent”.

python -m app.subagent init <folder> [fragment pytania]  nowe przebiegi: jeden albo po jednym na każde pytanie z eval/questions.json
python -m app.subagent prompt <folder>                   polecenie dla subagenta
python -m app.subagent <folder> search "<zapytanie>"     search_owu
python -m app.subagent <folder> page "<plik>" <strona>   read_page
python -m app.subagent <folder> items                    polecenie wypisania rzeczy z odpowiedzi (po zapisaniu draft.txt)
python -m app.subagent <folder> check                    wyszukiwanie wyłączeń; drukuje polecenie poprawy albo BEZ_POPRAWY
python -m app.subagent score <folder>...                 ocena jak w app.evaluate: final.txt, jeśli jest, inaczej draft.txt
"""

import json
import sys
from pathlib import Path

import psycopg

from app import agent, evaluate
from app.answer import REFUSAL_MARK, finish
from app.config import DATABASE_URL, ROOT
from app.llm import embed_texts

RUNS = ROOT / "eval" / "subagent"
NO_CHANGE = "BEZ_POPRAWY"

PROMPT = """Grasz rolę modelu językowego w agencie RAG (pomiar). Zachowuj się dokładnie jak ten model: korzystaj tylko z wyników poleceń poniżej, nie z własnej wiedzy o ubezpieczeniach. Nie czytaj żadnych plików i nie uruchamiaj innych poleceń niż te poniżej.

Narzędzia to polecenia Bash, zawsze dokładnie w tej postaci:
  search_owu: {command} search "<zapytanie>"
  read_page:  {command} page "<plik dokładnie jak w wynikach>" <strona>

Twój prompt systemowy:
---
{system}
---

Kroki:
1. Odpowiedz na pytanie użytkownika (niżej), wywołując narzędzia po jednym. Najwyżej {rounds} wywołania; gdy polecenie wydrukuje komunikat o wykorzystanym limicie, nie wywołuj już narzędzi.
2. Zapisz samą odpowiedź, bez komentarzy, narzędziem Write do pliku {folder}{sep}draft.txt. Jeśli to {refusal}, zakończ.
3. Uruchom `{command} items` i wykonaj wydrukowane polecenie, patrząc tylko na pytanie i odpowiedź w nim. Zapisz wynik do {folder}{sep}items.txt.
4. Uruchom `{command} check`. Jeśli wydrukuje {no_change}, zakończ. W przeciwnym razie odpowiedz na wydrukowaną wiadomość jako ten sam model (prompt systemowy wyżej, Twoja odpowiedź z kroku 2 to Twoja poprzednia wypowiedź) i zapisz samą odpowiedź do {folder}{sep}final.txt.
5. Zakończ jednym słowem: gotowe.

Pytanie użytkownika: {question}"""


def load(folder: Path) -> dict:
    return json.loads((folder / "state.json").read_text(encoding="utf-8"))


def save(folder: Path, state: dict) -> None:
    (folder / "state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


def text(folder: Path, name: str) -> str:
    return (folder / name).read_text(encoding="utf-8") if (folder / name).exists() else ""


def folder_path(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else RUNS / path


def init(name: str, fragment: str = "") -> list[Path]:
    cases = [case for case in evaluate.load_cases() if fragment in case["question"]]
    if fragment and len(cases) != 1:
        sys.exit(f"Fragment pasuje do {len(cases)} pytań, podaj dłuższy.")
    folders = [folder_path(name)] if fragment else [folder_path(name) / f"q{i:02d}" for i in range(1, len(cases) + 1)]
    for folder, case in zip(folders, cases):
        folder.mkdir(parents=True, exist_ok=True)
        save(folder, {"question": case["question"], "fragments": [], "steps": [], "used": 0})
    return folders


def prompt(folder: Path) -> str:
    command = f'cd "{ROOT}" && "{sys.executable}" -m app.subagent "{folder}"'
    system = agent.SYSTEM.replace("- search_owu:", "- search_owu (polecenie search):").replace("- read_page:", "- read_page (polecenie page):")
    return PROMPT.format(
        command=command, system=system, rounds=agent.MAX_ROUNDS, folder=folder, sep="\\" if sys.platform == "win32" else "/",
        refusal=REFUSAL_MARK, no_change=NO_CHANGE, question=load(folder)["question"],
    )


def result(folder: Path) -> dict:
    """Odpowiedź jak z agent.run: poprawiona w kroku sprawdzania, jeśli ma źródła."""
    fragments = [tuple(f) for f in load(folder)["fragments"]]
    answer = finish(text(folder, "draft.txt"), fragments)
    if answer["sources"] and text(folder, "final.txt"):
        checked = finish(text(folder, "final.txt"), fragments)
        if checked["sources"]:
            answer = checked
    return answer


def score(folders: list[Path]) -> None:
    cases = {case["question"]: case for case in evaluate.load_cases()}
    ok = 0
    for folder in folders:
        state = load(folder)
        if not text(folder, "draft.txt"):
            print(f"{folder.name} BRAK draft.txt | {state['question'][:60]}")
            continue
        answer = result(folder)
        verdict = evaluate.check_answer(cases[state["question"]], answer)
        ok += verdict["ok"]
        print(
            f"{folder.name} {'OK ' if verdict['ok'] else 'ŹLE'} | {state['question'][:60]}"
            f" | brak: {verdict.get('missing', [])} | cytuje: {[s['page'] for s in answer['sources']]}"
            f" | wywołań: {len(state['steps'])}"
        )
    print(f"\nPoprawne: {ok}/{len(folders)}")


def tool(folder: Path, sub: str, args: list[str]) -> str:
    state = load(folder)
    fragments = [tuple(f) for f in state["fragments"]]
    if sub == "items":
        return agent.ITEMS.format(question=state["question"], answer=text(folder, "draft.txt"))
    if sub == "check":  # jak agent.check_exclusions, ale poprawę pisze subagent
        listed = text(folder, "items.txt")
        items = [line.strip(" -•*\t") for line in listed.splitlines() if line.strip(" -•*\t")][:3]
        if not items or "BRAK" in listed:
            return NO_CHANGE
        query = ", ".join(items) + " nie jest przedmiotem ubezpieczenia"
        known = len(fragments)
        with psycopg.connect(DATABASE_URL) as conn:
            output = agent.run_tool(conn, "search_owu", {"query": query}, fragments, embed_texts, agent.MAX_TOOL_CHARS // 2)
        state["fragments"], state["check"] = fragments, query
        save(folder, state)
        return NO_CHANGE if len(fragments) == known else agent.RECHECK.format(query=query, output=output)
    # ponytail: liczy wywołania, nie rundy jak agent.run; subagent wywołuje narzędzia po jednym
    if len(state["steps"]) >= agent.MAX_ROUNDS:
        return agent.LAST_ROUND
    if sub == "search":
        name, call_args = "search_owu", {"query": args[0]}
    elif sub == "page":
        name, call_args = "read_page", {"source": args[0], "page": args[1]}
    else:
        sys.exit(__doc__)
    room = min(agent.MAX_TOOL_CHARS // 2, agent.MAX_TOOL_CHARS - state["used"])
    with psycopg.connect(DATABASE_URL) as conn:
        output = agent.run_tool(conn, name, call_args, fragments, embed_texts, room)
    state["used"] += len(output)
    state["fragments"] = fragments
    state["steps"].append({"tool": name, "args": call_args})
    save(folder, state)
    return output


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    if args[0] == "init":
        for folder in init(args[1], " ".join(args[2:])):
            print(folder)
    elif args[0] == "prompt":
        print(prompt(folder_path(args[1])))
    elif args[0] == "score":
        score([folder_path(name) for name in args[1:]])
    else:
        print(tool(folder_path(args[0]), args[1], args[2:]))


if __name__ == "__main__":
    main()
