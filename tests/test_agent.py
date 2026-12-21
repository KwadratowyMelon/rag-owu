import json

from app import agent
from app.answer import NO_ANSWER
from tests.conftest import vector


def call(call_id, name, **args):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def add_pages(conn):
    pages = {31: ("• 70.7. posiadania zwierząt domowych", vector(1, 0)), 30: ("70. Obejmujemy ochroną szkody:", vector(0, 1))}
    for page, (content, embedding) in pages.items():
        conn.execute(
            "INSERT INTO chunks (source, page, chunk_index, content, embedding) VALUES ('t.pdf', %s, 0, %s, %s::vector)",
            (page, content, str(embedding)),
        )


def fake_embed(texts):
    return [vector(1, 0) for _ in texts], 0


def no_items(fake):
    """Model, który przy sprawdzaniu wyłączeń (wywołanie bez narzędzi) nie wymienia żadnych rzeczy."""
    return lambda messages, model_setting, tools=None, tool_choice=None: (
        fake(messages, model_setting, tools, tool_choice) if tools else {"content": "BRAK"}
    )


def test_agent_searches_reads_page_and_cites(conn):
    add_pages(conn)
    replies = [
        {"tool_calls": [call("c1", "search_owu", query="pies")]},
        {"tool_calls": [call("c2", "read_page", source="t.pdf", page=30), call("c3", "read_page", source="x.pdf", page=1)]},
        {"content": "Szkody wyrządzone przez psa są objęte [F1][F2]."},
    ]
    seen = []

    def fake_ask(messages, model_setting, tools, tool_choice):
        seen.append(([dict(m) for m in messages], tool_choice))
        return replies[len(seen) - 1]

    result = agent.run(conn, "czy pies?", fake_embed, no_items(fake_ask))

    assert result["answer"] == "Szkody wyrządzone przez psa są objęte [F1][F2]."
    assert [(s["id"], s["page"]) for s in result["sources"]] == [(1, 31), (2, 30)]
    assert [step["tool"] for step in result["steps"]] == ["search_owu", "read_page", "read_page"]
    tool_outputs = [m["content"] for m in seen[-1][0] if m["role"] == "tool"]
    assert tool_outputs[0].startswith("[F1] t.pdf, str. 31")
    assert tool_outputs[1].startswith("[F2] t.pdf, str. 30")  # ta sama strona co w wyszukiwaniu: to samo oznaczenie
    assert tool_outputs[2].startswith("Brak strony 1 w pliku x.pdf")  # błąd wraca do modelu, nie przerywa
    assert all(choice == "auto" for _, choice in seen)


def test_agent_must_answer_after_max_rounds(conn):
    add_pages(conn)
    calls = []

    def fake_ask(messages, model_setting, tools=None, tool_choice=None):
        calls.append(tools)
        if messages[-1] == {"role": "user", "content": agent.LAST_ROUND}:
            # bez narzędzi: gpt-oss na Groq przy tool_choice="none" i tak je wywoływał (HTTP 400)
            assert tools is None
            return {"content": "Odpowiedź [F1]."}
        if not tools:  # sprawdzanie wyłączeń
            return {"content": "BRAK"}
        return {"tool_calls": [call(f"c{len(calls)}", "search_owu", query="pies")]}

    result = agent.run(conn, "czy pies?", fake_embed, fake_ask)

    assert [bool(tools) for tools in calls[: agent.MAX_ROUNDS + 1]] == [True] * agent.MAX_ROUNDS + [False]
    assert result["answer"] == "Odpowiedź [F1]."
    assert len(result["steps"]) == agent.MAX_ROUNDS
    assert result["sources"][0]["page"] == 31


def test_agent_refuses_without_citation(conn):
    add_pages(conn)
    result = agent.run(conn, "stolica Australii?", fake_embed, lambda messages, model_setting, tools, tool_choice: {"content": "Canberra."})
    assert result == {"answer": NO_ANSWER, "sources": [], "steps": []}


def test_agent_skips_tool_output_over_budget(conn, monkeypatch):
    add_pages(conn)
    # oba fragmenty to ok. 110 znaków: mieszczą się w limicie, ale nie w połowie, którą dostaje jedno wywołanie
    monkeypatch.setattr(agent, "MAX_TOOL_CHARS", 150)
    replies = [
        {"tool_calls": [call("c1", "search_owu", query="pies"), call("c2", "read_page", source="t.pdf", page=30)]},
        {"content": "Odpowiedź [F1][F2]."},
    ]
    seen = []

    def fake_ask(messages, model_setting, tools, tool_choice):
        seen.append([dict(m) for m in messages])
        return replies[len(seen) - 1]

    result = agent.run(conn, "czy pies?", fake_embed, no_items(fake_ask))

    outputs = [m["content"] for m in seen[-1] if m["role"] == "tool"]
    assert outputs[0] == f"[F1] t.pdf, str. 31\n• 70.7. posiadania zwierząt domowych\n\n{agent.OVER_BUDGET}"
    assert outputs[1] == agent.OVER_BUDGET  # łączny limit też obowiązuje
    assert [s["id"] for s in result["sources"]] == [1]  # [F2] nie istnieje, bo model go nie dostał


def test_search_finds_point_by_number_and_fits_budget(conn):
    add_pages(conn)
    fragments = []
    # semantycznie najbliższa jest str. 30, ale zapytanie podaje numer punktu ze str. 31
    far = lambda texts: ([vector(0, 1) for _ in texts], 0)
    output = agent.run_tool(conn, "search_owu", {"query": "limit z punktu 70.7"}, fragments, far, 60)
    assert output == f"[F1] t.pdf, str. 31\n• 70.7. posiadania zwierząt domowych\n\n{agent.OVER_BUDGET}"
    output = agent.run_tool(conn, "search_owu", {"query": "limit z punktu 70.7"}, fragments, far, 1000)
    # już pokazany fragment nie zajmuje miejsca: zamiast niego jest kolejny
    assert output.startswith("Pasują też wcześniejsze wyniki [F1], zamiast nich kolejne:\n\n[F2] t.pdf, str. 30\n70. Obejmujemy")
    assert [page for _, page, _ in fragments] == [31, 30]



def test_search_shows_repeated_section_once(conn):
    for page in (1, 2):
        conn.execute(
            "INSERT INTO chunks (source, page, chunk_index, section, content, embedding) VALUES ('t.pdf', %s, 0, 'OC 106.', %s, %s)",
            (page, f"treść {page}", str(vector(1, page / 10))),
        )
    near = lambda texts: ([vector(1, 0) for _ in texts], 0)
    output = agent.run_tool(conn, "search_owu", {"query": "ugoda"}, [], near, 1000)
    assert output == "[F1] t.pdf, str. 1\nSekcja: OC 106.\ntreść 1\n\n[F2] t.pdf, str. 2\nSekcja: jak w [F1]\ntreść 2"

def test_agent_recovers_from_call_without_query(conn):
    add_pages(conn)
    # Groq sprawdza "required" po swojej stronie i odrzuca całe zapytanie, zanim błąd zobaczy agent
    assert all("required" not in tool["function"]["parameters"] for tool in agent.TOOLS)
    replies = [
        {"tool_calls": [call("c1", "search_owu")]},
        {"tool_calls": [call("c2", "search_owu", query="pies")]},
        {"content": "Odpowiedź [F1]."},
    ]
    seen = []

    def fake_ask(messages, model_setting, tools, tool_choice):
        seen.append([dict(m) for m in messages])
        return replies[len(seen) - 1]

    result = agent.run(conn, "czy pies?", fake_embed, no_items(fake_ask))

    assert seen[1][-1]["content"].startswith("Błędne argumenty narzędzia search_owu")
    assert result["answer"] == "Odpowiedź [F1]."


def test_check_finds_exclusion_and_corrects_answer(conn):
    add_pages(conn)
    replies = [
        {"tool_calls": [call("c1", "read_page", source="t.pdf", page=31)]},
        {"content": "Laptop jest objęty ochroną [F1]."},
        {"content": "- laptop w piwnicy"},
        {"content": "Laptop w piwnicy nie jest objęty ochroną [F2]."},
    ]
    seen = []

    def fake_ask(messages, model_setting, tools=None, tool_choice=None):
        seen.append([dict(m) for m in messages])
        return replies[len(seen) - 1]

    result = agent.run(conn, "czy laptop z piwnicy?", fake_embed, fake_ask)

    assert result["steps"][-1] == {"tool": "check_exclusions", "args": {"query": "laptop w piwnicy nie jest przedmiotem ubezpieczenia"}}
    assert "Odpowiedź: Laptop jest objęty ochroną [F1]." in seen[2][0]["content"]
    assert seen[3][2] == {"role": "assistant", "content": "Laptop jest objęty ochroną [F1]."}
    assert "[F2] t.pdf, str. 30\n70. Obejmujemy" in seen[3][3]["content"]  # nowy fragment z wyszukiwania wyłączeń
    assert result["answer"] == "Laptop w piwnicy nie jest objęty ochroną [F2]."
    assert [s["page"] for s in result["sources"]] == [30]
