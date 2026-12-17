import json
from types import SimpleNamespace

import pytest

from nav_agent.llm import (ConfigError, LLMError, LLMSettings, OpenAICompatibleLLM, make_llm,
                           settings_from_env)
from nav_agent.stub_llm import StubLLM, parse_request


# ------------------------------------------------------------ provider switch

def test_provider_is_chosen_by_one_setting():
    assert settings_from_env({"LLM_PROVIDER": "stub"}).provider == "stub"
    openai = settings_from_env({"LLM_PROVIDER": "openai", "OPENAI_BASE_URL": "https://x/v1",
                                "OPENAI_MODEL": "m", "OPENAI_API_KEY": "k"})
    assert (openai.base_url, openai.model, openai.api_key) == ("https://x/v1", "m", "k")
    ollama = settings_from_env({"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://box:11434/",
                                "OLLAMA_MODEL": "qwen2.5:7b"})
    assert ollama.base_url == "http://box:11434/v1" and ollama.model == "qwen2.5:7b"


def test_missing_provider_falls_back_to_the_stub_and_says_so():
    for env in ({}, {"LLM_PROVIDER": "  "}):
        settings = settings_from_env(env)
        assert settings.provider == "stub" and settings.defaulted
    assert not settings_from_env({"LLM_PROVIDER": "stub"}).defaulted


def test_make_llm_checks_its_settings():
    assert isinstance(make_llm(LLMSettings("stub")), StubLLM)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        make_llm(LLMSettings("openai", "https://x/v1", "m", ""))
    with pytest.raises(ConfigError, match="unknown"):
        make_llm(LLMSettings("magic"))


def fake_completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_openai_compatible_reply_is_converted(monkeypatch):
    llm = OpenAICompatibleLLM(LLMSettings("openai", "http://localhost:1/v1", "m", "k"))
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name="rank_routes", arguments="{}"))
    monkeypatch.setattr(llm.client.chat.completions, "create",
                        lambda **kw: fake_completion(SimpleNamespace(content=None, tool_calls=[call])))
    reply = llm.chat([{"role": "user", "content": "hi"}], [])
    assert [(c.id, c.name) for c in reply.tool_calls] == [("c1", "rank_routes")]


def test_openai_compatible_errors_become_llm_error(monkeypatch):
    llm = OpenAICompatibleLLM(LLMSettings("openai", "http://localhost:1/v1", "m", "k"))

    def boom(**kwargs):
        raise TimeoutError("no answer")
    monkeypatch.setattr(llm.client.chat.completions, "create", boom)
    with pytest.raises(LLMError, match="TimeoutError"):
        llm.chat([], [])


# ------------------------------------------------------------------- stub

def test_stub_reads_the_brief_requests():
    assert parse_request("Find three routes and recommend the shortest.") == {"preference": "shortest"}
    assert parse_request("Use case B obstacles and limit altitude to 4 m.") == \
        {"obstacles_from_case": "B", "max_altitude": 4.0}
    assert parse_request("Now find the route with the greatest clearance among the feasible routes.") == \
        {"preference": "clearance"}
    assert parse_request("Keep a clearance of 1.2 m and a distance limit of 25") == \
        {"clearance": 1.2, "max_distance": 25.0}


def conversation(request, *steps):
    """Build a message list where each step is (tool name, args, result)."""
    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": f"Request: {request}\nConstraints: ..."}]
    for i, (name, args, result) in enumerate(steps):
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"t{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        messages.append({"role": "tool", "tool_call_id": f"t{i}", "content": json.dumps(result)})
    return messages


def next_call(messages):
    [call] = StubLLM().chat(messages, []).tool_calls
    return call.name, json.loads(call.arguments)


def test_stub_policy_sequence():
    request = "Find three routes and recommend the shortest."
    assert next_call(conversation(request)) == ("update_constraints", {"preference": "shortest"})
    step1 = ("update_constraints", {}, {"constraints": {"preference": "shortest"}})
    assert next_call(conversation(request, step1))[0] == "check_feasibility"
    step2 = ("check_feasibility", {}, {"infeasible": False})
    assert next_call(conversation(request, step1, step2)) == \
        ("generate_routes", {"strategy": "direct", "params": {}})


def test_stub_finishes_at_once_when_infeasible():
    steps = [("check_feasibility", {}, {"infeasible": True, "code": "WALL_SEPARATES_START_GOAL"})]
    assert next_call(conversation("Go.", *steps))[0] == "finish"


def test_stub_can_simulate_an_outage():
    llm = StubLLM(fail_first_calls=1)
    with pytest.raises(LLMError):
        llm.chat(conversation("Go."), [])
    assert llm.chat(conversation("Go."), []).tool_calls


# ------------------------------------------------------------ retry waits

def test_llm_retries_wait_and_respect_retry_after(monkeypatch):
    from nav_agent import agent
    from nav_agent.event_log import EventLog

    waits = []
    monkeypatch.setattr(agent.time, "sleep", waits.append)

    class RateLimited:
        name = "rate-limited"

        def __init__(self):
            self.errors = [LLMError("429", retry_after_s=9.3), LLMError("503"), LLMError("429", 500)]

        def chat(self, messages, tools):
            if self.errors:
                raise self.errors.pop(0)
            return StubLLM().chat(conversation("Go."), tools)

    agent.ask_llm(RateLimited(), [], EventLog(None), turn=1)
    assert waits == [9.3, 4.0, 30.0]      # server's wait, then backoff, then the cap


def test_retry_after_header_is_read():
    from nav_agent.llm import retry_after
    error = Exception("429")
    error.response = SimpleNamespace(headers={"retry-after": "7"})
    assert retry_after(error) == 7.0
    assert retry_after(Exception("no response")) is None
