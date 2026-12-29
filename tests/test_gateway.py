import json
import sqlite3

import pytest
from conftest import FixedRouter
from fastapi.testclient import TestClient

from llm_router.config import load_config
from llm_router.gateway.app import create_app, from_environment, read_users
from llm_router.gateway.store import Store


def ask(client, text="What is 2 + 2?", **extra):
    body = {"model": "auto", "messages": [{"role": "user", "content": text}], **extra}
    return client.post("/v1/chat/completions", json=body)


def test_sound_cheap_answer_is_kept_and_only_cheap_calls_are_billed(build, fake):
    data = ask(build(FixedRouter("check", "cheap"))).json()
    assert data["choices"][0]["message"]["content"] == "answer from cheap"
    assert sorted(fake.calls) == ["cheap", "second"]
    assert data["router"]["cost_usd"] == pytest.approx(200 * 1.0 / 1e6 + 200 * 0.5 / 1e6)


def test_doubtful_answer_is_escalated_and_all_three_calls_are_billed(build, fake):
    data = ask(build(FixedRouter("check", "strong"))).json()
    assert data["model"] == "strong" and data["router"]["action"] == "escalated"
    assert data["router"]["cost_usd"] == pytest.approx(200 * (1 + 0.5 + 20) / 1e6)


def test_hard_prompt_goes_straight_to_the_strong_model(build, fake):
    assert ask(build(FixedRouter("strong"))).json()["router"]["action"] == "direct"
    assert fake.calls == ["strong"]


def test_easy_prompt_skips_the_second_opinion(build, fake):
    ask(build(FixedRouter("cheap")))
    assert fake.calls == ["cheap"]


def test_no_second_opinion_where_answers_cannot_be_compared(build, fake):
    ask(build(FixedRouter("check", "cheap")), "no options here")
    assert fake.calls == ["cheap"]


def test_repeated_request_comes_from_the_cache_for_free(build, fake):
    client = build(FixedRouter("cheap"))
    first, second = ask(client).json(), ask(client).json()
    assert second["router"]["action"] == "cached" and second["router"]["cost_usd"] == 0
    assert fake.calls == ["cheap"] and first["id"] != second["id"]


def test_random_answers_are_not_cached(build, fake):
    client = build(FixedRouter("cheap"))
    ask(client, temperature=1)
    ask(client, temperature=1)
    assert fake.calls == ["cheap", "cheap"]


def test_plans_do_not_share_cached_answers(build, fake):
    client = build(FixedRouter("cheap"))
    ask(client, model="auto-0.3")
    ask(client, model="auto-0.4")
    assert fake.calls == ["cheap", "cheap"]


def test_cheap_model_down_uses_the_strong_model(build, fake):
    fake.broken["cheap"] = 503
    assert ask(build(FixedRouter("check", "cheap"))).json()["model"] == "strong"


def test_second_opinion_down_is_passed_on_as_missing(build, fake):
    fake.broken["second"] = 503
    router = FixedRouter("check", "cheap")
    assert ask(build(router)).status_code == 200
    assert router.seen_second == [None]


@pytest.mark.parametrize("first", ["strong", "check"])
def test_strong_model_down_falls_back_and_is_not_cached(build, fake, first):
    fake.broken["strong"] = 503
    client = build(FixedRouter(first, "strong"))
    data = ask(client).json()
    assert data["model"] == "cheap" and data["router"]["action"] == "fallback"
    del fake.broken["strong"]
    assert ask(client).json()["model"] == "strong"


def test_an_empty_cheap_answer_is_never_returned(build, fake):
    fake.replies["cheap"] = " "
    data = ask(build(FixedRouter("check", "cheap"))).json()
    assert data["model"] == "strong"
    assert data["router"]["cost_usd"] == pytest.approx(200 * (1 + 0.5 + 20) / 1e6)


def test_an_empty_strong_answer_gives_the_cheap_one_but_is_still_billed(build, fake):
    fake.replies["strong"] = ""
    data = ask(build(FixedRouter("check", "strong"))).json()
    assert data["model"] == "cheap" and data["router"]["action"] == "fallback"
    assert data["router"]["cost_usd"] == pytest.approx(200 * (1 + 0.5 + 20) / 1e6)


def test_the_caller_learns_that_an_answer_was_cut_off(build, fake):
    fake.finish = "length"
    assert ask(build(FixedRouter("cheap"))).json()["choices"][0]["finish_reason"] == "length"


def test_every_model_down_gives_a_clear_error(build, fake):
    fake.broken = {"cheap": 503, "second": 503, "strong": 503}
    assert ask(build()).status_code == 502


def test_temporary_errors_are_retried_but_bad_requests_are_not(build, fake):
    fake.broken["strong"] = 429
    ask(build(FixedRouter("strong")))
    assert fake.calls.count("strong") == 2
    fake.calls.clear()
    fake.broken["strong"] = 400
    ask(build(FixedRouter("strong")), "another question")
    assert fake.calls.count("strong") == 1


def test_budget_limit_stops_strong_calls(build, fake):
    client = build(FixedRouter("strong"), budget=0.001)
    ask(client, "one")  # costs 0.004, so the limit is passed
    assert ask(client, "two").json()["router"]["action"] == "budget"
    assert fake.calls == ["strong", "cheap"]


def test_access_key_is_required_when_set(build):
    client = build(access_key="secret")
    assert ask(client).status_code == 401
    ok = client.post("/v1/route", json={"prompt": "hi"}, headers={"Authorization": "Bearer secret"})
    assert ok.status_code == 200


def test_rate_limit(build, monkeypatch):
    monkeypatch.setenv("REQUESTS_PER_MINUTE", "2")
    client = build(FixedRouter("cheap"))
    assert [ask(client, str(i)).status_code for i in range(3)] == [200, 200, 429]


@pytest.mark.parametrize(
    "change",
    [
        {"model": "gpt-4"},
        {"model": "auto-0.99"},
        {"messages": []},
        {"tools": []},
        {"temperature": 9},
        {"unknown_option": 1},
    ],
)
def test_unsupported_requests_are_refused(build, fake, change):
    assert ask(build(), **change).status_code == 422
    assert fake.calls == []


def test_feedback_stats_and_metrics(build):
    client = build(FixedRouter("cheap"))
    request_id = ask(client).json()["id"]
    assert client.post("/v1/feedback", json={"id": request_id, "correct": False}).json()["saved"]
    assert client.post("/v1/feedback", json={"id": "nope", "correct": True}).status_code == 404
    stats = client.get("/v1/stats").json()
    assert stats["requests"] == 1 and stats["rated_correct"] == 0
    assert stats["recent"][0]["score"] == 0.0
    assert stats["saved_share"] == pytest.approx(0.95)
    assert 'gateway_requests_total{action="kept"} 1.0' in client.get("/metrics").text
    assert "LLM cost router" in client.get("/").text


def test_prompt_text_is_never_stored(build, tmp_path):
    ask(build(FixedRouter("cheap")), "my secret salary is 12345")
    files = list(tmp_path.glob("traces.db*"))
    assert files and all(b"salary" not in f.read_bytes() for f in files)


def test_the_gateway_takes_the_plans_for_its_prices(monkeypatch, tmp_path):
    for name, model in (("CHEAP", "small"), ("SECOND", "small"), ("STRONG", "large")):
        monkeypatch.setenv(f"{name}_MODEL", model)
    monkeypatch.setenv("PROVIDER_API_KEY", "key")
    monkeypatch.setenv("TRACE_DB", str(tmp_path / "t.db"))
    config = load_config()
    for large, plan, gap in (([2, 2], "0.6", 2.0), ([90, 90], "0.25", 90.0)):
        config["gateway"]["prices"] = {"small": [1, 1], "large": large}
        gateway = from_environment(config)
        assert gateway.price_gap() == gap
        with TestClient(create_app(gateway, access_key="")) as client:
            stats = client.get("/v1/stats").json()
            assert stats["default_plan"] == plan and plan in stats["offline_results"]


def test_recorded_questions_run_through_the_real_router_without_any_call(build, fake):
    client = build(access_key="secret")
    overview = client.get("/v1/examples").json()
    names = [e["id"] for e in overview["examples"]]
    seen = set()
    for name in names:
        r = client.get(f"/v1/examples/{name}", params={"plan": "0.25"}).json()
        paid, answers = r["router"]["cost_usd"], r["answers"]
        checked = answers["cheap"]["cost_usd"]
        if r["router"]["asked_second"]:
            checked += answers["second_opinion"]["cost_usd"]
        extra = answers["strong"]["cost_usd"] if r["router"]["action"] == "escalated" else 0
        assert paid == pytest.approx(checked + extra)
        seen.add(r["router"]["action"])
    assert seen == {"kept", "escalated"} and fake.calls == []
    assert client.get(f"/v1/examples/{names[0]}", params={"plan": "0.99"}).status_code == 404


def test_visitors_share_a_few_open_questions(build, monkeypatch):
    monkeypatch.setenv("OPEN_REQUESTS_PER_DAY", "2")
    client = build(access_key="secret")
    assert [ask(client, text=str(i)).status_code for i in range(3)] == [200, 200, 429]
    wrong, right = ({"Authorization": f"Bearer {key}"} for key in ("guess", "secret"))
    body = {"model": "auto", "messages": [{"role": "user", "content": "Hi"}]}
    assert client.post("/v1/chat/completions", json=body, headers=wrong).status_code == 401
    assert client.post("/v1/chat/completions", json=body, headers=right).status_code == 200


def stream(client, text="What is 2 + 2?", **extra):
    """The events of a streamed answer, and the text they add up to."""
    response = ask(client, text, stream=True, **extra)
    assert response.status_code == 200
    lines = [line.removeprefix("data: ") for line in response.text.split("\n") if line]
    events = [json.loads(line) for line in lines if line != "[DONE]"]
    said = "".join(c["delta"].get("content", "") for e in events for c in e.get("choices", []))
    return events, said.strip(), lines[-1] == "[DONE]"


@pytest.mark.parametrize(
    "first, then, streamed, pieces",
    [
        ("strong", "", ["strong"], 3),  # certain from the question: every piece is passed on
        ("cheap", "", ["cheap"], 3),
        ("check", "strong", ["strong"], 3),  # after the check it is certain as well
        ("check", "cheap", [], 1),  # nothing may be shown before the check
    ],
)
def test_an_answer_streams_as_soon_as_it_is_certain(build, fake, first, then, streamed, pieces):
    client = build(FixedRouter(first, then))
    events, said, done = stream(client, stream_options={"include_usage": True})
    *text, last, usage = events
    model = "strong" if "strong" in (first, then) else "cheap"
    assert said == f"answer from {model}" and len(text) == pieces and done
    assert fake.streamed == streamed and last["model"] == model
    assert last["choices"][0]["finish_reason"] == "stop" and last["router"]["cost_usd"] > 0
    assert usage["usage"]["total_tokens"] == 200
    assert client.post("/v1/feedback", json={"id": last["id"], "correct": True}).json()["saved"]


def test_a_stream_falls_back_while_nothing_was_sent(build, fake):
    fake.broken["strong"] = 503
    events, said, done = stream(build(FixedRouter("strong")))
    assert said == "answer from cheap" and events[-1]["router"]["action"] == "fallback" and done
    fake.broken["cheap"] = 503
    assert ask(build(FixedRouter("strong")), "another", stream=True).status_code == 502


def test_a_broken_stream_ends_with_an_error_and_never_mixes_two_models(build, fake):
    fake.hang_up = True
    events, said, done = stream(build(FixedRouter("strong")))
    assert said == "answer" and "error" in events[-1] and not done
    assert fake.calls == ["strong"]


def test_strong_means_strong_or_an_error(build, fake):
    client = build(FixedRouter("cheap"), budget=0.005)
    data = ask(client, model="strong").json()
    assert data["model"] == "strong" and fake.calls == ["strong"]
    fake.broken["strong"] = 503
    assert ask(client, "two", model="strong").status_code == 502
    del fake.broken["strong"]
    ask(client, "three", model="strong")  # the second answer for 0.004 passes the limit
    assert ask(client, "four", model="strong").status_code == 402
    assert "cheap" not in fake.calls


def test_each_user_has_a_key_a_budget_and_a_rate_limit(build, monkeypatch, tmp_path):
    monkeypatch.setenv("USER_KEYS", "asha:key-a:0.001, ravi:key-r")
    monkeypatch.setenv("REQUESTS_PER_MINUTE", "2")
    client = build(FixedRouter("strong"))

    def act(key, text):
        client.headers["Authorization"] = f"Bearer {key}"
        response = ask(client, text)
        return response.json()["router"]["action"] if response.is_success else response.status_code

    assert [act("key-a", t) for t in "abc"] == ["direct", "budget", 429]
    assert [act("key-r", t) for t in "de"] == ["direct", "direct"]
    assert act("key-x", "f") == 401
    db = sqlite3.connect(tmp_path / "traces.db")
    assert dict(db.execute("SELECT user, COUNT(*) FROM requests GROUP BY user")) == {
        "asha": 2,
        "ravi": 2,
    }


@pytest.mark.parametrize("text", ["asha", "asha:", ":key", "asha:k, ravi:k", "asha:k:much"])
def test_unclear_user_keys_stop_the_start(text):
    with pytest.raises(ValueError):
        read_users(text)


def test_an_older_trace_file_still_opens(tmp_path):
    path = str(tmp_path / "old.db")
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE requests (id TEXT PRIMARY KEY, created REAL, cost REAL)")
    db.execute("INSERT INTO requests VALUES ('a', 1e12, 2.5)")
    db.commit()
    store = Store(path)
    assert store.spent_this_month() == store.spent_this_month("") == 2.5
