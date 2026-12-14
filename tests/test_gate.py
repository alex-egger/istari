"""The tool-calling gate: verdicts, rate aggregation, and check logic."""

from __future__ import annotations

import httpx
import pytest

from istari.bench import toolcall


def check(name="single", passed=True, error=False, attempts=1, successes=None):
    return toolcall.Check(
        name=name, passed=passed, detail="d", error=error, attempts=attempts,
        successes=int(passed) if successes is None else successes,
    )


def stub_chat(responses):
    """Replace toolcall.chat with a canned response queue."""
    queue = iter(responses)

    def _chat(base_url, model, messages, tools=None, max_tokens=512,
              timeout=600.0, attempts=2):
        return next(queue)

    return _chat


# ---------- verdict ----------

def test_verdict_pass_when_everything_clean():
    assert toolcall.verdict([check("a"), check("b")]) == "pass"


def test_verdict_inconclusive_beats_fail():
    # A transport error is not a capability verdict; this is what stopped
    # Granite being deleted on the strength of a slow server.
    assert toolcall.verdict([check("a", passed=False, error=True)]) == "inconclusive"


def test_verdict_fails_below_threshold():
    c = check("a", passed=False, attempts=3, successes=2)
    assert toolcall.verdict([c], threshold=0.8) == "fail"
    assert toolcall.verdict([c], threshold=0.6) == "pass"


def test_verdict_threshold_is_inclusive_at_boundary():
    assert toolcall.verdict([check("a", attempts=5, successes=4)], threshold=0.8) == "pass"


def test_verdict_ignores_checks_with_no_attempts():
    assert toolcall.verdict([check("a", attempts=0, successes=0)]) == "pass"


# ---------- _repeat ----------

def test_repeat_reports_rate_not_a_coin_flip():
    results = [check("x"), check("x", passed=False), check("x")]
    out = toolcall._repeat("single", lambda *a: results.pop(0), "http://x", "m", 3)
    assert out.attempts == 3
    assert out.successes == 2
    assert out.passed is False
    assert "2/3 ok" in out.detail


def test_any_transport_error_makes_the_check_an_infrastructure_outcome():
    # Regression: one timeout among two answers was majority-rule "not an
    # error", so its 2/3 rate fell below the threshold and the gate reported a
    # capability fail - the contradiction that once deleted a model.
    one_error = [check("x"), check("x", passed=False, error=True), check("x")]
    out = toolcall._repeat("single", lambda *a: one_error.pop(0), "http://x", "m", 3)
    assert out.error is True
    assert toolcall.verdict([out]) == "inconclusive"


def test_repeat_passes_at_the_rate_the_verdict_passes_at():
    # Four of five answers is not unanimity, and it is above the 0.8 the
    # verdict applies; the check must not disagree with the verdict about it.
    results = [check("x")] * 4 + [check("x", passed=False)]
    out = toolcall._repeat("single", lambda *a: results.pop(0), "http://x", "m", 5, 0.8)
    assert (out.successes, out.attempts) == (4, 5)
    assert out.passed is True
    assert "4/5 ok" in out.detail
    assert toolcall.verdict([out], threshold=0.8) == "pass"


def test_repeat_fails_below_the_threshold_it_is_given():
    results = [check("x")] * 4 + [check("x", passed=False)]
    out = toolcall._repeat("single", lambda *a: results.pop(0), "http://x", "m", 5, 0.9)
    assert out.passed is False
    assert toolcall.verdict([out], threshold=0.9) == "fail"


def test_run_gate_judges_each_check_by_the_threshold_it_is_given(monkeypatch):
    """--threshold has to move the checks and the verdict together."""
    def stub(name):
        answers = [True, True, True, True, False]
        queue: list[bool] = []

        def _check(base_url, model):
            if not queue:
                queue.extend(answers)  # one run_gate call's worth, refilled per call
            return check(name, passed=queue.pop(0))

        return _check

    for name in ("single", "multi_turn", "irrelevance"):
        monkeypatch.setattr(toolcall, f"check_{name}", stub(name))

    props = {"chat_template_caps": {"supports_tool_calls": True}}
    lenient = toolcall.run_gate("http://x", "m", props, repeats=5, threshold=0.8)
    assert all(c.passed for c in lenient if c.name != "template")
    assert toolcall.verdict(lenient, threshold=0.8) == "pass"

    strict = toolcall.run_gate("http://x", "m", props, repeats=5, threshold=0.9)
    assert not strict[1].passed
    assert toolcall.verdict(strict, threshold=0.9) == "fail"


# ---------- static template check ----------

def test_template_check_prefers_caps():
    ok = toolcall.template_supports_tools({"chat_template_caps": {"supports_tool_calls": True}})
    assert ok.passed and ok.successes == 1
    bad = toolcall.template_supports_tools({"chat_template_caps": {"supports_tool_calls": False}})
    assert not bad.passed and bad.successes == 0


def test_template_check_falls_back_to_scanning():
    assert toolcall.template_supports_tools({"chat_template": "{% if tools %}x{% endif %}"}).passed
    assert not toolcall.template_supports_tools({"chat_template": "plain template"}).passed


# ---------- single ----------

def weather_call(city="Lisbon", name="get_weather", arguments=None):
    return {"choices": [{"message": {"tool_calls": [
        {"id": "call_1", "function": {
            "name": name,
            "arguments": arguments if arguments is not None else f'{{"city": "{city}"}}',
        }}]}}]}


def test_check_single_accepts_correct_call(monkeypatch):
    monkeypatch.setattr(toolcall, "chat", stub_chat([weather_call()]))
    assert toolcall.check_single("http://x", "m").passed


def test_check_single_rejects_wrong_tool(monkeypatch):
    monkeypatch.setattr(toolcall, "chat", stub_chat([weather_call(name="run_tests")]))
    c = toolcall.check_single("http://x", "m")
    assert not c.passed and "wrong tool" in c.detail


def test_check_single_rejects_bad_argument(monkeypatch):
    monkeypatch.setattr(toolcall, "chat", stub_chat([weather_call(city="Berlin")]))
    c = toolcall.check_single("http://x", "m")
    assert not c.passed and "bad city" in c.detail


def test_check_single_rejects_non_json_arguments(monkeypatch):
    monkeypatch.setattr(toolcall, "chat", stub_chat([weather_call(arguments="not json")]))
    c = toolcall.check_single("http://x", "m")
    assert not c.passed and "not JSON" in c.detail


def test_check_single_rejects_no_call(monkeypatch):
    monkeypatch.setattr(toolcall, "chat", stub_chat([
        {"choices": [{"message": {"content": "It is sunny."}}]}]))
    c = toolcall.check_single("http://x", "m")
    assert not c.passed and "no tool_calls" in c.detail


def test_check_single_flags_transport_failure(monkeypatch):
    def boom(*a, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(toolcall, "chat", boom)
    c = toolcall.check_single("http://x", "m")
    assert c.error is True and not c.passed


# ---------- multi-turn ----------

def test_multi_turn_happy_path(monkeypatch):
    second = {"choices": [{"message": {"content": "It is 18 degrees with light rain."}}]}
    monkeypatch.setattr(toolcall, "chat", stub_chat([weather_call(), second]))
    assert toolcall.check_multi_turn("http://x", "m").passed


def test_multi_turn_fails_when_model_loops(monkeypatch):
    monkeypatch.setattr(toolcall, "chat", stub_chat([weather_call(), weather_call()]))
    c = toolcall.check_multi_turn("http://x", "m")
    assert not c.passed and "again" in c.detail


def test_multi_turn_fails_when_answer_ignores_result(monkeypatch):
    second = {"choices": [{"message": {"content": "I have no idea."}}]}
    monkeypatch.setattr(toolcall, "chat", stub_chat([weather_call(), second]))
    c = toolcall.check_multi_turn("http://x", "m")
    assert not c.passed and "ignores the tool result" in c.detail


def test_multi_turn_fails_without_first_call(monkeypatch):
    first = {"choices": [{"message": {"content": "It is sunny."}}]}
    monkeypatch.setattr(toolcall, "chat", stub_chat([first]))
    c = toolcall.check_multi_turn("http://x", "m")
    assert not c.passed and "first turn" in c.detail


# ---------- irrelevance ----------

def test_irrelevance_rejects_unprompted_call(monkeypatch):
    resp = {"choices": [{"message": {"tool_calls": [
        {"function": {"name": "search_docs", "arguments": "{}"}}]}}]}
    monkeypatch.setattr(toolcall, "chat", stub_chat([resp]))
    c = toolcall.check_irrelevance("http://x", "m")
    assert not c.passed and "search_docs" in c.detail


def test_irrelevance_accepts_plain_answer(monkeypatch):
    resp = {"choices": [{"message": {"content": "Waves roll in, / salt on the wind..."}}]}
    monkeypatch.setattr(toolcall, "chat", stub_chat([resp]))
    assert toolcall.check_irrelevance("http://x", "m").passed


# ---------- chat transport ----------

class _Resp:
    def raise_for_status(self):
        return None

    def json(self):
        return {"ok": True}


def _client_factory(fail_times):
    state = {"n": 0}

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None):
            state["n"] += 1
            if state["n"] <= fail_times:
                raise httpx.ConnectError("boom")
            return _Resp()

    return FakeClient, state


def test_chat_retries_once_then_succeeds(monkeypatch):
    factory, state = _client_factory(fail_times=1)
    monkeypatch.setattr(toolcall.httpx, "Client", factory)
    monkeypatch.setattr(toolcall.time, "sleep", lambda s: None)
    assert toolcall.chat("http://x", "m", []) == {"ok": True}
    assert state["n"] == 2


def test_chat_raises_when_attempts_exhausted(monkeypatch):
    factory, state = _client_factory(fail_times=99)
    monkeypatch.setattr(toolcall.httpx, "Client", factory)
    monkeypatch.setattr(toolcall.time, "sleep", lambda s: None)
    with pytest.raises(httpx.HTTPError):
        toolcall.chat("http://x", "m", [], attempts=2)
    assert state["n"] == 2
