from types import SimpleNamespace
from unittest.mock import Mock

from app import llm
from app.metrics import must_include, unsupported_ratio
from scripts import run_eval


def test_required_facts_accept_alternatives_and_report_missing():
    result = must_include("The student receives grade 9.", ["9|H", "75%"])

    assert result == {"score": 0.5, "missing": ["75%"]}


def test_unsupported_ratio_flags_unsourced_claims():
    result = unsupported_ratio(
        "Students receive a guaranteed scholarship every year.",
        "Students must attend each course.",
    )

    assert result["ratio"] == 1.0
    assert result["unsupported"] == ["Students receive a guaranteed scholarship every year."]


def test_daily_quota_detection_handles_google_error_wording():
    assert llm._is_daily_quota_error(
        Exception("GenerateRequestsPerDayPerProject-FreeTier quota exceeded")
    )
    assert not llm._is_daily_quota_error(Exception("Requests per minute limit exceeded"))


def test_successful_chat_response_is_cached(monkeypatch, tmp_path):
    create = Mock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))],
        usage=None,
    ))
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(llm, "client", fake_client)
    monkeypatch.setattr(llm, "USE_CACHE", True)
    monkeypatch.setattr(llm, "CACHE_FILE", tmp_path / "cache.jsonl")
    monkeypatch.setattr(llm, "_cache", {})
    monkeypatch.setattr(llm, "_last_call", [0.0])
    monkeypatch.setattr(llm, "STATS", {"api_calls": 0, "cache_hits": 0})

    first = llm.chat_full("system", "question", model="test-model")
    second = llm.chat_full("system", "question", model="test-model")

    assert first == second
    assert first["text"] == "hello"
    assert create.call_count == 1
    assert llm.STATS["cache_hits"] == 1


def test_chat_retries_transient_server_errors(monkeypatch, tmp_path):
    class TransientServerError(Exception):
        pass

    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="recovered"))],
        usage=None,
    )
    create = Mock(side_effect=[TransientServerError()] * 3 + [response])
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(llm, "client", fake_client)
    monkeypatch.setattr(llm, "InternalServerError", TransientServerError)
    monkeypatch.setattr(llm, "USE_CACHE", True)
    monkeypatch.setattr(llm, "CACHE_FILE", tmp_path / "cache.jsonl")
    monkeypatch.setattr(llm, "_cache", {})
    monkeypatch.setattr(llm, "_last_call", [0.0])
    monkeypatch.setattr(llm, "MIN_INTERVAL", 0)
    monkeypatch.setattr(llm, "STATS", {"api_calls": 0, "cache_hits": 0})
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)

    result = llm.chat_full("system", "question", model="test-model")

    assert result["text"] == "recovered"
    assert create.call_count == 4


def test_evaluation_stops_after_first_case_error(monkeypatch, tmp_path):
    evaluated = []

    def fail_first_case(item, version):
        evaluated.append(item["question"])
        return {"question": item["question"], "error": "app: NotFoundError: model missing"}

    monkeypatch.setattr(run_eval, "evaluate_case", fail_first_case)
    monkeypatch.setattr(run_eval, "RUNS", tmp_path)
    data = [{"question": "first"}, {"question": "second"}]

    run = run_eval.run_version("v1", data, "test-commit")

    assert evaluated == ["first"]
    assert run["complete"] is False
    assert run["cases"][0]["error"] == "app: NotFoundError: model missing"


def test_deterministic_failure_skips_paid_judge_call(monkeypatch):
    judge_calls = []
    item = {
        "question": "What is the required code?",
        "context": "The required code is 7.",
        "expected": "The required code is 7.",
        "must_include": ["7"],
    }
    monkeypatch.setattr(
        run_eval.llm,
        "answer",
        lambda *args: {"answer": "The required code is 8.", "latency_ms": 1, "tokens": 1},
    )
    monkeypatch.setattr(run_eval, "make_metrics", lambda *_: judge_calls.append(True))

    result = run_eval.evaluate_case(item, "v1")

    assert result["passed"] is False
    assert result["det_failures"]
    assert judge_calls == []
