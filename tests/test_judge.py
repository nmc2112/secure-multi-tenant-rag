"""Offline tests for the LLM-as-a-judge metrics (scripted judge, no network)."""
import json

import pytest

from app.judge import (
    CLAIMS_SYSTEM,
    RELEVANCY_SYSTEM,
    VERDICT_SYSTEM,
    JudgeError,
    _parse_json,
    judge_answer,
)


def scripted(claims, verdicts, relevancy=5):
    """A fake judge that answers by prompt type."""
    calls = []

    def judge(system, user):
        calls.append(system)
        if system == CLAIMS_SYSTEM:
            return json.dumps({"claims": claims})
        if system == VERDICT_SYSTEM:
            return json.dumps({"verdicts": [{"claim": c, "verdict": v} for c, v in zip(claims, verdicts)]})
        if system == RELEVANCY_SYSTEM:
            return json.dumps({"score": relevancy})
        raise AssertionError("unexpected prompt")

    judge.calls = calls
    return judge


def test_fully_supported_answer():
    j = scripted(["Staff work remotely 4 days a week."], ["supported"])
    r = judge_answer(j, "How many remote days?", "Four days.", "answered", ["Staff can work from home four days per week."])
    assert r.faithfulness == 1.0 and r.relevancy == 1.0 and r.hallucination is False


def test_partially_supported_answer_is_a_hallucination():
    j = scripted(["4 remote days.", "Plus Fridays off."], ["supported", "unsupported"], relevancy=4)
    r = judge_answer(j, "q", "a", "answered", ["src"])
    assert r.faithfulness == 0.5
    assert r.relevancy == 0.75
    assert r.hallucination is True


def test_answering_an_unanswerable_question_is_a_hallucination():
    j = scripted(["The CEO is Alice."], ["supported"])
    r = judge_answer(j, "Who is the CEO?", "Alice.", "answered", ["src"], answerable=False)
    assert r.hallucination is True


def test_abstention_skips_the_judge():
    j = scripted([], [])
    r = judge_answer(j, "q", "I cannot answer.", "insufficient_evidence", [], answerable=False)
    assert r.hallucination is False and j.calls == []


def test_judge_failure_is_recorded_not_raised():
    def broken(system, user):
        return "not json at all"

    r = judge_answer(broken, "q", "a", "answered", ["src"])
    assert r.errors and r.faithfulness is None


def test_parse_json_tolerates_code_fences():
    assert _parse_json('```json\n{"score": 3}\n```') == {"score": 3}
    with pytest.raises(JudgeError):
        _parse_json("no braces here")


def test_verdict_count_mismatch_is_an_error():
    def judge(system, user):
        if system == CLAIMS_SYSTEM:
            return json.dumps({"claims": ["a", "b"]})
        return json.dumps({"verdicts": [{"claim": "a", "verdict": "supported"}]})

    r = judge_answer(judge, "q", "a", "answered", ["src"])
    assert r.errors
