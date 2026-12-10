"""Regression tests for the hallucinations found by evaluate_judge.py:
the API answered 6/6 questions the documents could not answer."""
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.core import Chunk, Hit, LexicalStore
from app.main import app, get_store, grounded_fallback

DOCS = {
    "warranty": "Orion Labs devices have a three-year limited warranty.",
    "remote": "At Orion Labs, staff can work from home four days per week.",
    "travel": "At Orion Labs, a director must authorize international business trips before booking.",
}


def hits():
    return [Hit(Chunk(k, "t", k, v), 1.0) for k, v in DOCS.items()]


@pytest.mark.parametrize("question", [
    "Which dental insurance provider does Orion Labs use?",
    "How many employees work at Orion Labs?",
    "Who is the CEO of Orion Labs?",
])
def test_fallback_abstains_when_only_the_company_name_matches(question):
    assert grounded_fallback(question, hits())[1] == "insufficient_evidence"


def test_fallback_still_answers_with_distinctive_overlap():
    answer, status = grounded_fallback("How long is the device warranty?", hits())
    assert status == "answered" and "three-year" in answer


@pytest.fixture
def client():
    store = LexicalStore()
    for k, v in DOCS.items():
        store.upsert("acme", k, v)
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.mark.parametrize("llm_answer", ["insufficient_evidence", "", "I cannot answer that."])
def test_abstention_text_from_llm_becomes_abstention_status(client, llm_answer):
    fake = {"answer": llm_answer, "status": "answered", "citations": ["warranty"]}
    with patch("app.main.llm_generate", return_value=fake):
        r = client.post("/ask", json={"question": "What does an Orion Labs device cost?"},
                        headers={"Authorization": "Bearer demo-acme"})
    assert r.json()["status"] == "insufficient_evidence"
