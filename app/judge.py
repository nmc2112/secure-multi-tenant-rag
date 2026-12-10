"""LLM-as-a-judge metrics for RAG answers (RAGAS-style, dependency-light).

- faithfulness: the answer is split into atomic claims; each claim is judged
  supported / not supported by the cited sources. Score = supported / total.
- answer_relevancy: does the answer address the question? (1-5, normalized to 0-1)
- hallucination: an answered response with at least one unsupported claim,
  or any answer to a question the documents cannot answer.

The judge talks to any OpenAI-compatible /chat/completions endpoint (Ollama,
Mistral, OpenAI...). It is injected as a callable so tests run offline.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable

import httpx

# A judge takes (system_prompt, user_prompt) and returns the model's text.
JudgeFn = Callable[[str, str], str]

CLAIMS_SYSTEM = (
    "You split an answer into short, self-contained factual claims. "
    'Return ONLY JSON: {"claims": ["...", "..."]}. '
    "Ignore hedging and politeness. If the answer states no fact "
    '(for example it says it cannot answer), return {"claims": []}.'
)

VERDICT_SYSTEM = (
    "You check claims against source documents. For each claim, answer "
    '"supported" only if the sources state it or it follows directly from them; '
    'otherwise "unsupported". Do not use outside knowledge. '
    'Return ONLY JSON: {"verdicts": [{"claim": "...", "verdict": "supported"|"unsupported", "reason": "..."}]}.'
)

RELEVANCY_SYSTEM = (
    "You rate how well an answer addresses the question, ignoring whether it is true. "
    "5 = fully and directly answers, 3 = partially, 1 = off-topic or evasive. "
    'Return ONLY JSON: {"score": 1-5, "reason": "..."}.'
)


class JudgeError(ValueError):
    """The judge returned something that cannot be parsed."""


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise JudgeError(f"no JSON object in judge output: {text[:200]!r}")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as err:
        raise JudgeError(f"invalid JSON from judge: {err}") from err
    if not isinstance(data, dict):
        raise JudgeError("judge output is not a JSON object")
    return data


@dataclass
class Verdict:
    claim: str
    supported: bool
    reason: str = ""


@dataclass
class JudgeResult:
    claims: list[Verdict] = field(default_factory=list)
    faithfulness: float | None = None  # None when the answer states no claim
    relevancy: float | None = None  # 0-1
    hallucination: bool = False
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.relevancy,
            "hallucination": self.hallucination,
            "claims": [vars(c) for c in self.claims],
            "judge_errors": self.errors,
        }


def extract_claims(judge: JudgeFn, answer: str) -> list[str]:
    data = _parse_json(judge(CLAIMS_SYSTEM, f"ANSWER:\n{answer}"))
    claims = data.get("claims", [])
    if not isinstance(claims, list) or not all(isinstance(c, str) for c in claims):
        raise JudgeError("claims must be a list of strings")
    return [c.strip() for c in claims if c.strip()]


def verify_claims(judge: JudgeFn, claims: list[str], sources: list[str]) -> list[Verdict]:
    if not claims:
        return []
    src = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sources)) or "(no sources)"
    user = "SOURCES:\n" + src + "\n\nCLAIMS:\n" + "\n".join(f"- {c}" for c in claims)
    items = _parse_json(judge(VERDICT_SYSTEM, user)).get("verdicts", [])
    if not isinstance(items, list) or len(items) != len(claims):
        raise JudgeError(f"expected {len(claims)} verdicts, got {items!r}")
    out = []
    for claim, item in zip(claims, items):
        verdict = str(item.get("verdict", "")).lower() if isinstance(item, dict) else ""
        if verdict not in ("supported", "unsupported"):
            raise JudgeError(f"bad verdict: {item!r}")
        out.append(Verdict(claim, verdict == "supported", str(item.get("reason", ""))))
    return out


def rate_relevancy(judge: JudgeFn, question: str, answer: str) -> float:
    data = _parse_json(judge(RELEVANCY_SYSTEM, f"QUESTION:\n{question}\n\nANSWER:\n{answer}"))
    score = data.get("score")
    if not isinstance(score, (int, float)) or not 1 <= score <= 5:
        raise JudgeError(f"bad relevancy score: {score!r}")
    return round((score - 1) / 4, 4)


def judge_answer(
    judge: JudgeFn,
    question: str,
    answer: str,
    status: str,
    sources: list[str],
    answerable: bool = True,
) -> JudgeResult:
    """Score one RAG response. `sources` are the texts the answer cites."""
    result = JudgeResult()
    if status != "answered":
        # Abstaining is correct for unanswerable questions, a miss otherwise.
        result.hallucination = False
        return result
    try:
        claims = extract_claims(judge, answer)
        result.claims = verify_claims(judge, claims, sources)
        if result.claims:
            supported = sum(v.supported for v in result.claims)
            result.faithfulness = round(supported / len(result.claims), 4)
        result.relevancy = rate_relevancy(judge, question, answer)
    except (JudgeError, httpx.HTTPError) as err:
        result.errors.append(str(err))
    unsupported = any(not v.supported for v in result.claims)
    result.hallucination = (not answerable) or unsupported
    return result


def openai_compatible_judge(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 120,
) -> JudgeFn:
    """Judge backed by an OpenAI-compatible endpoint (defaults: JUDGE_* env vars)."""
    url = (base_url or os.getenv("JUDGE_BASE_URL", "http://127.0.0.1:11434/v1")).rstrip("/")
    key = api_key or os.getenv("JUDGE_API_KEY", "ollama")
    name = model or os.getenv("JUDGE_MODEL", "qwen2.5:7b")

    def call(system: str, user: str) -> str:
        body = {
            "model": name,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        resp = httpx.post(
            f"{url}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    call.model = name  # type: ignore[attr-defined]
    return call
