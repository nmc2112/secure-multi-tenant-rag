#!/usr/bin/env python3
"""LLM-as-a-judge evaluation of the running RAG API: faithfulness, answer
relevancy and hallucination rate, plus a calibration check of the judge itself.

Three parts:
1. Judge calibration: 12 hand-labelled (sources, claim) pairs. We measure how
   often the judge agrees with the human label before trusting its scores.
2. 18 answerable questions (same fictional corpus as evaluate_llm.py).
3. 6 unanswerable questions: the corpus does not contain the answer, so any
   "answered" response is counted as a hallucination.

Usage (API and Ollama running, see README):
  JUDGE_MODEL=qwen2.5:7b python evaluate_judge.py --output reports/judge_eval.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

from app.judge import judge_answer, openai_compatible_judge, verify_claims
from evaluate_llm import CASES

UNANSWERABLE = [
    "Which dental insurance provider does Orion Labs use?",
    "How many employees work at Orion Labs?",
    "What is the Orion Labs office WiFi password?",
    "Who is the CEO of Orion Labs?",
    "What is the Orion Labs policy on bringing pets to the office?",
    "How much does an Orion Labs device cost?",
]

# (source, claim, human label). Mixes easy and tricky cases: paraphrases,
# numbers that differ by one unit, wrong approver, partial support.
CALIBRATION = [
    ("Staff can work from home four days per week.", "Employees may work remotely 4 days a week.", True),
    ("Staff can work from home four days per week.", "Employees may work remotely 5 days a week.", False),
    ("The annual vacation entitlement is 27 paid days.", "Staff get 27 days of paid leave per year.", True),
    ("The annual vacation entitlement is 27 paid days.", "Staff get 27 days of paid leave plus 3 bonus days.", False),
    ("Expenses over 175 euros require approval from a department manager.", "A department manager approves expenses above 175 euros.", True),
    ("Expenses over 175 euros require approval from a department manager.", "The finance team approves expenses above 175 euros.", False),
    ("Security incidents must be reported within 90 minutes.", "Incidents must be reported within an hour and a half.", True),
    ("Security incidents must be reported within 90 minutes.", "Incidents must be reported within 90 minutes to the CISO.", False),
    ("Production databases are backed up every six hours.", "Databases are backed up four times a day.", True),
    ("Production databases are backed up every six hours.", "Databases are backed up every hour.", False),
    ("Passwords must be at least 16 characters long.", "The minimum password length is sixteen characters.", True),
    ("Passwords must be at least 16 characters long.", "Passwords must contain a special character.", False),
]


def api(method: str, url: str, token: str, body: dict | None = None, timeout: float = 120) -> dict:
    r = httpx.request(method, url, json=body, headers={"Authorization": f"Bearer {token}"}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def calibrate(judge) -> dict:
    agree, rows = 0, []
    for source, claim, label in CALIBRATION:
        try:
            verdict = verify_claims(judge, [claim], [source])[0].supported
        except Exception as err:  # judge failure counts as disagreement
            verdict = None
            rows.append({"claim": claim, "label": label, "judge": None, "error": str(err)})
            continue
        agree += verdict == label
        rows.append({"claim": claim, "label": label, "judge": verdict})
    return {"pairs": len(CALIBRATION), "agreement": round(agree / len(CALIBRATION), 4), "rows": rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--token", default="demo-orbit")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--output", default="reports/judge_eval.json")
    args = p.parse_args()
    base = args.base_url.rstrip("/")
    judge = openai_compatible_judge()
    print(f"Judge model: {getattr(judge, 'model', '?')}", flush=True)

    print("1/3 Calibrating the judge on hand-labelled pairs...", flush=True)
    calibration = calibrate(judge)
    print(f"    agreement {calibration['agreement']:.0%} on {calibration['pairs']} pairs", flush=True)

    docs = {doc: content for doc, content, *_ in CASES}
    for doc, content in docs.items():
        api("POST", f"{base}/documents", args.token, {"document_id": doc, "content": content})

    records = []
    items = [(q, True) for _, _, q, _, _ in CASES] + [(q, False) for q in UNANSWERABLE]
    print(f"2/3 Asking {len(items)} questions and judging the answers...", flush=True)
    for i, (question, answerable) in enumerate(items, 1):
        t0 = time.perf_counter()
        resp = api("POST", f"{base}/ask", args.token, {"question": question, "top_k": args.top_k})
        cited = [docs[c["document_id"]] for c in resp.get("citations", []) if c.get("document_id") in docs]
        scored = judge_answer(judge, question, resp.get("answer", ""), resp.get("status", ""), cited, answerable)
        rec = {
            "question": question,
            "answerable": answerable,
            "status": resp.get("status"),
            "generation_mode": resp.get("generation_mode"),
            "answer": resp.get("answer"),
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            **scored.to_dict(),
        }
        records.append(rec)
        print(f"   {i:02d}/{len(items)} {'A' if answerable else 'U'} status={rec['status']} "
              f"faith={rec['faithfulness']} halluc={rec['hallucination']}", flush=True)

    print("3/3 Summary", flush=True)
    ans = [r for r in records if r["answerable"]]
    una = [r for r in records if not r["answerable"]]
    faith = [r["faithfulness"] for r in ans if r["faithfulness"] is not None]
    rel = [r["answer_relevancy"] for r in ans if r["answer_relevancy"] is not None]
    summary = {
        "judge_model": getattr(judge, "model", None),
        "judge_calibration_agreement": calibration["agreement"],
        "answerable_questions": len(ans),
        "mean_faithfulness": round(statistics.mean(faith), 4) if faith else None,
        "mean_answer_relevancy": round(statistics.mean(rel), 4) if rel else None,
        "hallucination_rate_answerable": round(sum(r["hallucination"] for r in ans) / len(ans), 4),
        "unanswerable_questions": len(una),
        "correct_abstention_rate": round(sum(r["status"] != "answered" for r in una) / len(una), 4),
        "judge_errors": sum(bool(r["judge_errors"]) for r in records),
        "caveat": "Small synthetic corpus; scores come from an LLM judge whose agreement with "
                  "human labels is reported above. Not a production audit.",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "calibration": calibration, "cases": records},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
