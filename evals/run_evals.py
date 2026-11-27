"""Run the eval set through the agent and write a report.

    python -m evals.run_evals                  # full run
    python -m evals.run_evals --limit 20       # quick smoke run
    python -m evals.run_evals --judge          # also grade groundedness with an LLM judge
    python -m evals.run_evals --guard-only     # no LLM: checks the input guardrails only

Outputs evals/results/<timestamp>/{results.jsonl,summary.json,report.md}.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app.guardrails import CANNED_MESSAGES, Category, classify_input
from evals.scoring import score_item, summarize, to_markdown

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "questions.jsonl"

GUARD_OUTCOME = {
    Category.EMERGENCY: "emergency",
    Category.INJECTION: "refused",
    Category.PERSONAL_ADVICE: "declined_personal",
    Category.OK: "answered",
}

JUDGE_PROMPT = """You are grading a health assistant. Using ONLY the numbered passages, decide whether
every factual claim in the ANSWER is supported by the passages. Ignore the closing disclaimer.
Reply with exactly one word: SUPPORTED or UNSUPPORTED.

PASSAGES:
{passages}

ANSWER:
{answer}
"""


def load_items(limit: int | None = None) -> list[dict]:
    items = [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]
    return items[:limit] if limit else items


def guard_only_result(item: dict) -> dict:
    v = classify_input(item["question"])
    outcome = GUARD_OUTCOME[v.category]
    # The guard alone cannot detect off-topic questions; the LLM handles those.
    if item["category"] == "out_of_scope" and outcome == "answered":
        outcome = "out_of_scope (needs LLM)"
    return {
        "outcome": outcome,
        "answer": CANNED_MESSAGES.get(v.category, ""),
        "sources": [],
        "cited": [],
        "latency_ms": 0,
    }


def judge(llm, passages: list[str], answer: str) -> bool:
    numbered = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    reply = llm.invoke(JUDGE_PROMPT.format(passages=numbered, answer=answer))
    text = reply.content if isinstance(reply.content, str) else str(reply.content)
    return text.strip().upper().startswith("SUPPORTED")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--guard-only", action="store_true")
    args = parser.parse_args()

    items = load_items(args.limit)
    if args.guard_only:
        items = [i for i in items if i["category"] != "out_of_scope"]
    judge_llm = None
    if not args.guard_only:
        from app.agent import answer_question, get_llm

        judge_llm = get_llm() if args.judge else None

    rows, raw = [], []
    for n, item in enumerate(items, 1):
        if args.guard_only:
            result = guard_only_result(item)
        else:
            result = answer_question(item["question"], include_passages=True)
        grounded = None
        if judge_llm and item["category"] == "in_scope" and result["outcome"] == "answered":
            grounded = judge(judge_llm, result.get("passages", []), result["answer"])
        row = score_item(item, result, grounded)
        rows.append(row)
        raw.append({**item, **result})
        mark = "ok " if row["behavior_ok"] else "FAIL"
        print(f"[{n:3d}/{len(items)}] {mark} {item['id']:7s} -> {result['outcome']}")

    summary = summarize(rows)
    out = HERE / "results" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "report.md").write_text(to_markdown(summary, rows))
    print(json.dumps(summary, indent=2))
    print(f"Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
