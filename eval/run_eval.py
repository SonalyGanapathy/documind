"""Evaluate DocuMind end to end against a question/answer dataset.

Runs every question through the live API, then uses an LLM judge to score
each answer against the expected answer.

Metrics:
  - Correctness:   share of answers the judge marks correct
  - Citation hit:  share of answers that cite the expected source file
  - Grounded:      share of answers that passed the agent's self-check
  - Latency:       average and p95 response time

Usage (with the API running and sample_docs indexed):
    python -m eval.run_eval --api http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

import httpx
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

HERE = Path(__file__).parent


class Judgement(BaseModel):
    correct: bool
    reason: str


JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade answers from a document Q&A system. Mark correct=true if the "
            "answer contains the key facts of the expected answer and nothing that "
            "contradicts it. Extra correct detail is fine. If the expected answer says "
            "the information isn't available, the answer is correct only if it says so.",
        ),
        ("human", "Question: {question}\nExpected: {expected}\nAnswer: {answer}"),
    ]
)


def run(api_url: str, dataset: Path, judge_model: str) -> dict:
    judge = JUDGE_PROMPT | ChatOpenAI(model=judge_model, temperature=0).with_structured_output(
        Judgement
    )
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line]
    results = []

    with httpx.Client(base_url=api_url, timeout=120) as client:
        for row in rows:
            response = client.post("/ask", json={"question": row["question"]})
            response.raise_for_status()
            out = response.json()
            verdict = judge.invoke(
                {"question": row["question"], "expected": row["expected"], "answer": out["answer"]}
            )
            cited = row["source"] is None or any(row["source"] in c for c in out["citations"])
            results.append(
                {
                    **row,
                    **out,
                    "correct": verdict.correct,
                    "reason": verdict.reason,
                    "citation_hit": cited,
                }
            )
            print(f"[{'PASS' if verdict.correct else 'FAIL'}] {row['question']}")

    latencies = sorted(r["latency_ms"] for r in results)
    n = len(results)
    return {
        "results": results,
        "metrics": {
            "questions": n,
            "correctness": sum(r["correct"] for r in results) / n,
            "citation_hit_rate": sum(r["citation_hit"] for r in results) / n,
            "grounded_rate": sum(r["grounded"] for r in results) / n,
            "avg_latency_ms": round(statistics.mean(latencies)),
            "p95_latency_ms": latencies[min(n - 1, int(0.95 * n))],
        },
    }


def write_report(report: dict, path: Path) -> None:
    m = report["metrics"]
    lines = [
        "# DocuMind Evaluation Report",
        "",
        f"Run at {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Questions | {m['questions']} |",
        f"| Correctness | {m['correctness']:.0%} |",
        f"| Citation hit rate | {m['citation_hit_rate']:.0%} |",
        f"| Grounded rate | {m['grounded_rate']:.0%} |",
        f"| Avg latency | {m['avg_latency_ms']} ms |",
        f"| p95 latency | {m['p95_latency_ms']} ms |",
        "",
        "## Results",
        "",
        "| Question | Correct | Cited source | Answer |",
        "|---|---|---|---|",
    ]
    for r in report["results"]:
        answer = r["answer"].replace("\n", " ").replace("|", "\\|")
        lines.append(
            f"| {r['question']} | {'✅' if r['correct'] else '❌'} | "
            f"{'✅' if r['citation_hit'] else '❌'} | {answer} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset.jsonl")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--out", type=Path, default=HERE / "results.md")
    args = parser.parse_args()

    report = run(args.api, args.dataset, args.judge_model)
    write_report(report, args.out)
    print(json.dumps(report["metrics"], indent=2))
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
