"""End-to-end evaluation: retrieval quality plus an LLM judge for faithfulness and correctness.

For every question in data/eval_set.jsonl:
1. retrieval: is the evidence sentence in the top-k sources? (no LLM needed)
2. answer: run the full pipeline
3. judge: a second, cheaper model grades the answer against the sources and the reference answer

Faithfulness and correctness are different things. An answer can be faithful
(everything it says is in the sources) but wrong (the sources were the wrong
ones), or correct but unfaithful (right, but from the model's own memory).
A RAG system should be both.

Run: DATABASE_URL=... ANTHROPIC_API_KEY=... python -m eval.run_eval
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

from app.chunking import DATA
from app.pipeline import NOT_FOUND, RAGPipeline

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-haiku-5-5")
HERE = Path(__file__).resolve().parent

# questions whose answer is NOT in the corpus; the right behaviour is to say so
OUT_OF_SCOPE = [
    "What is the recommended way to deploy a Django app?",
    "Who was the BDFL that approved PEP 8?",
    "How do I install packages with pip?",
]

JUDGE_SYSTEM = """You grade answers from a documentation chatbot. You get the sources it was given,
its answer, and a reference answer. Grade two things:

faithful: true if every factual claim in the answer is supported by the sources. An answer that
says it couldn't find the information is faithful.
correct: true if the answer agrees with the reference answer on the key point. Extra correct detail is fine.

Be strict about faithfulness: a claim that is true in general but not in the sources is NOT faithful."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "faithful": {"type": "boolean"},
        "correct": {"type": "boolean"},
    },
    "required": ["reasoning", "faithful", "correct"],
    "additionalProperties": False,
}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


async def judge(client, question: str, sources: str, answer: str, reference: str) -> dict:
    resp = await client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=1024,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": (
            f"<sources>\n{sources}\n</sources>\n\n<question>{question}</question>\n"
            f"<answer>{answer}</answer>\n<reference>{reference}</reference>")}],
        output_config={"format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    return json.loads(text)


async def evaluate(pipeline: RAGPipeline, judge_client, items: list[dict], k: int = 5) -> dict:
    rows = []
    for item in items:
        result = await pipeline.ask(item["question"], k)
        hit = any(h.doc == item["doc"] and norm(item["evidence"]) in norm(h.text) for h in result.sources)
        sources = pipeline.build_prompt(item["question"], result.sources)
        verdict = await judge(judge_client, item["question"], sources, result.answer, item["answer"])
        rows.append({"id": item["id"], "retrieval_hit": hit, "cost": result.cost, "cited": bool(result.cited),
                     "answer": result.answer, **verdict})

    abstained = 0
    for q in OUT_OF_SCOPE:
        result = await pipeline.ask(q, k)
        abstained += NOT_FOUND.lower().rstrip(".") in result.answer.lower()

    n = len(rows)
    return {
        "rows": rows,
        "retrieval_hit@k": sum(r["retrieval_hit"] for r in rows) / n,
        "faithfulness": sum(r["faithful"] for r in rows) / n,
        "correctness": sum(r["correct"] for r in rows) / n,
        "answers_with_citations": sum(r["cited"] for r in rows) / n,
        "out_of_scope_abstained": f"{abstained}/{len(OUT_OF_SCOPE)}",
        "avg_cost_per_answer": sum(r["cost"] for r in rows) / n,
    }


def write_report(summary: dict, path: Path = HERE / "results.md") -> None:
    lines = ["# RAG evaluation", "", "| metric | value |", "|---|---|"]
    for key in ("retrieval_hit@k", "faithfulness", "correctness", "answers_with_citations"):
        lines.append(f"| {key} | {summary[key]:.2f} |")
    lines.append(f"| out_of_scope_abstained | {summary['out_of_scope_abstained']} |")
    lines.append(f"| avg_cost_per_answer | ${summary['avg_cost_per_answer']:.5f} |")
    failures = [r for r in summary["rows"] if not (r["faithful"] and r["correct"])]
    lines += ["", f"## Failures ({len(failures)})", ""]
    for r in failures:
        lines.append(f"- **q{r['id']}** faithful={r['faithful']} correct={r['correct']} "
                     f"retrieval_hit={r['retrieval_hit']}: {r['reasoning']}")
    path.write_text("\n".join(lines) + "\n")


async def main() -> None:
    import anthropic

    from app.main import build_default_pipeline

    items = [json.loads(line) for line in (DATA / "eval_set.jsonl").read_text().splitlines() if line.strip()]
    pipeline = await build_default_pipeline()
    summary = await evaluate(pipeline, anthropic.AsyncAnthropic(), items)
    write_report(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
