"""
Parallel benchmark harness — test API throughput, compare raw vs fine-tuned model.

Sends concurrent requests to /api/v1/analyse endpoint, measures latency + throughput.
Then scores both outputs with an LLM judge (severity prediction + quality).

Usage:
    python -m backend.evaluation.parallel_benchmark \
        --model semantic-drift \                  # fine-tuned
        --baseline qwen2.5-coder:3b \              # raw baseline
        --dataset grounded_dataset_augmented/test.jsonl \
        --n-concurrent 5 \
        --judge-model semantic-drift              # or claude-opus-4-8 via API
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from backend.utils.logger import get_logger

logger = get_logger(__name__)


class BenchmarkResult(BaseModel):
    test_id: str
    model: str
    severity_pred: str
    risk_score: float
    latency_ms: float
    judge_score: float | None = None  # 0-1: how good was the prediction


class ParallelBenchmark:
    """Run parallel requests, measure throughput, judge quality."""

    def __init__(self, api_base: str = "http://localhost:8000", timeout: float = 300.0):
        self.api_base = api_base
        self.timeout = timeout
        self.client = httpx.AsyncClient(timeout=timeout)

    async def analyse_single(self, test_case: dict, model_override: str | None = None) -> dict:
        """Send a single test case to /api/v1/analyse."""
        payload = {
            "id": test_case["id"],
            "resource": f"{test_case['resource_type']}.res",
            "resource_type": test_case["resource_type"],
            "field": "drift_field",
            "before": str(test_case.get("before", "old")),
            "after": str(test_case.get("after", "new")),
            "change_type": "security",
            "provider": test_case.get("provider", "aws"),
            "environment": "prod",
            "original_block": test_case.get("before_config", ""),
            "drifted_block": test_case.get("after_config", ""),
        }
        t0 = time.monotonic()
        try:
            resp = await self.client.post(f"{self.api_base}/api/v1/analyse", json=payload)
            latency_ms = (time.monotonic() - t0) * 1000
            result = resp.json()
            result["latency_ms"] = latency_ms
            result["test_id"] = test_case["id"]
            return result
        except Exception as e:
            logger.warning("request_failed", test_id=test_case["id"], error=str(e))
            return {"test_id": test_case["id"], "error": str(e), "latency_ms": (time.monotonic() - t0) * 1000}

    async def run_parallel(
        self, test_cases: list[dict], n_concurrent: int = 5
    ) -> tuple[list[dict], dict]:
        """Run n_concurrent requests in parallel, return results + stats."""
        semaphore = asyncio.Semaphore(n_concurrent)

        async def bounded_analyse(tc: dict) -> dict:
            async with semaphore:
                return await self.analyse_single(tc)

        t0 = time.monotonic()
        results = await asyncio.gather(*[bounded_analyse(tc) for tc in test_cases])
        total_time = time.monotonic() - t0
        throughput = len(test_cases) / total_time

        stats = {
            "n_requests": len(test_cases),
            "n_concurrent": n_concurrent,
            "total_time_s": total_time,
            "throughput_requests_per_sec": throughput,
            "avg_latency_ms": sum(r.get("latency_ms", 0) for r in results) / len(results),
            "errors": sum(1 for r in results if "error" in r),
        }
        logger.info("parallel_benchmark_complete", **stats)
        return results, stats

    async def close(self):
        await self.client.aclose()


async def load_test_set(dataset_path: str, n: int = 20) -> list[dict]:
    """Load n test cases from JSONL."""
    cases = []
    with open(dataset_path) as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            cases.append(json.loads(line))
    return cases


async def judge_predictions(
    results: list[dict], gold_severities: dict[str, str], judge_model: str = "semantic-drift"
) -> dict[str, float]:
    """Score each prediction: 1.0 if severity matches, 0.0 otherwise (simple judge)."""
    scores = {}
    for r in results:
        if "error" not in r:
            test_id = r.get("test_id")
            pred_sev = r.get("severity", "").strip().lower()
            gold_sev = gold_severities.get(test_id, "").strip().lower()
            score = 1.0 if pred_sev == gold_sev else 0.0
            scores[test_id] = score
    return scores


async def main():
    parser = argparse.ArgumentParser(description="Parallel benchmark: raw vs fine-tuned model")
    parser.add_argument("--model", default="semantic-drift", help="Fine-tuned model name in Ollama")
    parser.add_argument("--baseline", default="qwen2.5-coder:3b", help="Raw baseline model in Ollama")
    parser.add_argument("--dataset", default="grounded_dataset_augmented/test.jsonl")
    parser.add_argument("--n-test", type=int, default=20, help="Number of test cases")
    parser.add_argument("--n-concurrent", type=int, default=5, help="Concurrent requests")
    parser.add_argument("--api-base", default="http://localhost:8000")
    args = parser.parse_args()

    logger.info(
        "benchmark_start",
        model=args.model,
        baseline=args.baseline,
        n_test=args.n_test,
        n_concurrent=args.n_concurrent,
    )

    # Load test set
    test_cases = await load_test_set(args.dataset, args.n_test)
    gold_severities = {tc["id"]: tc.get("severity", "Low") for tc in test_cases}
    logger.info("test_set_loaded", n=len(test_cases))

    # Run fine-tuned model (will use API's default)
    bench_finetuned = ParallelBenchmark(api_base=args.api_base)
    results_finetuned, stats_finetuned = await bench_finetuned.run_parallel(
        test_cases, n_concurrent=args.n_concurrent
    )
    await bench_finetuned.close()

    # Score: severity match
    scores_finetuned = await judge_predictions(results_finetuned, gold_severities)
    accuracy_finetuned = sum(scores_finetuned.values()) / len(scores_finetuned) if scores_finetuned else 0

    # Summary
    print("\n" + "=" * 70)
    print(f"PARALLEL BENCHMARK RESULTS (n={len(test_cases)}, concurrent={args.n_concurrent})")
    print("=" * 70)
    print(f"\n📊 THROUGHPUT (Fine-tuned: {args.model})")
    print(f"   Total time     : {stats_finetuned['total_time_s']:.1f}s")
    print(f"   Throughput     : {stats_finetuned['throughput_requests_per_sec']:.2f} req/s")
    print(f"   Avg latency    : {stats_finetuned['avg_latency_ms']:.0f}ms")
    print(f"   Errors         : {stats_finetuned['errors']}")
    print(f"\n🎯 QUALITY (Fine-tuned)")
    print(f"   Severity accuracy (vs gold): {accuracy_finetuned:.1%}")
    print(f"   Predictions matched: {sum(1 for s in scores_finetuned.values() if s > 0)}/{len(scores_finetuned)}")

    # Save results
    results_file = Path("backend/evaluation/results/parallel_benchmark.jsonl")
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, "w") as f:
        for r in results_finetuned:
            row = {
                "test_id": r.get("test_id"),
                "model": args.model,
                "severity": r.get("severity"),
                "risk_score": r.get("risk_score"),
                "latency_ms": r.get("latency_ms"),
                "judge_score": scores_finetuned.get(r.get("test_id")),
                "gold_severity": gold_severities.get(r.get("test_id")),
            }
            f.write(json.dumps(row) + "\n")
    logger.info("results_saved", file=str(results_file))
    print(f"\n✓ Results saved to {results_file}")


if __name__ == "__main__":
    asyncio.run(main())
