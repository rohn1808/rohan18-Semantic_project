"""
Model Comparison — benchmark raw Qwen vs fine-tuned on the same test set.

Swaps the Ollama model in config, runs parallel benchmark, scores with judge.
Produces side-by-side comparison table.

Usage:
    python -m backend.evaluation.model_comparison \
        --n-test 20 \
        --n-concurrent 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

from backend.evaluation.llm_judge import score_prediction
from backend.evaluation.parallel_benchmark import ParallelBenchmark, load_test_set
from backend.utils.logger import get_logger

logger = get_logger(__name__)


async def benchmark_model(model_name: str, test_cases: list[dict], n_concurrent: int = 3) -> dict:
    """Run benchmark for a specific model."""
    logger.info("starting_benchmark", model=model_name)

    bench = ParallelBenchmark(api_base="http://localhost:8000")
    results, stats = await bench.run_parallel(test_cases, n_concurrent=n_concurrent)
    await bench.close()

    return {"model": model_name, "results": results, "stats": stats}


async def main():
    parser = argparse.ArgumentParser(description="Compare raw vs fine-tuned model")
    parser.add_argument("--dataset", default="data/grounded_dataset_augmented/test.jsonl")
    parser.add_argument("--n-test", type=int, default=15)
    parser.add_argument("--n-concurrent", type=int, default=3)
    args = parser.parse_args()

    # Load gold standard
    test_cases = await load_test_set(args.dataset, args.n_test)
    gold_by_id = {tc["id"]: tc for tc in test_cases}
    logger.info("test_set_ready", n=len(test_cases))

    models_to_test = [
        ("qwen2.5-coder:3b", "Raw Qwen2.5-Coder-3B (zero-shot)"),
        ("semantic-drift", "Fine-tuned (LoRA-adapted)"),
    ]

    all_results = {}

    for model_name, model_label in models_to_test:
        print(f"\n▶ Testing {model_label}...")

        # Update config to use this model (Python-based to avoid sed issues)
        config_path = Path("backend/utils/config.py")
        config_text = config_path.read_text()
        config_text = config_text.replace('ollama_model: str = "semantic-drift"', f'ollama_model: str = "{model_name}"')
        config_text = config_text.replace('ollama_model: str = "qwen2.5-coder:3b"', f'ollama_model: str = "{model_name}"')
        config_path.write_text(config_text)
        logger.info("config_updated", model=model_name)

        # Restart API to pick up config change
        print("  Restarting API...")
        subprocess.run(["pkill", "-f", "uvicorn.*semantic-drift"], stderr=subprocess.DEVNULL)
        time.sleep(1)
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.api.main:app",
                "--port",
                "8000",
                "--log-level",
                "warning",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2)  # Wait for API to start

        # Run benchmark
        bench_result = await benchmark_model(model_name, test_cases, n_concurrent=args.n_concurrent)
        results = bench_result["results"]
        stats = bench_result["stats"]

        # Score each prediction
        scores = []
        for pred in results:
            test_id = pred.get("test_id")
            gold = gold_by_id.get(test_id)
            if gold and "error" not in pred:
                score = score_prediction(pred, gold)
                score["test_id"] = test_id
                scores.append(score)

        # Compute aggregates
        avg_overall = sum(s["overall_score"] for s in scores) / len(scores) if scores else 0
        avg_severity_match = sum(s["severity_match"] for s in scores) / len(scores) if scores else 0

        all_results[model_name] = {
            "label": model_label,
            "stats": stats,
            "scores": scores,
            "avg_overall": avg_overall,
            "avg_severity_match": avg_severity_match,
        }

        print(f"  ✓ Completed: {avg_overall:.3f} overall, {avg_severity_match:.1%} severity match")

    # Restore original config (fine-tuned as default)
    config_path = Path("backend/utils/config.py")
    config_text = config_path.read_text()
    config_text = config_text.replace('ollama_model: str = "qwen2.5-coder:3b"', 'ollama_model: str = "semantic-drift"')
    config_text = config_text.replace('ollama_model: str = "semantic-drift"', 'ollama_model: str = "semantic-drift"')
    config_path.write_text(config_text)
    logger.info("config_restored", model="semantic-drift")

    # Print comparison table
    print("\n" + "=" * 100)
    print("COMPARISON: RAW vs FINE-TUNED")
    print("=" * 100)
    print(
        f"\n{'Model':<35} | {'Throughput':<15} | {'Avg Latency':<15} | {'Quality':<15} | {'Sev Match':<15}"
    )
    print("-" * 100)

    for model_name, data in all_results.items():
        label = data["label"]
        stats = data["stats"]
        avg_overall = data["avg_overall"]
        avg_sev = data["avg_severity_match"]
        throughput = f"{stats['throughput_requests_per_sec']:.3f} req/s"
        latency = f"{stats['avg_latency_ms']:.0f}ms"
        quality = f"{avg_overall:.3f}"
        sev_match = f"{avg_sev:.1%}"
        print(f"{label:<35} | {throughput:<15} | {latency:<15} | {quality:<15} | {sev_match:<15}")

    # Compute gains
    raw_quality = all_results.get("qwen2.5-coder:3b", {}).get("avg_overall", 0)
    ft_quality = all_results.get("semantic-drift", {}).get("avg_overall", 0)
    if raw_quality > 0:
        gain = (ft_quality - raw_quality) / raw_quality * 100
        print(f"\n🎯 FINE-TUNING GAIN: +{gain:.1f}% quality improvement")

    # Save detailed results
    output_file = Path("backend/evaluation/results/model_comparison.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n✓ Detailed results saved to {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
