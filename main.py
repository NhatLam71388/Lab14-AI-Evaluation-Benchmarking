import asyncio
import json
import os
import re
import time
from typing import Dict, List

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from agent.main_agent import MainAgent
from engine.llm_judge import LLMJudge, compute_consensus_metrics
from engine.retrieval_eval import RetrievalEvaluator
from engine.runner import BenchmarkRunner


RELEASE_THRESHOLDS = {
    "avg_score": 3.5,
    "hit_rate": 0.80,
    "agreement_rate": 0.70,
}

ROLLBACK_TRIGGERS = {
    "score_regression": -0.10,
}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[\wÀ-ỹ]+", text.lower(), flags=re.UNICODE))


class ExpertEvaluator:
    def __init__(self):
        self.retrieval = RetrievalEvaluator()

    async def score(self, case: Dict, resp: Dict) -> Dict:
        expected_ids = case.get("expected_retrieval_ids", [])
        retrieved_ids = resp.get("retrieved_ids", [])
        hit_rate = self.retrieval.calculate_hit_rate(expected_ids, retrieved_ids, top_k=3)
        mrr = self.retrieval.calculate_mrr(expected_ids, retrieved_ids)

        expected_tokens = _tokens(case.get("expected_answer", ""))
        answer_tokens = _tokens(resp.get("answer", ""))
        overlap = len(expected_tokens & answer_tokens) / max(len(expected_tokens), 1)
        context_text = " ".join(resp.get("contexts", []))
        context_tokens = _tokens(context_text)
        faithfulness = len(answer_tokens & context_tokens) / max(len(answer_tokens), 1) if answer_tokens else 0.0

        return {
            "faithfulness": round(faithfulness, 3),
            "relevancy": round(overlap, 3),
            "retrieval": {
                "hit_rate": hit_rate,
                "mrr": mrr,
            },
        }


def load_dataset(path: str = "data/golden_set.jsonl") -> List[Dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run python data/synthetic_gen.py first.")
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize_results(agent_version: str, results: List[Dict], elapsed: float) -> Dict:
    total = len(results)
    judge_results = [r["judge"] for r in results]
    consensus = compute_consensus_metrics(judge_results)
    latencies = sorted(r["latency"] for r in results)
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0

    pass_count = sum(1 for r in results if r["status"] == "pass")
    total_cost = sum(r.get("cost_usd", 0.0) for r in results)
    total_tokens = sum(r.get("tokens_used", 0) for r in results)

    return {
        "metadata": {
            "version": agent_version,
            "total": total,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "metrics": {
            "avg_score": round(sum(r["judge"]["final_score"] for r in results) / max(total, 1), 3),
            "pass_rate": round(pass_count / max(total, 1), 3),
            "fail_rate": round((total - pass_count) / max(total, 1), 3),
            "faithfulness": round(sum(r["ragas"]["faithfulness"] for r in results) / max(total, 1), 3),
            "relevancy": round(sum(r["ragas"]["relevancy"] for r in results) / max(total, 1), 3),
            "hit_rate": round(sum(r["ragas"]["retrieval"]["hit_rate"] for r in results) / max(total, 1), 3),
            "mrr": round(sum(r["ragas"]["retrieval"]["mrr"] for r in results) / max(total, 1), 3),
            "agreement_rate": consensus["avg_agreement"],
            "cohens_kappa": consensus["cohens_kappa"],
            "conflict_rate": consensus["conflict_rate"],
            "total_eval_cost_usd": round(total_cost, 6),
            "cost_per_case_usd": round(total_cost / max(total, 1), 6),
            "total_eval_tokens": total_tokens,
            "elapsed_seconds": round(elapsed, 3),
            "p50_latency": round(p50, 3),
            "p95_latency": round(p95, 3),
        },
    }


def decide_release(v1_summary: Dict, v2_summary: Dict) -> tuple[str, float]:
    v1 = v1_summary["metrics"]
    v2 = v2_summary["metrics"]
    score_delta = v2["avg_score"] - v1["avg_score"]

    if score_delta < ROLLBACK_TRIGGERS["score_regression"]:
        return "ROLLBACK", score_delta

    all_pass = all(v2.get(metric, 0) >= threshold for metric, threshold in RELEASE_THRESHOLDS.items())
    if all_pass and score_delta >= 0:
        return "RELEASE", score_delta
    if score_delta >= 0:
        return "HOLD - improved but below quality threshold", score_delta
    return "HOLD - slight score regression, review required", score_delta


async def run_benchmark_with_results(agent_version: str) -> tuple[List[Dict], Dict]:
    print(f"Starting benchmark for {agent_version}...")
    dataset = load_dataset()
    if not dataset:
        raise ValueError("data/golden_set.jsonl is empty.")

    runner = BenchmarkRunner(
        MainAgent(),
        ExpertEvaluator(),
        LLMJudge(),
        max_concurrent=int(os.getenv("MAX_CONCURRENT_EVALS", "5")),
    )
    start = time.perf_counter()
    results = await runner.run_all(dataset)
    elapsed = time.perf_counter() - start
    return results, summarize_results(agent_version, results, elapsed)


async def main():
    v1_results, v1_summary = await run_benchmark_with_results("Agent_V1_Base")
    v2_results, v2_summary = await run_benchmark_with_results("Agent_V2_Optimized")

    decision, delta = decide_release(v1_summary, v2_summary)
    v2_summary["regression"] = {
        "v1_score": v1_summary["metrics"]["avg_score"],
        "v2_score": v2_summary["metrics"]["avg_score"],
        "delta": round(delta, 3),
        "decision": decision,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "thresholds": RELEASE_THRESHOLDS,
    }

    os.makedirs("reports", exist_ok=True)
    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(v2_summary, f, ensure_ascii=False, indent=2)
    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(v2_results, f, ensure_ascii=False, indent=2)
    with open("reports/v1_summary.json", "w", encoding="utf-8") as f:
        json.dump(v1_summary, f, ensure_ascii=False, indent=2)
    with open("reports/v1_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(v1_results, f, ensure_ascii=False, indent=2)

    print("\nRegression comparison")
    print(f"V1 score: {v1_summary['metrics']['avg_score']}")
    print(f"V2 score: {v2_summary['metrics']['avg_score']}")
    print(f"Delta: {delta:+.3f}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    asyncio.run(main())
