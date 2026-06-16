import asyncio
import time
from typing import Dict, List


class BenchmarkRunner:
    def __init__(self, agent, evaluator, judge, max_concurrent: int = 5):
        self.agent = agent
        self.evaluator = evaluator
        self.judge = judge
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def run_single_test(self, test_case: Dict) -> Dict:
        async with self.semaphore:
            start_time = time.perf_counter()

            response = await self.agent.query(test_case["question"])
            latency = time.perf_counter() - start_time

            ragas_scores = await self.evaluator.score(test_case, response)
            judge_result = await self.judge.evaluate_multi_judge(
                test_case["question"],
                response["answer"],
                test_case["expected_answer"],
            )

            agent_tokens = response.get("metadata", {}).get("tokens_used", 0)
            judge_tokens = judge_result.get("tokens", 0)
            tokens_used = agent_tokens + judge_tokens
            agent_cost = agent_tokens * 0.00000015
            total_cost = agent_cost + judge_result.get("cost_usd", 0.0)

            return {
                "id": test_case.get("id"),
                "test_case": test_case["question"],
                "expected_answer": test_case.get("expected_answer"),
                "agent_response": response["answer"],
                "contexts": response.get("contexts", []),
                "retrieved_ids": response.get("retrieved_ids", []),
                "expected_retrieval_ids": test_case.get("expected_retrieval_ids", []),
                "latency": round(latency, 4),
                "tokens_used": tokens_used,
                "cost_usd": round(total_cost, 8),
                "ragas": ragas_scores,
                "judge": judge_result,
                "status": "fail" if judge_result["final_score"] < 3 else "pass",
                "metadata": {
                    "difficulty": test_case.get("metadata", {}).get("difficulty"),
                    "type": test_case.get("metadata", {}).get("type"),
                    "red_team": test_case.get("metadata", {}).get("red_team", False),
                    "agent": response.get("metadata", {}),
                },
            }

    def _percentile(self, values: List[float], percentile: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * percentile))))
        return ordered[index]

    async def run_all(self, dataset: List[Dict], batch_size: int = 5) -> List[Dict]:
        start = time.perf_counter()
        tasks = [self.run_single_test(case) for case in dataset]
        results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start

        latencies = [r["latency"] for r in results]
        total_cost = sum(r.get("cost_usd", 0.0) for r in results)
        total_tokens = sum(r.get("tokens_used", 0) for r in results)

        print(f"Total time: {elapsed:.2f}s for {len(results)} cases")
        print(f"P50 latency: {self._percentile(latencies, 0.50):.2f}s")
        print(f"P95 latency: {self._percentile(latencies, 0.95):.2f}s")
        print(f"Total tokens: {total_tokens}")
        print(f"Total eval cost: ${total_cost:.6f} | Cost/case: ${total_cost / max(len(results), 1):.6f}")

        return results
