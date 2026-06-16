from typing import Dict, List


class RetrievalEvaluator:
    def calculate_hit_rate(self, expected_ids: List[str], retrieved_ids: List[str], top_k: int = 3) -> float:
        """
        Return 1.0 when at least one expected document appears in the top_k
        retrieved ids, otherwise 0.0.
        """
        if not expected_ids:
            return 1.0 if not retrieved_ids else 0.0
        top_retrieved = retrieved_ids[:top_k]
        return 1.0 if any(doc_id in top_retrieved for doc_id in expected_ids) else 0.0

    def calculate_mrr(self, expected_ids: List[str], retrieved_ids: List[str]) -> float:
        """
        Mean reciprocal rank for a single query. The rank is 1-indexed.
        """
        if not expected_ids:
            return 1.0 if not retrieved_ids else 0.0
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in expected_ids:
                return 1.0 / (i + 1)
        return 0.0

    async def evaluate_batch(self, dataset: List[Dict]) -> Dict:
        """
        Evaluate retrieval metrics for records that already contain retrieved_ids.
        Each case must include expected_retrieval_ids from the golden dataset.
        """
        if not dataset:
            return {"avg_hit_rate": 0.0, "avg_mrr": 0.0, "per_case": []}

        hit_rates = []
        mrr_scores = []
        per_case = []

        for case in dataset:
            expected = case.get("expected_retrieval_ids", [])
            retrieved = case.get("retrieved_ids", [])
            hit_rate = self.calculate_hit_rate(expected, retrieved, top_k=3)
            mrr = self.calculate_mrr(expected, retrieved)

            hit_rates.append(hit_rate)
            mrr_scores.append(mrr)
            per_case.append(
                {
                    "id": case.get("id"),
                    "question": case.get("question"),
                    "expected_retrieval_ids": expected,
                    "retrieved_ids": retrieved,
                    "hit_rate": hit_rate,
                    "mrr": mrr,
                }
            )

        return {
            "avg_hit_rate": sum(hit_rates) / len(hit_rates),
            "avg_mrr": sum(mrr_scores) / len(mrr_scores),
            "per_case": per_case,
        }
