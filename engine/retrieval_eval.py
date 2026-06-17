from typing import List, Dict
from engine.llm_judge import tokenize

class RetrievalEvaluator:
    async def score(self, case: Dict, response: Dict) -> Dict:
        sources = response.get("metadata", {}).get("sources_raw", [])
        retrieved_ids = [
            source.get("metadata", {}).get("source", "")
            for source in sources
            if source.get("metadata", {}).get("source")
        ]
        expected_ids = case.get("expected_retrieval_ids", [])
        hit_rate = self.calculate_hit_rate(expected_ids, retrieved_ids, top_k=5)
        mrr = self.calculate_mrr(expected_ids, retrieved_ids)
        answer = response.get("answer", "")
        expected = case.get("expected_answer", "")

        return {
            "faithfulness": self.overlap_score(answer, case.get("context", "")),
            "relevancy": self.overlap_score(answer, expected),
            "retrieval": {
                "hit_rate": hit_rate,
                "mrr": mrr,
                "expected_ids": expected_ids,
                "retrieved_ids": retrieved_ids,
            },
        }

    @staticmethod
    def calculate_hit_rate(expected_ids: List[str], retrieved_ids: List[str], top_k: int = 5) -> float:
        if not expected_ids:
            return 0.0
        top_retrieved = set(retrieved_ids[:top_k])
        return 1.0 if any(doc_id in top_retrieved for doc_id in expected_ids) else 0.0

    @staticmethod
    def calculate_mrr(expected_ids: List[str], retrieved_ids: List[str]) -> float:
        expected = set(expected_ids)
        for index, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in expected:
                return 1.0 / index
        return 0.0

    @staticmethod
    def overlap_score(answer: str, reference: str) -> float:
        reference_tokens = set(tokenize(reference))
        if not reference_tokens:
            return 0.0
        answer_tokens = set(tokenize(answer))
        return round(len(answer_tokens & reference_tokens) / len(reference_tokens), 4)

    async def evaluate_batch(self, dataset: List[Dict]) -> Dict:
        pass
