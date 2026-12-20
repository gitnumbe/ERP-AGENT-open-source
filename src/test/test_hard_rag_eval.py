"""企业级五维难例 RAG 评测基准的完整性与离线回归测试。"""
from __future__ import annotations

import unittest

from evals.rag.hard_eval import (
    build_hard_rag_service,
    evaluate_hard_rag,
    load_hard_dataset,
    validate_dataset_integrity,
)


class HardRAGEvalIntegrityTests(unittest.TestCase):
    def test_dataset_schema_and_ground_truth_integrity(self):
        dataset = load_hard_dataset()
        errors = validate_dataset_integrity(dataset)
        self.assertEqual(errors, [], f"Dataset integrity issues: {errors}")

        queries = dataset["queries"]
        self.assertGreaterEqual(len(queries), 40)

        splits = {q["split"] for q in queries}
        self.assertEqual(splits, {"dev", "test"})

        categories = {q["category"] for q in queries}
        self.assertEqual(
            categories,
            {
                "single_hop_spec",
                "paraphrase_gap",
                "disambiguation",
                "multi_hop",
                "unanswerable",
            },
        )

    def test_every_required_evidence_is_satisfiable_by_at_least_one_chunk(self):
        dataset = load_hard_dataset()
        svc, _ = build_hard_rag_service(mode="bm25", dataset=dataset)
        chunks = svc.store.query_chunks()
        unsatisfiable = []
        for q in dataset["queries"]:
            for idx, ev in enumerate(q.get("required_evidence", [])):
                ok = any(
                    c.filename == ev["filename"]
                    and all(kw in c.searchable_text() for kw in ev["keywords"])
                    for c in chunks
                )
                if not ok:
                    unsatisfiable.append((q["id"], idx, ev))
        self.assertEqual(unsatisfiable, [], f"Unsatisfiable ground truth: {unsatisfiable}")

    def test_baseline_dev_split_runs_deterministically(self):
        report = evaluate_hard_rag(mode="bm25", split="dev", top_k=5, label="unit_smoke")
        self.assertEqual(report["corpus_docs"], 14)
        self.assertGreaterEqual(report["corpus_chunks"], 70)
        self.assertEqual(report["split"], "dev")
        self.assertIn("standard_retrieval_overall", report)
        self.assertIn("multi_hop", report["by_category"])
        self.assertIn("unanswerable", report["by_category"])


if __name__ == "__main__":
    unittest.main()
