import unittest

from backend.services.rag_evaluator import RAGEvaluator, evaluate_rag_payload


class RagEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = RAGEvaluator(
            disable_embeddings=True,
            enable_bertscore=False,
        )

    def test_high_quality_sample_scores_well(self):
        result = self.evaluator.evaluate(
            {
                "question": "What is the annual leave carry forward limit?",
                "retrieved_chunks": [
                    "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
                    "Carry forward beyond 10 days is not allowed and any extra balance lapses.",
                    "Travel reimbursement claims must be filed within 30 days.",
                ],
                "generated_answer": "Employees can carry forward up to 10 days of annual leave into the next year.",
                "ground_truth": "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
                "retrieval_time": 0.12,
                "generation_time": 0.41,
            }
        )

        self.assertGreaterEqual(result["retrieval"]["precision_at_k"], 0.6)
        self.assertGreaterEqual(result["retrieval"]["recall_at_k"], 0.9)
        self.assertGreaterEqual(result["generation"]["faithfulness"], 0.7)
        self.assertLessEqual(result["generation"]["hallucination_score"], 0.3)
        self.assertGreaterEqual(result["scores"]["rag_score"], 0.65)
        self.assertEqual(result["overall"]["latency"]["total_time"], 0.53)

    def test_low_quality_sample_is_penalized(self):
        strong_result = self.evaluator.evaluate(
            {
                "question": "What is the annual leave carry forward limit?",
                "retrieved_chunks": [
                    "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
                    "Carry forward beyond 10 days is not allowed and any extra balance lapses.",
                ],
                "generated_answer": "Employees can carry forward up to 10 days of annual leave into the next year.",
                "ground_truth": "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
            }
        )
        weak_result = self.evaluator.evaluate(
            {
                "question": "What is the annual leave carry forward limit?",
                "retrieved_chunks": [
                    "The company cafeteria is open from 8 AM to 6 PM.",
                    "Travel reimbursement claims must be filed within 30 days.",
                    "Password length must be at least 12 characters.",
                ],
                "generated_answer": "Employees can carry forward 25 days of leave without any limit.",
                "ground_truth": "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
            }
        )

        self.assertLessEqual(weak_result["retrieval"]["context_precision"], 0.35)
        self.assertGreaterEqual(weak_result["generation"]["hallucination_score"], 0.55)
        self.assertLessEqual(weak_result["generation"]["faithfulness"], 0.45)
        self.assertLess(
            weak_result["scores"]["rag_score"],
            strong_result["scores"]["rag_score"],
        )

    def test_reference_optional_path_still_returns_complete_shape(self):
        result = evaluate_rag_payload(
            {
                "question": "How do I reset my password?",
                "retrieved_chunks": [
                    "Users must contact IT support to reset a forgotten password.",
                    "All passwords must be at least 12 characters long.",
                ],
                "generated_answer": "Contact IT support to reset a forgotten password.",
            }
        )

        self.assertIn("retrieval", result)
        self.assertIn("generation", result)
        self.assertIn("overall", result)
        self.assertIn("scores", result)
        self.assertIsNotNone(result["generation"]["bleu"])
        self.assertIsNotNone(result["generation"]["rouge_l"])
        self.assertIsNotNone(result["generation"]["meteor"])
        self.assertEqual(result["generation"]["text_reference_source"], "retrieved_context")
        self.assertIn("semantic_similarity", result["overall"])
        self.assertGreaterEqual(result["scores"]["rag_score"], 0.0)

    def test_reference_optional_path_does_not_force_exact_match_penalty(self):
        result = self.evaluator.evaluate(
            {
                "question": "How do I reset my password?",
                "retrieved_chunks": [
                    "Users must contact IT support to reset a forgotten password.",
                    "All passwords must be at least 12 characters long.",
                ],
                "generated_answer": "Contact IT support to reset a forgotten password.",
            }
        )

        self.assertEqual(result["overall"]["exact_match"], 0.0)
        self.assertEqual(result["overall"]["reference_source"], "retrieved_context")
        self.assertGreater(result["scores"]["semantic_accuracy_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
