import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

FASTAPI_AVAILABLE = importlib.util.find_spec("fastapi") is not None

if FASTAPI_AVAILABLE:
    from backend.routes.evaluate import EvaluateRequest, evaluate, expand_answer, generate_answer
else:
    EvaluateRequest = None
    evaluate = None
    expand_answer = None
    generate_answer = None


class _FakeLLMResponse:
    def __init__(self, content):
        self.content = content


class _FakeLLM:
    def __init__(self, response_content):
        self.response_content = response_content
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return _FakeLLMResponse(self.response_content)


@unittest.skipUnless(FASTAPI_AVAILABLE, "fastapi is not installed")
class EvaluateRouteTests(unittest.TestCase):
    def test_expand_answer_uses_grounded_context_sentence_for_short_fragment(self):
        expanded = expand_answer(
            "10 days",
            "Employees may carry forward up to 10 days of annual leave into the next calendar year. Carry forward beyond 10 days is not allowed.",
        )

        self.assertEqual(
            expanded,
            "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
        )

    def test_generate_answer_builds_context_and_calls_llm(self):
        fake_llm = _FakeLLM("Employees can carry forward up to 10 days of annual leave.")

        with patch("backend.routes.evaluate.get_llm", return_value=fake_llm):
            answer, generation_time = generate_answer(
                "What is the annual leave carry forward limit?",
                [
                    "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
                    "Carry forward beyond 10 days is not allowed.",
                ],
            )

        self.assertEqual(
            answer,
            "Employees can carry forward up to 10 days of annual leave.",
        )
        self.assertGreaterEqual(generation_time, 0.0)
        self.assertEqual(len(fake_llm.prompts), 1)
        self.assertIn(
            "Employees may carry forward up to 10 days of annual leave into the next calendar year. Carry forward beyond 10 days is not allowed.",
            fake_llm.prompts[0],
        )
        self.assertIn(
            "What is the annual leave carry forward limit?",
            fake_llm.prompts[0],
        )
        self.assertIn("Answer STRICTLY using the provided retrieved document chunks.", fake_llm.prompts[0])
        self.assertIn("Answer not found in provided context", fake_llm.prompts[0])
        self.assertIn("FINAL ANSWER:", fake_llm.prompts[0])

    def test_generate_answer_expands_exact_five_word_fragment(self):
        fake_llm = _FakeLLM("may lead to disciplinary action.")

        with patch("backend.routes.evaluate.get_llm", return_value=fake_llm):
            answer, generation_time = generate_answer(
                "What happens if employees violate the policy?",
                [
                    "Violations of this policy may lead to disciplinary action.",
                ],
            )

        self.assertEqual(
            answer,
            "Violations of this policy may lead to disciplinary action.",
        )
        self.assertGreaterEqual(generation_time, 0.0)

    def test_evaluate_generates_answer_when_request_answer_is_empty(self):
        fake_metrics = {"scores": {"rag_score": 0.91}}
        fake_rag_output = {
            "answer": "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
            "chunks": [
                "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
            ],
            "sources": ["Leave Policy - Page 1"],
            "retrieval_time": 0.0123,
            "generation_time": 0.0456,
        }

        with (
            patch("backend.routes.evaluate.run_rag_pipeline", return_value=fake_rag_output) as rag_mock,
            patch("backend.routes.evaluate.evaluate_rag_payload", return_value=fake_metrics) as evaluate_mock,
        ):
            response = evaluate(
                EvaluateRequest(
                    question="What is the annual leave carry forward limit?",
                    ground_truth="Employees may carry forward up to 10 days of annual leave into the next calendar year.",
                ),
                current_user=SimpleNamespace(id=1),
            )

        rag_mock.assert_called_once()
        payload = evaluate_mock.call_args.args[0]
        self.assertEqual(
            payload.generated_answer,
            fake_rag_output["answer"],
        )
        self.assertEqual(
            payload.retrieved_chunks,
            tuple(fake_rag_output["chunks"]),
        )
        self.assertEqual(payload.retrieval_time, fake_rag_output["retrieval_time"])
        self.assertEqual(payload.generation_time, fake_rag_output["generation_time"])
        self.assertEqual(
            response["generated_answer"],
            fake_rag_output["answer"],
        )
        self.assertEqual(response["retrieved_chunks"], fake_rag_output["chunks"])
        self.assertEqual(response["sources"], fake_rag_output["sources"])
        self.assertEqual(response["scores"]["rag_score"], 0.91)

    def test_evaluate_uses_supplied_generated_answer_without_calling_rag_pipeline(self):
        fake_metrics = {"scores": {"rag_score": 0.88}}

        with (
            patch("backend.routes.evaluate.run_rag_pipeline") as rag_mock,
            patch("backend.routes.evaluate.evaluate_rag_payload", return_value=fake_metrics) as evaluate_mock,
        ):
            response = evaluate(
                EvaluateRequest(
                    question="How do I reset my password?",
                    retrieved_chunks=["Users must contact IT support to reset a forgotten password."],
                    generated_answer="Contact IT support to reset a forgotten password.",
                ),
                current_user=SimpleNamespace(id=1),
            )

        payload = evaluate_mock.call_args.args[0]
        rag_mock.assert_not_called()
        self.assertEqual(
            payload.generated_answer,
            "Contact IT support to reset a forgotten password.",
        )
        self.assertIsNone(payload.generation_time)
        self.assertEqual(
            response["generated_answer"],
            "Contact IT support to reset a forgotten password.",
        )

    def test_evaluate_populates_missing_chunks_from_rag_pipeline(self):
        fake_metrics = {"scores": {"rag_score": 0.84}}
        fake_rag_output = {
            "answer": "Users must contact IT support to reset a forgotten password.",
            "chunks": [
                "Users must contact IT support to reset a forgotten password.",
            ],
            "sources": ["Security Policy - Page 3"],
            "retrieval_time": 0.009,
            "generation_time": 0.031,
        }

        with (
            patch("backend.routes.evaluate.run_rag_pipeline", return_value=fake_rag_output) as rag_mock,
            patch("backend.routes.evaluate.evaluate_rag_payload", return_value=fake_metrics) as evaluate_mock,
        ):
            response = evaluate(
                EvaluateRequest(
                    question="How do I reset my password?",
                    generated_answer="Contact IT support to reset a forgotten password.",
                ),
                current_user=SimpleNamespace(id=1),
            )

        rag_mock.assert_called_once()
        payload = evaluate_mock.call_args.args[0]
        self.assertEqual(
            payload.generated_answer,
            "Contact IT support to reset a forgotten password.",
        )
        self.assertEqual(
            payload.retrieved_chunks,
            tuple(fake_rag_output["chunks"]),
        )
        self.assertEqual(payload.retrieval_time, fake_rag_output["retrieval_time"])
        self.assertIsNone(payload.generation_time)
        self.assertEqual(
            response["generated_answer"],
            "Contact IT support to reset a forgotten password.",
        )
        self.assertEqual(response["retrieved_chunks"], fake_rag_output["chunks"])
        self.assertEqual(response["scores"]["rag_score"], 0.84)

    def test_evaluate_replaces_supplied_chunks_when_answer_is_missing(self):
        fake_metrics = {"scores": {"rag_score": 0.79}}
        fake_rag_output = {
            "answer": "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
            "chunks": [
                "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
            ],
            "sources": ["Leave Policy - Page 1"],
            "retrieval_time": 0.015,
            "generation_time": 0.038,
        }

        with (
            patch("backend.routes.evaluate.run_rag_pipeline", return_value=fake_rag_output) as rag_mock,
            patch("backend.routes.evaluate.evaluate_rag_payload", return_value=fake_metrics) as evaluate_mock,
        ):
            response = evaluate(
                EvaluateRequest(
                    question="What is the annual leave carry forward limit?",
                    retrieved_chunks=["stale caller chunk"],
                ),
                current_user=SimpleNamespace(id=1),
            )

        rag_mock.assert_called_once()
        payload = evaluate_mock.call_args.args[0]
        self.assertEqual(payload.generated_answer, fake_rag_output["answer"])
        self.assertEqual(payload.retrieved_chunks, tuple(fake_rag_output["chunks"]))
        self.assertEqual(response["retrieved_chunks"], fake_rag_output["chunks"])
        self.assertEqual(response["scores"]["rag_score"], 0.79)


if __name__ == "__main__":
    unittest.main()
