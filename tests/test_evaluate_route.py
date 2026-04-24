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
        self.assertIn("Do NOT produce a one-liner bare fact", fake_llm.prompts[0])

    def test_evaluate_generates_answer_when_request_answer_is_empty(self):
        # Fake LLM returns a very short answer (< MIN_ANSWER_WORDS=5) so that
        # expand_answer grabs the best-matching full sentence from the context.
        fake_llm = _FakeLLM("10 days.")
        fake_metrics = {"scores": {"rag_score": 0.91}}

        with (
            patch("backend.routes.evaluate.get_llm", return_value=fake_llm),
            patch("backend.routes.evaluate.evaluate_rag_payload", return_value=fake_metrics) as evaluate_mock,
        ):
            response = evaluate(
                EvaluateRequest(
                    question="What is the annual leave carry forward limit?",
                    retrieved_chunks=[
                        "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
                    ],
                    ground_truth="Employees may carry forward up to 10 days of annual leave into the next calendar year.",
                ),
                current_user=SimpleNamespace(id=1),
            )

        payload = evaluate_mock.call_args.args[0]
        self.assertEqual(
            payload.generated_answer,
            "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
        )
        self.assertIsNotNone(payload.generation_time)
        self.assertEqual(
            response["generated_answer"],
            "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
        )
        self.assertEqual(response["scores"]["rag_score"], 0.91)

    def test_evaluate_uses_supplied_generated_answer_without_calling_llm(self):
        fake_metrics = {"scores": {"rag_score": 0.88}}

        with (
            patch("backend.routes.evaluate.get_llm") as get_llm_mock,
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
        get_llm_mock.assert_not_called()
        self.assertEqual(
            payload.generated_answer,
            "Contact IT support to reset a forgotten password.",
        )
        self.assertIsNone(payload.generation_time)
        self.assertEqual(
            response["generated_answer"],
            "Contact IT support to reset a forgotten password.",
        )


if __name__ == "__main__":
    unittest.main()
