from __future__ import annotations

import unittest
import json
from unittest.mock import patch

from src.adapters import ModelCallError, call_model
from src.benchmark import load_benchmark, validate_distribution
from src.evaluator import evaluate_one, parse_prediction
from src.metrics import summarize


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_is_complete_and_stratified(self) -> None:
        rows = load_benchmark()
        distribution = validate_distribution(rows)
        self.assertTrue(distribution["valid"])
        self.assertEqual(100, distribution["total"])
        self.assertEqual({"dev": 20, "test": 80}, distribution["splits"])
        self.assertEqual(
            {
                "explicit_risk": 20,
                "implicit_risk": 25,
                "ordinary_context": 20,
                "boundary_complex": 20,
                "insufficient_evidence": 15,
            },
            distribution["dimensions"],
        )


class PredictionParserTests(unittest.TestCase):
    def test_parses_fenced_json_and_normalizes_strings(self) -> None:
        result = parse_prediction(
            '```json\n{"label":"risk","evidence":"quoted text","reason":" cue "}\n```'
        )
        self.assertEqual("risk", result["label"])
        self.assertEqual("quoted text", result["evidence"])
        self.assertEqual("cue", result["reason"])

    def test_rejects_missing_schema_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "include label, evidence, and reason"):
            parse_prediction('{"label":"risk"}')

    def test_rejects_unknown_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "label must be one of"):
            parse_prediction(
                '{"label":"maybe","evidence":"","reason":"unclear"}'
            )


class EvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = load_benchmark(split="dev")[0]

    def test_records_grounded_prediction_and_latency(self) -> None:
        def fake_caller(model: str, prompt: str) -> tuple[str, str, float]:
            self.assertEqual("qwen", model)
            self.assertIn(self.sample["text"], prompt)
            response = {
                "label": self.sample["label"],
                "evidence": self.sample["evidence"],
                "reason": "supported by the text",
            }
            import json

            return json.dumps(response, ensure_ascii=False), "fake-model-1", 12.5

        result = evaluate_one(self.sample, "qwen", "baseline", fake_caller)
        self.assertEqual(self.sample["label"], result["predicted_label"])
        self.assertTrue(result["evidence_grounded"])
        self.assertTrue(result["evidence_matches_reference"])
        self.assertEqual(12.5, result["latency_ms"])
        self.assertTrue(result["request_success"])
        self.assertEqual("", result["error"])

    def test_records_provider_failure_without_fallback_prediction(self) -> None:
        def failing_caller(model: str, prompt: str) -> tuple[str, str, float]:
            raise ModelCallError(
                "temporary provider error",
                status_code=429,
                provider_error_code="limit_requests",
            )

        result = evaluate_one(self.sample, "qwen", "baseline", failing_caller)
        self.assertEqual("", result["predicted_label"])
        self.assertEqual("temporary provider error", result["error"])
        self.assertFalse(result["request_success"])
        self.assertEqual(429, result["request_status_code"])
        self.assertEqual("limit_requests", result["provider_error_code"])

    def test_parse_failure_is_not_counted_as_request_failure(self) -> None:
        def malformed_caller(model: str, prompt: str) -> tuple[str, str, float]:
            return "not json", "fake-model-1", 5.0

        result = evaluate_one(self.sample, "qwen", "baseline", malformed_caller)
        self.assertTrue(result["request_success"])
        self.assertTrue(result["parse_error"])
        self.assertFalse(result["predicted_label"])


class MetricsTests(unittest.TestCase):
    def test_metrics_include_failures_and_fixed_class_macro_f1(self) -> None:
        records = [
            {
                "expected_label": "risk",
                "predicted_label": "risk",
                "error": "",
                "request_success": True,
                "latency_ms": 10.0,
                "evidence_grounded": True,
                "evidence_matches_reference": True,
                "reference_evidence": "cue",
                "dimension": "explicit_risk",
            },
            {
                "expected_label": "risk",
                "predicted_label": "no_risk",
                "error": "",
                "request_success": True,
                "latency_ms": 20.0,
                "evidence_grounded": True,
                "evidence_matches_reference": False,
                "reference_evidence": "cue",
                "dimension": "explicit_risk",
            },
            {
                "expected_label": "no_risk",
                "predicted_label": "no_risk",
                "error": "",
                "request_success": True,
                "latency_ms": None,
                "evidence_grounded": True,
                "evidence_matches_reference": False,
                "reference_evidence": "",
                "dimension": "ordinary_context",
            },
            {
                "expected_label": "insufficient_evidence",
                "predicted_label": "",
                "error": "parse error",
                "request_success": True,
                "latency_ms": None,
                "evidence_grounded": False,
                "evidence_matches_reference": False,
                "reference_evidence": "",
                "dimension": "insufficient_evidence",
            },
        ]
        result = summarize(records)
        self.assertEqual(3, result["scored_n"])
        self.assertEqual(0.6667, result["accuracy"])
        self.assertEqual(0.5, result["end_to_end_accuracy"])
        self.assertEqual(0.4444, result["macro_f1"])
        self.assertEqual(0.75, result["json_schema_compliance_rate"])
        self.assertEqual(1.0, result["request_success_rate"])
        self.assertEqual(20.0, result["p95_latency_ms"])
        self.assertEqual(0.5, result["evidence_reference_match_rate"])

    def test_metrics_distinguish_total_service_failure_from_model_accuracy(self) -> None:
        record = {
            "expected_label": "risk",
            "predicted_label": "",
            "error": "HTTP 429",
            "request_success": False,
            "latency_ms": None,
            "evidence_grounded": False,
            "evidence_matches_reference": False,
            "reference_evidence": "cue",
            "dimension": "explicit_risk",
        }
        result = summarize([record])
        self.assertEqual(0, result["scored_n"])
        self.assertIsNone(result["accuracy"])
        self.assertIsNone(result["macro_f1"])
        self.assertEqual(0.0, result["end_to_end_accuracy"])
        self.assertEqual(0.0, result["request_success_rate"])


class OllamaAdapterTests(unittest.TestCase):
    def test_local_adapter_uses_json_mode_without_api_credentials(self) -> None:
        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {"message": {"content": '{"label":"risk","evidence":"","reason":"x"}'}}
                ).encode("utf-8")

        with patch("src.adapters.urlopen", return_value=FakeResponse()) as mocked:
            content, model_version, latency = call_model("ollama", "classify this")
        request = mocked.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual("qwen3.5:4b", model_version)
        self.assertIn('"label":"risk"', content)
        self.assertGreaterEqual(latency, 0)
        self.assertEqual("json", payload["format"])
        self.assertFalse(payload["think"])
        self.assertEqual("classify this", payload["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
