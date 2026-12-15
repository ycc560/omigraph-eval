from __future__ import annotations

import json
import re
from typing import Callable

from src.adapters import MODEL_CONFIGS, ModelCallError, call_model
from src.benchmark import LABELS
from src.prompts import render_prompt

ModelCaller = Callable[[str, str], tuple[str, str, float]]


def parse_prediction(raw_response: str) -> dict[str, str]:
    candidate = raw_response.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        first = candidate.find("{")
        last = candidate.rfind("}")
        if first < 0 or last <= first:
            raise ValueError("Response is not valid JSON")
        try:
            parsed = json.loads(candidate[first : last + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("Response does not contain a valid JSON object") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Response JSON must be an object")
    if not all(key in parsed for key in ("label", "evidence", "reason")):
        raise ValueError("Response JSON must include label, evidence, and reason")
    label = parsed.get("label")
    evidence = parsed.get("evidence", "")
    reason = parsed.get("reason", "")
    if label not in LABELS:
        raise ValueError(f"label must be one of {', '.join(LABELS)}")
    if not isinstance(evidence, str) or not isinstance(reason, str):
        raise ValueError("evidence and reason must be strings")
    return {"label": label, "evidence": evidence.strip(), "reason": reason.strip()}


def evaluate_one(
    sample: dict[str, str],
    model_name: str,
    prompt_strategy: str,
    model_caller: ModelCaller = call_model,
) -> dict[str, object]:
    result: dict[str, object] = {
        "sample_id": sample["id"],
        "split": sample["split"],
        "dimension": sample["dimension"],
        "input_text": sample["text"],
        "expected_label": sample["label"],
        "reference_evidence": sample["evidence"],
        "annotation_rationale": sample["rationale"],
        "model": model_name,
        "model_version": (
            MODEL_CONFIGS[model_name].model if model_name in MODEL_CONFIGS else ""
        ),
        "prompt_strategy": prompt_strategy,
        "predicted_label": "",
        "evidence": "",
        "reason": "",
        "raw_response": "",
        "latency_ms": None,
        "request_success": False,
        "request_status_code": None,
        "provider_error_code": "",
        "request_error": "",
        "parse_error": "",
        "error": "",
        "evidence_grounded": False,
        "evidence_matches_reference": False,
    }
    try:
        response, model_version, latency_ms = model_caller(
            model_name, render_prompt(prompt_strategy, sample["text"])
        )
        result["raw_response"] = response
        result["model_version"] = model_version
        result["latency_ms"] = round(latency_ms, 2)
        result["request_success"] = True
        try:
            parsed = parse_prediction(response)
        except ValueError as exc:
            result["parse_error"] = str(exc)
            result["error"] = str(exc)
            return result
        result["predicted_label"] = parsed["label"]
        result["evidence"] = parsed["evidence"]
        result["reason"] = parsed["reason"]
        evidence = parsed["evidence"]
        result["evidence_grounded"] = not evidence or evidence in sample["text"]
        result["evidence_matches_reference"] = bool(
            sample["evidence"] and sample["evidence"] in evidence
        )
    except (ModelCallError, ValueError) as exc:
        if isinstance(exc, ModelCallError):
            result["request_status_code"] = exc.status_code
            result["provider_error_code"] = exc.provider_error_code or ""
        result["request_error"] = str(exc)
        result["error"] = str(exc)
    return result
