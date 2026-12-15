from __future__ import annotations

import math
from collections import defaultdict

from src.benchmark import LABELS


def _macro_f1(records: list[dict[str, object]]) -> float | None:
    if not records:
        return None
    scores = []
    for label in LABELS:
        true_positive = sum(
            row["expected_label"] == label and row["predicted_label"] == label
            for row in records
        )
        false_positive = sum(
            row["expected_label"] != label and row["predicted_label"] == label
            for row in records
        )
        false_negative = sum(
            row["expected_label"] == label and row["predicted_label"] != label
            for row in records
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append((2 * true_positive / denominator) if denominator else 0.0)
    return sum(scores) / len(scores)


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[index], 2)


def summarize(records: list[dict[str, object]]) -> dict[str, object]:
    total = len(records)
    if not total:
        raise ValueError("Cannot calculate metrics for an empty result set")

    valid_predictions = [row for row in records if row["predicted_label"] in LABELS]
    by_dimension: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in records:
        by_dimension[str(row["dimension"])].append(row)

    return {
        "n": total,
        "scored_n": len(valid_predictions),
        "accuracy": (
            round(
                sum(
                    row["expected_label"] == row["predicted_label"]
                    for row in valid_predictions
                )
                / len(valid_predictions),
                4,
            )
            if valid_predictions
            else None
        ),
        "end_to_end_accuracy": round(
            sum(row["expected_label"] == row["predicted_label"] for row in records) / total,
            4,
        ),
        "macro_f1": (
            round(_macro_f1(valid_predictions), 4) if valid_predictions else None
        ),
        "json_schema_compliance_rate": round(len(valid_predictions) / total, 4),
        "request_success_rate": round(
            sum(row["request_success"] for row in records) / total, 4
        ),
        "evidence_grounded_rate": round(
            sum(bool(row["evidence_grounded"]) for row in records) / total, 4
        ),
        "evidence_reference_match_rate": round(
            sum(row["evidence_matches_reference"] for row in records)
            / max(1, sum(bool(row["reference_evidence"]) for row in records)),
            4,
        ),
        "p95_latency_ms": _p95(
            [float(row["latency_ms"]) for row in records if row["latency_ms"] is not None]
        ),
        "per_dimension_accuracy": {
            dimension: (
                round(
                    sum(
                        row["expected_label"] == row["predicted_label"]
                        for row in dimension_rows
                        if row["predicted_label"] in LABELS
                    )
                    / sum(row["predicted_label"] in LABELS for row in dimension_rows),
                    4,
                )
                if any(row["predicted_label"] in LABELS for row in dimension_rows)
                else None
            )
            for dimension, dimension_rows in sorted(by_dimension.items())
        },
        "per_class_f1": _class_f1(valid_predictions) if valid_predictions else {
            label: None for label in LABELS
        },
    }


def _class_f1(records: list[dict[str, object]]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for label in LABELS:
        true_positive = sum(
            row["expected_label"] == label and row["predicted_label"] == label
            for row in records
        )
        false_positive = sum(
            row["expected_label"] != label and row["predicted_label"] == label
            for row in records
        )
        false_negative = sum(
            row["expected_label"] == label and row["predicted_label"] != label
            for row in records
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores[label] = round(
            (2 * true_positive / denominator) if denominator else 0.0, 4
        )
    return scores
