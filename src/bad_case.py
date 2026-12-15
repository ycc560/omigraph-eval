from __future__ import annotations

from src.benchmark import LABELS


def collect_bad_cases(records: list[dict[str, object]]) -> list[dict[str, object]]:
    cases = []
    for record in records:
        if record["predicted_label"] == record["expected_label"] and not record["error"]:
            continue
        if record["request_error"]:
            error_type = "request_failure"
        elif record["parse_error"]:
            error_type = "output_schema_error"
        elif record["predicted_label"] not in LABELS:
            error_type = "unparseable_or_missing_label"
        elif record["predicted_label"] == "risk":
            error_type = "false_positive"
        else:
            error_type = "false_negative_or_class_confusion"
        cases.append(
            {
                **record,
                "error_type": error_type,
                "human_diagnosis": "",
                "proposed_fix": "",
                "regression_status": "",
            }
        )
    return cases
