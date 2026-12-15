from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from src.adapters import MODEL_CONFIGS, ModelCallError, verify_local_model
from src.bad_case import collect_bad_cases
from src.benchmark import DEFAULT_DATA, load_benchmark, validate_distribution
from src.evaluator import evaluate_one
from src.metrics import summarize
from src.reporting import write_csv, write_jsonl, write_metrics

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
#KNOWN_PROMPTS = ("baseline", "evidence_first")
KNOWN_PROMPTS = (
    "baseline",
    "evidence_first",
    "evidence_first_v2",
)

def _csv_list(value: str, known: tuple[str, ...], option_name: str) -> list[str]:
    selected = [item.strip() for item in value.split(",") if item.strip()]
    if not selected or any(item not in known for item in selected):
        raise argparse.ArgumentTypeError(
            f"{option_name} must be a comma-separated selection from {', '.join(known)}"
        )
    if len(set(selected)) != len(selected):
        raise argparse.ArgumentTypeError(f"{option_name} contains duplicates")
    return selected


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the OmiGraph-Eval text benchmark.")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="test")
    parser.add_argument(
        "--models",
        default="ollama",
        help="Comma-separated: baseline,evidence_first,evidence_first_v2",
        # help="Comma-separated: ollama (local), qwen or glm (hosted APIs)",
    )
    parser.add_argument(
        "--prompts",
        default="baseline,evidence_first",
        help="Comma-separated: baseline,evidence_first",
    )
    parser.add_argument("--limit", type=int, help="Evaluate only the first N selected items")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--validate-data", action="store_true")
    parser.add_argument("--estimate", action="store_true", help="Show planned request count only")
    parser.add_argument(
        "--confirm-api-calls",
        action="store_true",
        help="Required: send benchmark text to configured model API providers",
    )
    return parser.parse_args()


def _write_regression(path: Path, records: list[dict[str, object]]) -> None:
    grouped: dict[tuple[str, str], dict[str, dict[str, dict[str, object]]]] = {}
    for row in records:
        key = (str(row["model"]), str(row["model_version"]))
        grouped.setdefault(key, {}).setdefault(str(row["prompt_strategy"]), {})[
            str(row["sample_id"])
        ] = row

    comparisons: list[dict[str, object]] = []
    for (model, version), by_prompt in sorted(grouped.items()):
        baseline = by_prompt.get("baseline", {})
        candidate = by_prompt.get("evidence_first", {})
        if not baseline or not candidate:
            continue
        shared_ids = sorted(set(baseline) & set(candidate))
        baseline_summary = summarize(list(baseline.values()))
        candidate_summary = summarize(list(candidate.values()))
        fixed = [
            item_id
            for item_id in shared_ids
            if baseline[item_id]["expected_label"] != baseline[item_id]["predicted_label"]
            and candidate[item_id]["expected_label"] == candidate[item_id]["predicted_label"]
        ]
        regressed = [
            item_id
            for item_id in shared_ids
            if baseline[item_id]["expected_label"] == baseline[item_id]["predicted_label"]
            and candidate[item_id]["expected_label"] != candidate[item_id]["predicted_label"]
        ]
        comparisons.append(
            {
                "model": model,
                "model_version": version,
                "split": baseline[shared_ids[0]]["split"] if shared_ids else "",
                "n_shared": len(shared_ids),
                "baseline_accuracy": baseline_summary["accuracy"],
                "candidate_accuracy": candidate_summary["accuracy"],
                "accuracy_delta": (
                    round(
                        candidate_summary["accuracy"] - baseline_summary["accuracy"],
                        4,
                    )
                    if baseline_summary["accuracy"] is not None
                    and candidate_summary["accuracy"] is not None
                    else None
                ),
                "fixed_sample_ids": ";".join(fixed),
                "newly_wrong_sample_ids": ";".join(regressed),
                "fixed_count": len(fixed),
                "newly_wrong_count": len(regressed),
            }
        )
    if comparisons:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)


def main() -> int:
    args = _arguments()
    try:
        models = _csv_list(args.models, tuple(MODEL_CONFIGS), "--models")
        prompts = _csv_list(args.prompts, KNOWN_PROMPTS, "--prompts")
        rows = load_benchmark(args.data, args.split)
    except (argparse.ArgumentTypeError, OSError, ValueError) as exc:
        print(f"Configuration/data error: {exc}", file=sys.stderr)
        return 2

    if args.limit is not None:
        if args.limit < 1:
            print("--limit must be positive", file=sys.stderr)
            return 2
        rows = rows[: args.limit]

    distribution = validate_distribution(load_benchmark(args.data, "all"))
    if args.validate_data:
        print(json.dumps(distribution, ensure_ascii=False, indent=2))
        if not distribution["valid"]:
            print("Benchmark distribution validation failed.", file=sys.stderr)
            return 1
        return 0

    request_count = len(rows) * len(models) * len(prompts)
    plan = {
        "split": args.split,
        "sample_count": len(rows),
        "models": models,
        "prompts": prompts,
        "planned_requests": request_count,
        "benchmark_distribution_valid": distribution["valid"],
    }
    if args.estimate:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    has_hosted_model = any(
    MODEL_CONFIGS[name].provider != "ollama" for name in models
    )
    if has_hosted_model and not args.confirm_api_calls:
        print(
            f"This run would make up to {request_count} external API calls. "
            "Review the plan with --estimate, then pass --confirm-api-calls to proceed.",
            file=sys.stderr,
        )
        return 2
    if not distribution["valid"]:
        print("Benchmark distribution validation failed; refusing live evaluation.", file=sys.stderr)
        return 1

    missing_keys = [
        MODEL_CONFIGS[name].api_key_env
        for name in models
        if MODEL_CONFIGS[name].api_key_env
        if not os.getenv(MODEL_CONFIGS[name].api_key_env, "").strip()
    ]
    if missing_keys:
        print(
            "Missing credential(s) for requested model(s): "
            + ", ".join(missing_keys)
            + ". No API requests were sent.",
            file=sys.stderr,
        )
        return 2
    try:
        for name in models:
            verify_local_model(name)
    except ModelCallError as exc:
        print(f"Local model preflight failed: {exc}", file=sys.stderr)
        return 2

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = RESULTS_DIR / f"{run_id}_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                **plan,
                "run_id": run_id,
                "data_path": str(args.data),
                "model_ids": {
                    name: MODEL_CONFIGS[name].model for name in models
                },
                "note": "Request count is an upper bound; failures are recorded.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    all_records: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    rate_limited = False
    for model in models:
        for prompt in prompts:
            batch = []
            total = len(rows)
            for index, sample in enumerate(rows, start=1):
                result = evaluate_one(sample, model, prompt)
                batch.append(result)
                print(
                    f"[{model}/{prompt}] {index}/{total} {sample['id']} "
                    f"label={result['predicted_label'] or 'INVALID'} "
                    f"error={result['error'] or '-'}"
                )
                if result["request_status_code"] == 429:
                    rate_limited = True
                    print(
                        "Stopping this run after HTTP 429; remaining requests were not sent.",
                        file=sys.stderr,
                    )
                    break
            metrics = summarize(batch)
            summaries.append(
                {
                    "split": args.split,
                    "model": model,
                    "model_version": batch[0]["model_version"] if batch else "",
                    "prompt_strategy": prompt,
                    **metrics,
                }
            )
            all_records.extend(batch)
            if rate_limited:
                break
        if rate_limited:
            break

    write_jsonl(output_dir / "predictions.jsonl", all_records)
    run_config_path = output_dir / "run_config.json"
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    run_config["attempted_requests"] = len(all_records)
    if rate_limited:
        run_config["stopped_early_reason"] = "HTTP 429 rate/quota limit"
    run_config_path.write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_metrics(output_dir / "metrics.json", summaries)
    write_csv(output_dir / "bad_cases.csv", collect_bad_cases(all_records))
    if args.split == "dev":
        _write_regression(output_dir / "regression.csv", all_records)

    failures = sum(bool(row["error"]) for row in all_records)
    print(f"Results saved to: {output_dir}")
    print(f"Recorded request/parse failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
