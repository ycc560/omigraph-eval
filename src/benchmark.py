from __future__ import annotations

import csv
from pathlib import Path

LABELS = ("risk", "no_risk", "insufficient_evidence")
DIMENSIONS = (
    "explicit_risk",
    "implicit_risk",
    "ordinary_context",
    "boundary_complex",
    "insufficient_evidence",
)
REQUIRED_FIELDS = (
    "id",
    "split",
    "dimension",
    "label",
    "difficulty",
    "text",
    "evidence",
    "rationale",
)
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "text_benchmark.tsv"


def load_benchmark(path: Path = DEFAULT_DATA, split: str = "all") -> list[dict[str, str]]:
    if split not in ("all", "dev", "test"):
        raise ValueError("split must be all, dev, or test")

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if tuple(reader.fieldnames or ()) != REQUIRED_FIELDS:
            raise ValueError(f"Unexpected benchmark columns in {path}")
        rows = list(reader)

    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        if not row["id"] or row["id"] in seen:
            raise ValueError(f"Missing or duplicate id at {path}:{row_number}")
        seen.add(row["id"])
        if row["split"] not in ("dev", "test"):
            raise ValueError(f"Invalid split at {path}:{row_number}")
        if row["dimension"] not in DIMENSIONS:
            raise ValueError(f"Invalid dimension at {path}:{row_number}")
        if row["label"] not in LABELS:
            raise ValueError(f"Invalid label at {path}:{row_number}")
        if row["difficulty"] not in ("easy", "medium", "hard"):
            raise ValueError(f"Invalid difficulty at {path}:{row_number}")
        if not row["text"].strip():
            raise ValueError(f"Empty text at {path}:{row_number}")
        if row["evidence"] and row["evidence"] not in row["text"]:
            raise ValueError(f"Gold evidence is not an exact text span at {path}:{row_number}")

    if split == "all":
        return rows
    return [row for row in rows if row["split"] == split]


def validate_distribution(rows: list[dict[str, str]]) -> dict[str, object]:
    dimension_counts = {dimension: 0 for dimension in DIMENSIONS}
    split_counts = {"dev": 0, "test": 0}
    split_dimension_counts = {
        split: {dimension: 0 for dimension in DIMENSIONS}
        for split in ("dev", "test")
    }
    label_counts = {label: 0 for label in LABELS}
    for row in rows:
        dimension_counts[row["dimension"]] += 1
        split_counts[row["split"]] += 1
        split_dimension_counts[row["split"]][row["dimension"]] += 1
        label_counts[row["label"]] += 1
    return {
        "total": len(rows),
        "dimensions": dimension_counts,
        "splits": split_counts,
        "labels": label_counts,
        "split_dimensions": split_dimension_counts,
        "valid": (
            len(rows) == 100
            and split_counts == {"dev": 20, "test": 80}
            and dimension_counts
            == {
                "explicit_risk": 20,
                "implicit_risk": 25,
                "ordinary_context": 20,
                "boundary_complex": 20,
                "insufficient_evidence": 15,
            }
            and split_dimension_counts
            == {
                "dev": {
                    "explicit_risk": 4,
                    "implicit_risk": 5,
                    "ordinary_context": 4,
                    "boundary_complex": 4,
                    "insufficient_evidence": 3,
                },
                "test": {
                    "explicit_risk": 16,
                    "implicit_risk": 20,
                    "ordinary_context": 16,
                    "boundary_complex": 16,
                    "insufficient_evidence": 12,
                },
            }
        ),
    }
