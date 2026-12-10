#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


EXPECTED_METHODS = [
    "single_plain",
    "single_split",
    "single_abstract",
    "multi-unary",
    "multi-action",
    "multi-repeated",
]


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--automata-dir", type=Path, required=True)
    return parser


def load_manifest(automata_dir: Path) -> dict[str, object]:
    manifest_path = automata_dir / "training_manifest.json"
    if not manifest_path.exists():
        return {
            "methods": EXPECTED_METHODS,
            "selected_methods": [],
        }
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def collect_records(automata_dir: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for stats_path in sorted(automata_dir.rglob("training_stats.json")):
        payload = json.loads(stats_path.read_text(encoding="utf-8"))
        payload["method_name"] = str(stats_path.parent.relative_to(automata_dir)).replace("/", "__")
        payload["training_stats_path"] = str(stats_path)
        records.append(payload)
    return records


def build_summary(records: list[dict[str, object]], manifest: dict[str, object]) -> dict[str, object]:
    by_method = {str(record["method_name"]): record for record in records}
    selected_methods = [str(entry) for entry in manifest.get("selected_methods", [])]
    expected_methods = selected_methods or [str(entry) for entry in manifest.get("methods", EXPECTED_METHODS)]
    missing_methods = [method for method in expected_methods if method not in by_method]

    successful_methods = sorted(
        records,
        key=lambda record: (
            float(record.get("time_to_learn_seconds", record.get("training_wall_clock_seconds", 0.0))),
            str(record["method_name"]),
        ),
    )

    return {
        "expected_methods": expected_methods,
        "completed_methods": sorted(by_method),
        "missing_methods": missing_methods,
        "fastest_to_slowest": [
            {
                "method_name": record["method_name"],
                "time_to_learn_seconds": record.get(
                    "time_to_learn_seconds",
                    record.get("training_wall_clock_seconds"),
                ),
                "training_wall_clock_seconds": record.get("training_wall_clock_seconds"),
            }
            for record in successful_methods
        ],
        "methods": {
            str(record["method_name"]): record
            for record in sorted(records, key=lambda record: str(record["method_name"]))
        },
    }


def write_csv(records: list[dict[str, object]], output_path: Path) -> None:
    headers = sorted({key for record in records for key in record.keys()})
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=headers)
        writer.writeheader()
        for record in records:
            normalized = {
                key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                for key, value in record.items()
            }
            writer.writerow(normalized)


def main():
    args = build_parser().parse_args()
    automata_dir = args.automata_dir
    manifest = load_manifest(automata_dir)
    records = collect_records(automata_dir)
    summary = build_summary(records, manifest)

    (automata_dir / "automata_training_results.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    write_csv(records, automata_dir / "automata_training_results.csv")
    (automata_dir / "automata_training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
