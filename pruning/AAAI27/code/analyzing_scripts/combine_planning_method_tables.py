#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path

GROUP_NAMES = {"classic", "classic_small", "numeric", "temporal"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        required=True,
        help="Collection root containing grouped benchmark planning_method_comparison files.",
    )
    return parser


def split_for_scope(scope: str | None) -> str:
    normalized = (scope or "").strip().lower()
    if normalized.startswith("training__"):
        return "training"
    if normalized.startswith("testing__") or normalized.startswith("testing_"):
        return "testing"
    return "unknown"


def collect_rows(root_dir: Path, split_filter: str | None = None) -> tuple[list[dict[str, str]], list[str]]:
    rows: list[dict[str, str]] = []
    headers = ["group", "benchmark"]
    for group_dir in sorted(path for path in root_dir.iterdir() if path.is_dir()):
        if group_dir.name not in GROUP_NAMES:
            continue
        for benchmark_dir in sorted(path for path in group_dir.iterdir() if path.is_dir()):
            table_path = benchmark_dir / "planning_method_comparison.tsv"
            if not table_path.exists():
                continue
            with table_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                if reader.fieldnames is None:
                    continue
                for fieldname in reader.fieldnames:
                    if fieldname not in headers:
                        headers.append(fieldname)
                benchmark_rows = []
                for row in reader:
                    scope = row.get("scope")
                    if scope == "overall":
                        continue
                    if split_filter is not None and split_for_scope(scope) != split_filter:
                        continue
                    benchmark_rows.append(
                        {
                            "group": group_dir.name,
                            "benchmark": benchmark_dir.name,
                            **row,
                        }
                    )
                if benchmark_rows:
                    rows.extend(benchmark_rows)
                    rows.append({})
    return rows, headers


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


def build_group_summary(root_dir: Path, split_filter: str | None = None) -> tuple[list[dict[str, str]], list[str]]:
    counts: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {
            "better": 0,
            "slightly_better": 0,
            "slightly_worse": 0,
            "worse": 0,
        }
    )

    for group_dir in sorted(path for path in root_dir.iterdir() if path.is_dir()):
        if group_dir.name not in GROUP_NAMES:
            continue
        for benchmark_dir in sorted(path for path in group_dir.iterdir() if path.is_dir()):
            table_path = benchmark_dir / "planning_method_comparison.tsv"
            if not table_path.exists():
                continue
            with table_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                if reader.fieldnames is None:
                    continue
                rows = [
                    row
                    for row in reader
                    if row.get("scope") not in {None, "", "overall"}
                    and (split_filter is None or split_for_scope(row.get("scope")) == split_filter)
                ]
            by_scope = defaultdict(dict)
            for row in rows:
                by_scope[str(row["scope"])][str(row["method"])] = row

            for scope, method_rows in by_scope.items():
                baseline = method_rows.get("baseline")
                if baseline is None:
                    continue
                baseline_solved = _parse_int(baseline.get("solved"))
                for method, row in method_rows.items():
                    if method == "baseline":
                        continue
                    solved = _parse_int(row.get("solved"))
                    baseline_shared = _parse_float(row.get("baseline_average_expanded_states_on_shared_solved_instances"))
                    method_shared = _parse_float(row.get("average_expanded_states_on_shared_solved_instances"))
                    if solved is None or baseline_solved is None:
                        continue

                    key = (group_dir.name, scope, method)
                    if solved > baseline_solved and (
                        baseline_shared is None or method_shared is None or method_shared < baseline_shared
                    ):
                        counts[key]["better"] += 1
                    elif solved == baseline_solved and baseline_shared is not None and method_shared is not None:
                        if method_shared < baseline_shared:
                            counts[key]["slightly_better"] += 1
                        elif method_shared > baseline_shared:
                            counts[key]["slightly_worse"] += 1
                    else:
                        counts[key]["worse"] += 1

    headers = ["group", "scope", "method", "better", "slightly_better", "slightly_worse", "worse"]
    rows = [
        {
            "group": group,
            "scope": scope,
            "method": method,
            "better": str(values["better"]),
            "slightly_better": str(values["slightly_better"]),
            "slightly_worse": str(values["slightly_worse"]),
            "worse": str(values["worse"]),
        }
        for (group, scope, method), values in sorted(counts.items())
    ]
    return rows, headers


def write_table(rows: list[dict[str, str]], headers: list[str], output_path: Path, delimiter: str) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(root_dir: Path, suffix: str, split_filter: str | None) -> None:
    rows, headers = collect_rows(root_dir, split_filter=split_filter)
    write_table(rows, headers, root_dir / f"planning_method_comparison_{suffix}.tsv", "\t")
    write_table(rows, headers, root_dir / f"planning_method_comparison_{suffix}.csv", ",")

    summary_rows, summary_headers = build_group_summary(root_dir, split_filter=split_filter)
    summary_suffix = "planning_method_group_summary" if suffix == "all" else f"planning_method_group_summary_{suffix}"
    write_table(summary_rows, summary_headers, root_dir / f"{summary_suffix}.tsv", "\t")
    write_table(summary_rows, summary_headers, root_dir / f"{summary_suffix}.csv", ",")


def main() -> None:
    args = build_parser().parse_args()
    write_outputs(args.input_dir, "all", split_filter=None)
    write_outputs(args.input_dir, "training", split_filter="training")
    write_outputs(args.input_dir, "testing", split_filter="testing")


if __name__ == "__main__":
    main()
