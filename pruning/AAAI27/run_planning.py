#!/usr/bin/env python3
"""Run planning locally over the AAAI-27 instances and learned automata."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any


ARTIFACT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = ARTIFACT_ROOT / "code"
EXPERIMENTS_ROOT = ARTIFACT_ROOT / "experiments"
DATASETS_MANIFEST = ARTIFACT_ROOT / "datasets.json"
PLANNING_WORKER = CODE_ROOT / "planning_experiment_worker.py"

for path in (
    CODE_ROOT,
    CODE_ROOT / "src",
    CODE_ROOT / "src" / "trace_preprocessing",
    CODE_ROOT / "tamerlite",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from profile_sets import load_profile_sets


def _is_multi_variant(name: str) -> bool:
    return name.startswith(("multi_", "multi_dfa_", "multi-"))


def _method_label(kind: str, name: str) -> str:
    aliases = {
        "single_abstract": "abstract",
        "single_plain": "plain",
        "single_split": "split",
    }
    short_name = aliases.get(name, name.removeprefix("multi-profile-"))
    return f"{kind}:{short_name}"


def discover_methods(automata_dir: Path) -> list[dict[str, Any]]:
    methods: list[dict[str, Any]] = []
    for variant_dir in sorted(path for path in automata_dir.iterdir() if path.is_dir()):
        name = variant_dir.name
        if _is_multi_variant(name):
            summary_path = variant_dir / "summary.json"
            if summary_path.is_file():
                methods.append(
                    {
                        "name": name,
                        "kind": "multi_dfa",
                        "label": _method_label("multi", name),
                        "summary_path": str(summary_path.resolve()),
                    }
                )
            elif any(variant_dir.rglob("automaton.dot")):
                methods.append(
                    {
                        "name": name,
                        "kind": "multi_dfa",
                        "label": _method_label("multi", name),
                        "automata_root": str(variant_dir.resolve()),
                    }
                )
            continue

        dot_path = variant_dir / "automaton.dot"
        if dot_path.is_file():
            methods.append(
                {
                    "name": name,
                    "kind": "single_dfa",
                    "label": _method_label("single", name),
                    "dot_path": str(dot_path.resolve()),
                }
            )
    return sorted(methods, key=lambda method: (method["kind"], method["name"]))


def select_configured_methods(
    methods: list[dict[str, Any]],
    training_dir: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    profiles_path = training_dir / "automata_profiles.json"
    if not profiles_path.is_file():
        return methods, []

    configured_names = list(
        dict.fromkeys(
            profile_set.resolved_method
            for profile_set in load_profile_sets(profiles_path).values()
        )
    )
    methods_by_name = {str(method["name"]): method for method in methods}
    selected = [
        methods_by_name[name] for name in configured_names if name in methods_by_name
    ]
    missing = [name for name in configured_names if name not in methods_by_name]
    return selected, missing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local baseline and automata-pruned planning experiments."
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        help="Dataset names to plan. All four datasets are used when omitted.",
    )
    parser.add_argument(
        "--scope",
        choices=("training", "testing"),
        default="testing",
    )
    parser.add_argument(
        "--automata-source",
        action="append",
        choices=("RL", "augmented"),
        help=(
            "Experiment tree containing the instances and trained automata. "
            "Select exactly one source; results are written back to that same "
            "tree. Default: augmented."
        ),
    )
    parser.add_argument(
        "--heuristic",
        action="append",
        choices=("hadd",),
        help="Planning heuristic. The artifact supports hadd only.",
    )
    parser.add_argument(
        "--method",
        action="append",
        help=(
            "Repeat to select method names or labels. Use baseline for the "
            "unpruned planner. By default baseline and all configured automata run."
        ),
    )
    parser.add_argument(
        "--problem-id",
        type=int,
        action="append",
        help="Repeat to select problem IDs. All available instances run by default.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum number of instances per dataset after filtering.",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--search", default="wastar")
    parser.add_argument("--weight", type=float, default=0.8)
    parser.add_argument(
        "--output-tag",
        help=(
            "Optional portable suffix for a separate result set, for example "
            "baseline-smoke."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing result set with the same output tag.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate automata and instance discovery without planning.",
    )
    return parser.parse_args()


def load_dataset_names(
    requested: list[str], automata_source: str
) -> list[str]:
    payload = json.loads(DATASETS_MANIFEST.read_text(encoding="utf-8"))
    entries = payload["datasets"]
    available = list(entries)
    supported = {
        name: list(entry.get("training_trace_sources", ("RL", "augmented")))
        for name, entry in entries.items()
    }
    names = requested or [
        name for name in available if automata_source in supported[name]
    ]
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise ValueError(
            f"unknown dataset(s): {', '.join(unknown)}; "
            f"choose from {', '.join(available)}"
        )
    unsupported = [
        name
        for name in names
        if automata_source not in supported[name]
    ]
    if unsupported:
        raise ValueError(
            f"{automata_source} experiments are disabled for "
            f"{', '.join(unsupported)}"
        )
    return list(dict.fromkeys(names))


def discover_instances(
    dataset: str, scope: str, experiment_source: str
) -> list[tuple[str, int, Path]]:
    instances_root = (
        EXPERIMENTS_ROOT / experiment_source / dataset / scope / "instances_sets"
    )
    records: list[tuple[str, int, Path]] = []
    pattern = re.compile(r"problem_(\d+)\.anml$")
    for set_dir in sorted(instances_root.glob("set_*")):
        instances_dir = set_dir / "planning_testing_set"
        if not instances_dir.is_dir():
            instances_dir = set_dir / "testing_set"
        for instance in sorted(instances_dir.glob("problem_*.anml")):
            match = pattern.fullmatch(instance.name)
            if match:
                records.append((set_dir.name, int(match.group(1)), instance))
    return sorted(records, key=lambda record: (record[0], record[1], str(record[2])))


def discover_planning_methods(
    dataset: str, automata_source: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    benchmark_dir = EXPERIMENTS_ROOT / automata_source / dataset
    training_dir = benchmark_dir / "training"
    automata_dir = training_dir / "automata"
    if not automata_dir.is_dir():
        return [], [], [f"{automata_source}/training/automata"]
    discovered = discover_methods(automata_dir)
    configured, missing = select_configured_methods(discovered, training_dir)
    for method in discovered:
        method["automata_source"] = automata_source
    return discovered, configured, missing


def qualify_methods(
    methods: list[dict[str, Any]], automata_source: str, qualify: bool
) -> list[dict[str, Any]]:
    qualified = []
    for method in methods:
        item = dict(method)
        item["automata_source"] = automata_source
        if qualify:
            item["name"] = f"{automata_source}:{method['name']}"
            item["label"] = f"{automata_source}:{method['label']}"
        qualified.append(item)
    return qualified


def select_methods(
    discovered: list[dict[str, Any]],
    requested: list[str] | None,
) -> list[dict[str, Any]]:
    baseline = {"name": "baseline", "kind": "baseline", "label": "baseline"}
    available = [baseline, *discovered]
    if not requested:
        return available

    selected = []
    unknown = []
    for value in requested:
        match = next(
            (
                method
                for method in available
                if value in {str(method["name"]), str(method["label"])}
            ),
            None,
        )
        if match is None:
            unknown.append(value)
        elif match not in selected:
            selected.append(match)
    if unknown:
        choices = ", ".join(
            sorted(
                {
                    str(method["name"])
                    for method in available
                }
                | {
                    str(method["label"])
                    for method in available
                }
            )
        )
        raise ValueError(
            f"unknown planning method(s): {', '.join(unknown)}; choose from {choices}"
        )
    return selected


def worker_command(
    method: dict[str, Any],
    instance: Path,
    heuristic: str,
    args: argparse.Namespace,
) -> list[str]:
    command = [
        sys.executable,
        str(PLANNING_WORKER),
        "--instance",
        str(instance),
        "--method-label",
        str(method["label"]),
        "--heuristic",
        heuristic,
        "--search",
        args.search,
        "--weight",
        str(args.weight),
        "--timeout",
        str(args.timeout),
    ]
    if method["kind"] == "single_dfa":
        command.extend(["--dot-path", str(method["dot_path"])])
    elif method["kind"] == "multi_dfa":
        if method.get("summary_path"):
            command.extend(["--summary-path", str(method["summary_path"])])
        elif method.get("automata_root"):
            command.extend(["--automata-root", str(method["automata_root"])])
        else:
            raise ValueError(f"{method['name']} has no planning automata path")
    return command


def artifact_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["DISABLE_RUSTAMER"] = "1"
    environment["PYTHONHASHSEED"] = "0"
    python_paths = [
        str(CODE_ROOT),
        str(CODE_ROOT / "tamerlite"),
        str(CODE_ROOT / "src"),
        str(CODE_ROOT / "src" / "trace_preprocessing"),
    ]
    if environment.get("PYTHONPATH"):
        python_paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)
    return environment


def run_worker(
    command: list[str],
    environment: dict[str, str],
    external_timeout: float,
) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            cwd=CODE_ROOT,
            env=environment,
            text=True,
            capture_output=True,
            timeout=external_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "external timeout",
            "solved": False,
            "raw_status": "EXTERNAL_TIMEOUT",
        }
    if completed.returncode != 0:
        return {
            "status": "worker error",
            "solved": False,
            "raw_status": f"WORKER_EXIT_{completed.returncode}",
            "stderr": completed.stderr[-2000:],
        }
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("planning worker produced no JSON output")
    result = json.loads(lines[-1])
    if str(result.get("raw_status", "")).startswith("ERROR:"):
        result["status"] = "worker error"
    return result


def result_paths(
    dataset: str,
    scope: str,
    output_tag: str | None,
    experiment_source: str,
) -> tuple[Path, ...]:
    suffix = "" if output_tag is None else f"_{output_tag}"
    output_dir = EXPERIMENTS_ROOT / experiment_source / dataset / scope
    return (
        output_dir / f"planning_results{suffix}.jsonl",
        output_dir / f"planning_results{suffix}.csv",
        output_dir / f"planning_run_manifest{suffix}.json",
    )


def write_results(
    dataset: str,
    scope: str,
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
    output_tag: str | None,
    experiment_source: str,
) -> None:
    jsonl_path, csv_path, manifest_path = result_paths(
        dataset, scope, output_tag, experiment_source
    )
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    jsonl_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    fieldnames = sorted({key for record in records for key in record})
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in record.items()
                }
            )
    manifest_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    if args.timeout <= 0:
        raise ValueError("--timeout must be greater than zero")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than zero")
    if args.output_tag is not None and re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.output_tag
    ) is None:
        raise ValueError(
            "--output-tag must start with a letter or digit and contain only "
            "letters, digits, dots, underscores, or hyphens"
        )
    if not PLANNING_WORKER.is_file():
        raise ValueError(f"missing planning worker: {PLANNING_WORKER}")

    automata_sources = list(dict.fromkeys(args.automata_source or ["augmented"]))
    if len(automata_sources) != 1:
        raise ValueError(
            "select exactly one --automata-source so RL and augmented "
            "experiments remain in separate directories"
        )
    automata_source = automata_sources[0]
    names = load_dataset_names(args.datasets, automata_source)
    if not args.datasets:
        payload = json.loads(DATASETS_MANIFEST.read_text(encoding="utf-8"))
        for name, entry in payload["datasets"].items():
            if automata_source not in entry.get(
                "training_trace_sources", ("RL", "augmented")
            ):
                print(
                    f"[SKIP] {name}: {automata_source} experiments are not "
                    "configured"
                )
    heuristics = args.heuristic or ["hadd"]
    contexts = []
    pending = 0
    baseline_only = args.method is not None and set(args.method) == {"baseline"}
    for name in names:
        instances = discover_instances(name, args.scope, automata_source)
        if args.problem_id:
            requested_ids = set(args.problem_id)
            instances = [
                record for record in instances if record[1] in requested_ids
            ]
        if args.limit is not None:
            instances = instances[: args.limit]
        discovered_methods = []
        configured_methods = []
        missing_methods = []
        source_discovered, source_configured, source_missing = (
            discover_planning_methods(name, automata_source)
        )
        discovered_methods.extend(source_discovered)
        configured_methods.extend(source_configured)
        missing_methods.extend(source_missing)
        methods = configured_methods if args.method is None else discovered_methods
        configured_incomplete = args.method is None and bool(missing_methods)
        if (
            not instances
            or (not methods and not baseline_only)
            or configured_incomplete
        ):
            missing = []
            if not instances:
                missing.append(f"{args.scope} ANML instances")
            if not methods and not baseline_only:
                missing.append("learned automata")
            elif configured_incomplete:
                missing.append(
                    "configured automata: " + ", ".join(missing_methods)
                )
            print(f"[PENDING] {name}: missing {', '.join(missing)}")
            pending += 1
            continue
        selected_methods = select_methods(methods, args.method)
        print(
            f"[READY] {name}: {len(instances)} instances, "
            f"{len(selected_methods)} methods, {len(heuristics)} heuristics"
        )
        if missing_methods and not baseline_only:
            print(
                f"[WARN] {name}: configured automata not found: "
                f"{', '.join(missing_methods)}"
            )
        contexts.append((name, instances, selected_methods))

    if args.check:
        print(
            f"Checked {len(names)} dataset(s): "
            f"{len(contexts)} ready, {pending} pending."
        )
        return 0
    if pending:
        raise ValueError("one or more selected datasets are not ready for planning")

    for name, _, _ in contexts:
        existing = [
            path
            for path in result_paths(
                name, args.scope, args.output_tag, automata_source
            )
            if path.exists()
        ]
        if existing and not args.overwrite:
            displayed = ", ".join(
                str(path.relative_to(ARTIFACT_ROOT)) for path in existing
            )
            raise ValueError(
                f"{name}: result files already exist ({displayed}); choose "
                "--output-tag or pass --overwrite"
            )

    environment = artifact_environment()
    execution_errors = 0
    for name, instances, methods in contexts:
        started = time.monotonic()
        results = []
        for set_name, problem_id, instance in instances:
            for heuristic in heuristics:
                for method in methods:
                    print(
                        f"[PLAN] {name}: {set_name}/problem_{problem_id}, "
                        f"{method['name']}, {heuristic}",
                        flush=True,
                    )
                    result = run_worker(
                        worker_command(method, instance, heuristic, args),
                        environment,
                        external_timeout=args.timeout + 60.0,
                    )
                    result.update(
                        {
                            "dataset": name,
                            "scope": args.scope,
                            "instance_set": set_name,
                            "problem_id": problem_id,
                            "method_name": method["name"],
                            "experiment_source": automata_source,
                            "automata_source": method.get("automata_source", "baseline"),
                        }
                    )
                    results.append(result)
        metadata = {
            "schema_version": 1,
            "dataset": name,
            "scope": args.scope,
            "output_tag": args.output_tag,
            "problem_ids": [problem_id for _, problem_id, _ in instances],
            "methods": [str(method["name"]) for method in methods],
            "experiment_source": automata_source,
            "automata_sources": [automata_source],
            "heuristics": heuristics,
            "search": args.search,
            "weight": args.weight,
            "timeout_seconds": args.timeout,
            "wall_clock_seconds": round(time.monotonic() - started, 6),
            "run_count": len(results),
            "solved_count": sum(bool(result.get("solved")) for result in results),
            "execution_error_count": sum(
                result.get("status") in {"worker error", "external timeout"}
                for result in results
            ),
        }
        execution_errors += int(metadata["execution_error_count"])
        write_results(
            name,
            args.scope,
            results,
            metadata,
            args.output_tag,
            automata_source,
        )
        print(
            f"[DONE] {name}: {metadata['solved_count']}/{len(results)} runs solved"
        )
    if execution_errors:
        raise ValueError(
            f"{execution_errors} planning worker run(s) failed; inspect the result files"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
