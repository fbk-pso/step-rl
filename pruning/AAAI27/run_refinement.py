#!/usr/bin/env python3
"""Run the AAAI-27 trace-refinement datasets from a portable manifest."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, TextIO


ARTIFACT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = ARTIFACT_ROOT / "code"
EXPERIMENTS_ROOT = ARTIFACT_ROOT / "experiments"
RL_ROOT = EXPERIMENTS_ROOT / "RL"
AUGMENTED_ROOT = EXPERIMENTS_ROOT / "augmented"
DATASETS_MANIFEST = ARTIFACT_ROOT / "datasets.json"
TRACE_PIPELINE = CODE_ROOT / "scripts" / "trace_pipeline.py"
BUILD_DATASET = CODE_ROOT / "build_dataset.py"
TMP_ROOT = AUGMENTED_ROOT / "tmp"
NEGATIVE_SAMPLE_COUNT = 150_000
DATASET_SEED = 42
REQUIRED_COLUMNS = frozenset({"problem_id", "solved", "trace"})

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate or refine the majsp, kitting, t_plant_watering, and "
            "matchcellar AAAI-27 trace datasets."
        )
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        help="Dataset names to process. All datasets are used when omitted.",
    )
    parser.add_argument(
        "--problem-id",
        dest="problem_ids",
        type=int,
        action="append",
        help=(
            "Process only this problem ID. Repeat for multiple IDs. By default, "
            "all IDs present in each input CSV are processed."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=int,
        help="TamerLite timeout in seconds per problem (default: datasets.json).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the layout and any present inputs without running refinement.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.resolve().relative_to(ARTIFACT_ROOT).as_posix()


def require_within(path: Path, root: Path, label: str) -> None:
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(
            f"{label} must stay under {root.relative_to(ARTIFACT_ROOT)}: {path}"
        )


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def open_trace_csv(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def resolve_input(configured_path: Path) -> Path | None:
    if configured_path.is_file():
        return configured_path
    compressed_path = Path(f"{configured_path}.gz")
    if compressed_path.is_file():
        return compressed_path
    return None


def validate_configuration(path: Path) -> tuple[dict[str, Any], int | None]:
    if not path.is_file():
        raise ValueError(f"configuration is missing: {relative(path)}")

    config = load_json(path)
    problems_config = config.get("problems_config")
    if not isinstance(problems_config, dict):
        raise ValueError(f"{relative(path)} has no problems_config object")

    required = {"problem_package", "problem_class", "problem_params"}
    missing = sorted(required - problems_config.keys())
    if missing:
        raise ValueError(
            f"{relative(path)} is missing problems_config fields: {', '.join(missing)}"
        )

    package_path = CODE_ROOT.joinpath(
        *str(problems_config["problem_package"]).split(".")
    ).with_suffix(".py")
    if not package_path.is_file():
        raise ValueError(
            f"{relative(path)} references missing module "
            f"{problems_config['problem_package']}"
        )

    raw_params = problems_config["problem_params"]
    if not isinstance(raw_params, list):
        raise ValueError(
            f"{relative(path)} problems_config.problem_params must be a list"
        )
    params = [tuple(value) if isinstance(value, list) else value for value in raw_params]
    try:
        module = importlib.import_module(str(problems_config["problem_package"]))
        generator_class = getattr(module, str(problems_config["problem_class"]))
        generator = generator_class(*params)
        generator_size = generator.size()
    except (AttributeError, ImportError, TypeError, ValueError) as error:
        raise ValueError(
            f"{relative(path)} cannot construct "
            f"{problems_config['problem_package']}."
            f"{problems_config['problem_class']}: {error}"
        ) from error

    if generator_size is not None and (
        not isinstance(generator_size, int) or generator_size <= 0
    ):
        raise ValueError(
            f"{relative(path)} generator returned invalid size {generator_size!r}"
        )
    return problems_config, generator_size


def inspect_trace_csv(path: Path) -> dict[str, Any]:
    problem_ids: set[int] = set()
    solved_problem_ids: set[int] = set()
    solved_counts = {True: 0, False: 0}
    row_count = 0

    with open_trace_csv(path) as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        if reader.fieldnames is None:
            raise ValueError(f"{relative(path)} has no header")

        original_fields = list(reader.fieldnames)
        normalized_fields = [field.strip() for field in original_fields]
        field_map = dict(zip(normalized_fields, original_fields))
        missing = sorted(REQUIRED_COLUMNS - field_map.keys())
        if missing:
            raise ValueError(
                f"{relative(path)} is missing required columns: {', '.join(missing)}"
            )

        for line_number, row in enumerate(reader, start=2):
            row_count += 1
            try:
                problem_id = int(row[field_map["problem_id"]].strip())
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{relative(path)}:{line_number} has an invalid problem_id"
                ) from error

            solved_text = str(row[field_map["solved"]]).strip().lower()
            if solved_text not in {"true", "false"}:
                raise ValueError(
                    f"{relative(path)}:{line_number} has solved={solved_text!r}; "
                    "expected True or False"
                )

            trace = str(row[field_map["trace"]]).strip()
            if not trace:
                raise ValueError(
                    f"{relative(path)}:{line_number} has an empty trace"
                )

            problem_ids.add(problem_id)
            is_solved = solved_text == "true"
            solved_counts[is_solved] += 1
            if is_solved:
                solved_problem_ids.add(problem_id)

    if row_count == 0:
        raise ValueError(f"{relative(path)} contains no trace rows")

    return {
        "rows": row_count,
        "problem_ids": sorted(problem_ids),
        "solved_problem_ids": sorted(solved_problem_ids),
        "solved_rows": solved_counts[True],
        "unsolved_rows": solved_counts[False],
        "sha256": sha256(path),
    }


def select_datasets(
    manifest: dict[str, Any], requested: list[str]
) -> list[tuple[str, dict[str, Any]]]:
    available = manifest.get("datasets", {})
    if not isinstance(available, dict) or not available:
        raise ValueError("datasets.json contains no datasets")

    selected_names = requested or [
        name
        for name, entry in available.items()
        if entry.get("refinement_enabled", True)
    ]
    unknown = sorted(set(selected_names) - set(available))
    if unknown:
        raise ValueError(
            f"unknown dataset(s): {', '.join(unknown)}; "
            f"choose from {', '.join(available)}"
        )
    disabled = [
        name
        for name in selected_names
        if not available[name].get("refinement_enabled", True)
    ]
    if disabled:
        raise ValueError(
            f"refinement is disabled by datasets.json for {', '.join(disabled)}"
        )
    return [(name, available[name]) for name in selected_names]


def validate_dataset(
    name: str, entry: dict[str, str]
) -> tuple[Path, Path | None, Path, dict[str, Any], dict[str, Any] | None]:
    configuration = ARTIFACT_ROOT / entry["configuration"]
    configured_input = ARTIFACT_ROOT / entry["input"]
    output = ARTIFACT_ROOT / entry["output"]
    require_within(configuration, RL_ROOT, f"{name} configuration")
    require_within(configured_input, RL_ROOT, f"{name} input")
    require_within(output, AUGMENTED_ROOT, f"{name} output")

    problems_config, generator_size = validate_configuration(configuration)
    input_path = resolve_input(configured_input)
    input_info = inspect_trace_csv(input_path) if input_path is not None else None
    if input_info is not None and generator_size is not None:
        invalid_ids = [
            problem_id
            for problem_id in input_info["problem_ids"]
            if problem_id < 0 or problem_id >= generator_size
        ]
        if invalid_ids:
            displayed_ids = ", ".join(map(str, invalid_ids[:10]))
            suffix = " ..." if len(invalid_ids) > 10 else ""
            raise ValueError(
                f"{name}: problem IDs outside generator range "
                f"0..{generator_size - 1}: {displayed_ids}{suffix}"
            )

    generator_info = {
        "definition": problems_config,
        "problem_count": generator_size,
    }
    return configuration, input_path, output, generator_info, input_info


def validate_problem_selection(
    name: str,
    input_info: dict[str, Any],
    requested_problem_ids: list[int] | None,
) -> list[int]:
    present_ids = set(input_info["problem_ids"])
    problem_ids = (
        sorted(set(requested_problem_ids))
        if requested_problem_ids
        else input_info["problem_ids"]
    )
    absent_ids = sorted(set(problem_ids) - present_ids)
    if absent_ids:
        raise ValueError(
            f"{name}: requested problem IDs are absent from the input: "
            f"{', '.join(map(str, absent_ids))}"
        )
    solved_ids = set(input_info["solved_problem_ids"])
    without_solution = sorted(set(problem_ids) - solved_ids)
    if without_solution:
        raise ValueError(
            f"{name}: every refined problem needs at least one solved trace; "
            f"missing for problem IDs {', '.join(map(str, without_solution))}"
        )
    return problem_ids


def directory_size(path: Path) -> int:
    return sum(
        child.stat().st_size
        for child in path.rglob("*")
        if child.is_file()
    )


def human_size(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def warn_temporary_workspace(workspace: Path) -> tuple[int, str]:
    size_bytes = directory_size(workspace)
    readable_size = human_size(size_bytes)
    cleanup_path = relative(workspace)
    print(
        "[WARNING] Temporary augmentation files remain at "
        f"{cleanup_path} ({readable_size}; {size_bytes:,} bytes). "
        "After verifying the final traces.csv, delete this directory on the "
        f"host to reclaim {readable_size}: rm -rf -- {cleanup_path}",
        file=sys.stderr,
        flush=True,
    )
    return size_bytes, readable_size


def print_temporary_root_summary() -> None:
    size_bytes = directory_size(TMP_ROOT) if TMP_ROOT.is_dir() else 0
    workspace_count = (
        sum(1 for child in TMP_ROOT.iterdir() if child.is_dir())
        if TMP_ROOT.is_dir()
        else 0
    )
    print(
        f"[TMP] {relative(TMP_ROOT)}: {workspace_count} workspace(s), "
        f"{human_size(size_bytes)} ({size_bytes:,} bytes)",
        flush=True,
    )


def run_dataset(
    name: str,
    configuration: Path,
    input_path: Path,
    output_path: Path,
    input_info: dict[str, Any],
    requested_problem_ids: list[int] | None,
    timeout: int,
    refinement_pipeline: list[str],
) -> None:
    problem_ids = validate_problem_selection(
        name, input_info, requested_problem_ids
    )

    output_path.mkdir(parents=True, exist_ok=True)
    training_configuration = output_path / "configurations.json"
    shutil.copy2(configuration, training_configuration)
    training_domain = output_path / "domain.anml"
    if not training_domain.is_file():
        raise ValueError(
            f"{name}: training domain is missing: {relative(training_domain)}"
        )

    workspace = TMP_ROOT / name
    refined_datasets = workspace / "refined_datasets"
    refinement_stats = workspace / "refinement_stats"
    require_within(workspace, TMP_ROOT, f"{name} temporary workspace")
    if workspace.exists():
        size_bytes = directory_size(workspace)
        raise ValueError(
            f"{name}: temporary workspace already exists: {relative(workspace)} "
            f"({human_size(size_bytes)}; {size_bytes:,} bytes). Preserve anything "
            "needed, then remove that exact directory before retrying"
        )
    refined_datasets.mkdir(parents=True)
    refinement_stats.mkdir()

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

    started = time.monotonic()
    temporary_bytes = 0
    temporary_human_size = "0 B"
    try:
        for problem_id in problem_ids:
            command = [
                sys.executable,
                str(TRACE_PIPELINE),
                "--path_to_configuration_file",
                str(configuration),
                "--path_to_dataset_traces",
                str(input_path),
                "--path_where_save_refined_dataset",
                str(refined_datasets),
                "--path_where_save_stats",
                str(refinement_stats),
                "--timeout",
                str(timeout),
                "--problem_id_tsb",
                str(problem_id),
                "--refinement_pipeline",
                *refinement_pipeline,
            ]
            print(f"[RUN] {name}: problem_id={problem_id}", flush=True)
            subprocess.run(
                command,
                cwd=CODE_ROOT,
                env=environment,
                check=True,
            )

        traces_path = output_path / "traces.csv"
        build_command = [
            sys.executable,
            str(BUILD_DATASET),
            str(refined_datasets),
            str(traces_path),
            str(NEGATIVE_SAMPLE_COUNT),
            "--seed",
            str(DATASET_SEED),
            "--db-path",
            str(workspace / "build_dataset.tmp_db"),
        ]
        print(
            f"[BUILD] {name}: all positives + up to "
            f"{NEGATIVE_SAMPLE_COUNT:,} negatives (seed {DATASET_SEED})",
            flush=True,
        )
        subprocess.run(
            build_command,
            cwd=CODE_ROOT,
            env=environment,
            check=True,
        )
        refined_info = inspect_trace_csv(traces_path)
        temporary_bytes = directory_size(workspace)
        temporary_human_size = human_size(temporary_bytes)
    except BaseException:
        warn_temporary_workspace(workspace)
        raise

    output_files = [output_path / "traces.csv"]
    run_manifest = {
        "schema_version": 1,
        "dataset": name,
        "configuration": {
            "path": relative(training_configuration),
            "sha256": sha256(training_configuration),
        },
        "domain": {
            "path": relative(training_domain),
            "sha256": sha256(training_domain),
        },
        "input": {
            "path": relative(input_path),
            **input_info,
        },
        "problem_ids": problem_ids,
        "refinement_pipeline": refinement_pipeline,
        "timeout_seconds_per_problem": timeout,
        "environment": {
            "DISABLE_RUSTAMER": "1",
            "PYTHONHASHSEED": "0",
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "wall_clock_seconds": round(time.monotonic() - started, 6),
        "dataset_builder": {
            "path": relative(BUILD_DATASET),
            "negative_sample_target": NEGATIVE_SAMPLE_COUNT,
            "seed": DATASET_SEED,
        },
        "refined_csv": refined_info,
        "temporary_workspace": {
            "path": relative(workspace),
            "refined_datasets": relative(refined_datasets),
            "refinement_stats": relative(refinement_stats),
            "bytes_reclaimable": temporary_bytes,
            "human_readable_size": temporary_human_size,
        },
        "outputs": {
            relative(path): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in output_files
        },
    }
    manifest_path = output_path / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"[DONE] {name}: {refined_info['rows']} refined rows -> "
        f"{relative(output_path / 'traces.csv')}"
    )
    warn_temporary_workspace(workspace)


def main() -> int:
    args = parse_args()
    manifest = load_json(DATASETS_MANIFEST)
    selected = select_datasets(manifest, args.datasets)
    if not args.datasets:
        skipped = [
            name
            for name, entry in manifest["datasets"].items()
            if not entry.get("refinement_enabled", True)
        ]
        for name in skipped:
            print(f"[SKIP] {name}: refinement is disabled by datasets.json")

    if not TRACE_PIPELINE.is_file():
        raise ValueError(f"trace pipeline is missing: {TRACE_PIPELINE}")
    if not BUILD_DATASET.is_file():
        raise ValueError(f"dataset builder is missing: {BUILD_DATASET}")

    timeout = (
        int(manifest.get("timeout_seconds", 10))
        if args.timeout is None
        else args.timeout
    )
    if timeout <= 0:
        raise ValueError("--timeout must be greater than zero")
    refinement_pipeline = manifest.get("refinement_pipeline", ["tsb"])
    if not isinstance(refinement_pipeline, list) or not refinement_pipeline:
        raise ValueError("datasets.json refinement_pipeline must be a non-empty list")

    validated: list[
        tuple[str, Path, Path, Path, dict[str, Any], dict[str, Any]]
    ] = []
    pending = 0

    for name, entry in selected:
        configuration, input_path, output, generator_info, input_info = (
            validate_dataset(name, entry)
        )
        if input_path is None:
            pending += 1
            print(
                f"[PENDING] {name}: add {entry['input']} or {entry['input']}.gz"
            )
            continue

        validate_problem_selection(name, input_info, args.problem_ids)
        print(
            f"[READY] {name}: {input_info['rows']} rows, "
            f"{len(input_info['problem_ids'])} problem IDs, "
            f"{input_info['solved_rows']} solved, "
            f"{input_info['unsolved_rows']} unsolved, "
            f"generator size {generator_info['problem_count']}"
        )
        validated.append(
            (
                name,
                configuration,
                input_path,
                output,
                generator_info,
                input_info,
            )
        )

    if args.check:
        print(
            f"Checked {len(selected)} dataset(s): "
            f"{len(validated)} ready, {pending} pending."
        )
        return 0

    if pending:
        raise ValueError(
            "one or more selected datasets are missing; add them or select only "
            "the datasets that are ready"
        )

    for name, configuration, input_path, output, _, input_info in validated:
        run_dataset(
            name=name,
            configuration=configuration,
            input_path=input_path,
            output_path=output,
            input_info=input_info,
            requested_problem_ids=args.problem_ids,
            timeout=timeout,
            refinement_pipeline=refinement_pipeline,
        )
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except (
        KeyError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        exit_code = 2
    finally:
        print_temporary_root_summary()
    raise SystemExit(exit_code)
