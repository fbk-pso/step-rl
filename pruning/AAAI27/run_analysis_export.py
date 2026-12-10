#!/usr/bin/env python3
"""Export paper analysis with the intermediate CSV, TSV, SVG and JSONL files.

This publication helper retains the intermediate outputs that run_analysis.py
normally removes after producing the flat PDF collection. The frozen paper
analysis entry point remains unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any


ARTIFACT_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_ROOT = ARTIFACT_ROOT / "experiments"
DATASETS_MANIFEST = ARTIFACT_ROOT / "datasets.json"
ANALYSIS_CODE = ARTIFACT_ROOT / "code" / "analyzing_scripts"

if str(ANALYSIS_CODE) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_CODE))

import artifact_outputs


def _load_module(name: str, path: Path) -> ModuleType:
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise ValueError(f"cannot import analysis module: {path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def portable_paths(value: Any) -> Any:
    """Replace artifact-root absolute paths in generated metadata."""
    if isinstance(value, dict):
        return {
            key: portable_paths(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [portable_paths(item) for item in value]
    if isinstance(value, str):
        root = str(ARTIFACT_ROOT)
        if value == root:
            return "."
        if value.startswith(root + "/"):
            return value[len(root) + 1 :]
    return value


analyze_planning = _load_module(
    "aaai27_analyze_planning",
    ANALYSIS_CODE / "analyze_planning.py",
)
combine_tables = _load_module(
    "aaai27_combine_planning_method_tables",
    ANALYSIS_CODE / "combine_planning_method_tables.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate planning tables, scatter/cactus plots, and automata-learning "
            "tables from run_planning.py JSONL outputs. Combined analysis writes "
            "one flat PDF directory under experiments/augmented/analysis."
        )
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        help="Datasets to analyze. All configured datasets are used when omitted.",
    )
    parser.add_argument(
        "--experiment-source",
        choices=("RL", "augmented", "both"),
        default="both",
        help=(
            "Experiment tree to analyze. 'both' writes one flat PDF directory "
            "containing without-augmentation (RL) and with-augmentation outputs."
        ),
    )
    parser.add_argument(
        "--scope",
        action="append",
        choices=("training", "testing"),
        help="Repeat to analyze multiple scopes. Defaults to testing.",
    )
    parser.add_argument(
        "--result-tag",
        help=(
            "Tag passed to run_planning.py --output-tag. Omit for the untagged "
            "planning_results.jsonl files."
        ),
    )
    parser.add_argument(
        "--rl-result-tag",
        help="Planning result tag for RL when --experiment-source=both.",
    )
    parser.add_argument(
        "--augmented-result-tag",
        help="Planning result tag for augmented when --experiment-source=both.",
    )
    parser.add_argument(
        "--analysis-tag",
        help=(
            "Analysis directory name. Combined output is written below "
            "experiments/augmented/analysis; single-source output stays below "
            "the selected experiment tree."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing analysis directory with the same analysis tag.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate input result sets and learned automata without writing.",
    )
    return parser.parse_args()


def _portable_tag(value: str, option: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is None:
        raise ValueError(
            f"{option} must start with a letter or digit and contain only "
            "letters, digits, dots, underscores, or hyphens"
        )
    return value


def load_dataset_names(requested: list[str], experiment_source: str) -> list[str]:
    payload = json.loads(DATASETS_MANIFEST.read_text(encoding="utf-8"))
    entries = payload["datasets"]
    available = list(entries)
    names = requested or [
        name
        for name, entry in entries.items()
        if experiment_source
        in entry.get("training_trace_sources", ("RL", "augmented"))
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
        if experiment_source
        not in entries[name].get("training_trace_sources", ("RL", "augmented"))
    ]
    if unsupported:
        raise ValueError(
            f"{experiment_source} analysis is disabled for "
            f"{', '.join(unsupported)}"
        )
    return list(dict.fromkeys(names))


def result_paths(
    dataset: str,
    scope: str,
    result_tag: str | None,
    experiment_source: str,
) -> tuple[Path, Path]:
    suffix = "" if result_tag is None else f"_{result_tag}"
    scope_dir = EXPERIMENTS_ROOT / experiment_source / dataset / scope
    return (
        scope_dir / f"planning_results{suffix}.jsonl",
        scope_dir / f"planning_run_manifest{suffix}.json",
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"{path}:{line_number} is not a JSON object")
        records.append(payload)
    if not records:
        raise ValueError(f"planning result file is empty: {path}")
    return records


def validate_result_set(
    dataset: str,
    scope: str,
    result_tag: str | None,
    experiment_source: str,
) -> tuple[Path, Path, dict[str, Any]]:
    jsonl_path, manifest_path = result_paths(
        dataset, scope, result_tag, experiment_source
    )
    if not jsonl_path.is_file():
        raise ValueError(
            f"{dataset}/{scope}: missing {jsonl_path.relative_to(ARTIFACT_ROOT)}"
        )
    if not manifest_path.is_file():
        raise ValueError(
            f"{dataset}/{scope}: missing {manifest_path.relative_to(ARTIFACT_ROOT)}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != dataset or manifest.get("scope") != scope:
        raise ValueError(f"{manifest_path}: dataset/scope metadata mismatch")
    if manifest.get("output_tag") != result_tag:
        raise ValueError(f"{manifest_path}: output tag metadata mismatch")
    if manifest.get("experiment_source", experiment_source) != experiment_source:
        raise ValueError(f"{manifest_path}: experiment source metadata mismatch")
    records = load_jsonl(jsonl_path)
    if int(manifest.get("run_count", -1)) != len(records):
        raise ValueError(
            f"{manifest_path}: run_count={manifest.get('run_count')} but "
            f"{jsonl_path} contains {len(records)} records"
        )
    for record in records:
        if record.get("dataset") != dataset or record.get("scope") != scope:
            raise ValueError(f"{jsonl_path}: record dataset/scope mismatch")
    return jsonl_path, manifest_path, manifest


def result_set_is_absent(
    dataset: str,
    scope: str,
    result_tag: str | None,
    experiment_source: str,
) -> bool:
    """Return true only when neither member of a result set exists.

    A lone JSONL or manifest is not an unavailable result: it is an incomplete
    result set and must still fail validation.
    """
    jsonl_path, manifest_path = result_paths(
        dataset, scope, result_tag, experiment_source
    )
    return not jsonl_path.exists() and not manifest_path.exists()


def _method_entry(record: dict[str, Any], automata_dir: Path) -> dict[str, Any]:
    name = str(record["method_name"])
    label = str(record["method"])
    kind = str(record["kind"])
    entry: dict[str, Any] = {"name": name, "label": label, "kind": kind}
    method_dir = automata_dir / name
    if kind == "single_dfa":
        dot_path = method_dir / "automaton.dot"
        if not dot_path.is_file():
            raise ValueError(f"{label}: missing {dot_path}")
        entry["dot_path"] = str(dot_path.resolve())
    elif kind == "multi_dfa":
        summary_path = method_dir / "summary.json"
        if summary_path.is_file():
            entry["summary_path"] = str(summary_path.resolve())
        elif method_dir.is_dir() and any(method_dir.rglob("automaton.dot")):
            entry["automata_root"] = str(method_dir.resolve())
        else:
            raise ValueError(f"{label}: missing multi-automata output under {method_dir}")
    else:
        raise ValueError(f"unsupported learned method kind: {kind}")
    return entry


def build_methods(
    records: list[dict[str, Any]],
    automata_dir: Path,
) -> list[dict[str, Any]]:
    by_label: dict[str, dict[str, Any]] = {}
    for record in records:
        label = str(record.get("method", ""))
        if label in {"baseline", "baseline_fd"}:
            continue
        entry = _method_entry(record, automata_dir)
        existing = by_label.get(label)
        if existing is not None and existing != entry:
            raise ValueError(f"conflicting method metadata for {label}")
        by_label[label] = entry
    return [by_label[label] for label in sorted(by_label)]


def _scope_analysis(
    dataset: str,
    scope: str,
    records: list[dict[str, Any]],
    automata_dir: Path,
    output_dir: Path,
) -> list[dict[str, Any]]:
    methods = build_methods(records, automata_dir)
    for record in records:
        record["workload_scope"] = scope
    training_stats = analyze_planning.load_automata_training_stats(
        methods, output_dir
    )
    summary = analyze_planning.summarize(records, methods)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "planning_results.jsonl").write_text(
        "".join(
            json.dumps(record, sort_keys=True) + "\n"
            for record in summary["records"]
        ),
        encoding="utf-8",
    )
    analyze_planning.write_csv(
        summary["records"], output_dir / "planning_results.csv"
    )
    rows, headers = analyze_planning.build_method_comparison_rows(
        summary["per_heuristic_summary"],
        summary["overall_summary"],
        training_stats,
    )
    analyze_planning.write_table(
        rows,
        headers,
        output_dir / "planning_method_comparison.csv",
        delimiter=",",
    )
    analyze_planning.write_table(
        rows,
        headers,
        output_dir / "planning_method_comparison.tsv",
        delimiter="\t",
    )
    (output_dir / "planning_summary.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "scope": scope,
                "methods": portable_paths(methods),
                "automata_training_stats": portable_paths(training_stats),
                "heuristics": summary["heuristics"],
                "generated_scatter_plots": [],
                "skipped_comparisons": summary["skipped_comparisons"],
                "per_heuristic_summary": summary["per_heuristic_summary"],
                "overall_summary": summary["overall_summary"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary["records"]


def merge_scope_comparisons(
    scope_outputs: list[Path],
    benchmark_output: Path,
) -> None:
    rows: list[dict[str, str]] = []
    headers: list[str] = []
    for scope_output in scope_outputs:
        table_path = scope_output / "planning_method_comparison.tsv"
        with table_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if reader.fieldnames is None:
                continue
            for header in reader.fieldnames:
                if header not in headers:
                    headers.append(header)
            rows.extend(reader)
    benchmark_output.parent.mkdir(parents=True, exist_ok=True)
    with benchmark_output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def combine_comparisons(
    datasets: list[str],
    scope_outputs: dict[str, list[Path]],
    output_dir: Path,
) -> list[dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="aaai27-analysis-combine-") as temporary:
        stage_root = Path(temporary)
        for dataset in datasets:
            benchmark_dir = stage_root / "temporal" / dataset
            merge_scope_comparisons(
                scope_outputs[dataset],
                benchmark_dir / "planning_method_comparison.tsv",
            )
        combine_tables.write_outputs(stage_root, "all", split_filter=None)
        combined_path = stage_root / "planning_method_comparison_all.csv"
        with combined_path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generated_files(output_dir: Path) -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(output_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path.name != "analysis_manifest.json"
    ]


def write_combined_scatter_plots(
    records_by_dataset: dict[str, list[dict[str, Any]]],
    output_dir: Path,
) -> None:
    scatter_dir = output_dir / "scatter"
    scatter_dir.mkdir(parents=True, exist_ok=True)
    for dataset, records in records_by_dataset.items():
        benchmark_stage = scatter_dir / dataset
        generated = analyze_planning.write_scatter_plots(
            records,
            benchmark_stage,
            title_prefix=dataset,
        )
        for filename in generated:
            source = benchmark_stage / filename
            source.replace(scatter_dir / f"{dataset}__{filename}")
        shutil.rmtree(benchmark_stage)


def _source_label(experiment_source: str) -> str:
    return (
        "without_augmentation"
        if experiment_source == "RL"
        else "with_augmentation"
    )


def _supported_datasets_for_source(
    requested: list[str], experiment_source: str
) -> list[str]:
    payload = json.loads(DATASETS_MANIFEST.read_text(encoding="utf-8"))
    entries = payload["datasets"]
    names = requested or list(entries)
    return [
        name
        for name in names
        if experiment_source
        in entries[name].get("training_trace_sources", ("RL", "augmented"))
    ]


def _copy_combined_pdfs(
    source_dir: Path, output_dir: Path, experiment_source: str
) -> list[str]:
    label = _source_label(experiment_source)
    copied = []
    for source in sorted(source_dir.rglob("*.pdf")):
        relative = source.relative_to(source_dir)
        parts = [label, *relative.parts]
        filename = "__".join(parts)
        destination = output_dir / filename
        shutil.copy2(source, destination)
        copied.append(filename)
    return copied


def run_both_sources(args: argparse.Namespace) -> int:
    if args.result_tag and (args.rl_result_tag or args.augmented_result_tag):
        raise ValueError(
            "use either --result-tag for both sources or the two source-specific "
            "result-tag options"
        )
    analysis_tag = _portable_tag(
        args.analysis_tag or args.result_tag or "combined",
        "--analysis-tag",
    )
    analysis_root = EXPERIMENTS_ROOT / "augmented" / "analysis"
    output_dir = analysis_root / analysis_tag
    if not args.check and output_dir.exists():
        if not args.overwrite:
            raise ValueError(
                f"analysis output already exists: "
                f"{output_dir.relative_to(ARTIFACT_ROOT)}; choose --analysis-tag "
                "or pass --overwrite"
            )
        shutil.rmtree(output_dir)

    source_manifests: dict[str, dict[str, Any]] = {}
    generated_pdfs: list[str] = []
    stage_dirs: list[Path] = []
    try:
        if not args.check:
            output_dir.mkdir(parents=True)
        for experiment_source in ("RL", "augmented"):
            datasets = _supported_datasets_for_source(
                args.datasets, experiment_source
            )
            if not datasets:
                print(f"[SKIP] {experiment_source}: no configured datasets")
                continue
            stage_tag = f"stage-{analysis_tag}-{experiment_source.lower()}"
            stage_dir = EXPERIMENTS_ROOT / experiment_source / "analysis" / stage_tag
            stage_dirs.append(stage_dir)
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                *datasets,
                "--experiment-source",
                experiment_source,
                "--analysis-tag",
                stage_tag,
            ]
            for scope in list(dict.fromkeys(args.scope or ["testing"])):
                command.extend(["--scope", scope])
            source_result_tag = (
                args.result_tag
                or (
                    args.rl_result_tag
                    if experiment_source == "RL"
                    else args.augmented_result_tag
                )
            )
            if source_result_tag:
                command.extend(["--result-tag", source_result_tag])
            if args.check:
                command.append("--check")
            else:
                command.append("--overwrite")
            subprocess.run(command, cwd=ARTIFACT_ROOT, check=True)
            if args.check:
                continue
            manifest_path = stage_dir / "analysis_manifest.json"
            if not manifest_path.is_file():
                print(
                    f"[SKIP] {experiment_source}: no matching planning result "
                    "sets are available"
                )
                continue
            source_manifests[experiment_source] = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            generated_pdfs.extend(
                _copy_combined_pdfs(stage_dir, output_dir, experiment_source)
            )
        if args.check:
            print("[DONE] checked both analysis sources")
            return 0
        if not source_manifests:
            shutil.rmtree(output_dir)
            print("[SKIP] no matching planning result sets are available")
            return 0
        manifest = {
            "schema_version": 1,
            "analysis_tag": analysis_tag,
            "experiment_sources": list(source_manifests),
            "source_labels": {
                "RL": "without_augmentation",
                "augmented": "with_augmentation",
            },
            "result_tags": {
                "RL": args.result_tag or args.rl_result_tag,
                "augmented": args.result_tag or args.augmented_result_tag,
            },
            "scopes": list(dict.fromkeys(args.scope or ["testing"])),
            "source_manifests": source_manifests,
            "generated_pdfs": sorted(generated_pdfs),
        }
        manifest["generated_files"] = generated_files(output_dir)
        (output_dir / "analysis_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            f"[DONE] wrote {len(generated_pdfs)} PDFs and one manifest under "
            f"{output_dir.relative_to(ARTIFACT_ROOT)}"
        )
        return 0
    except BaseException:
        if not args.check and output_dir.exists():
            shutil.rmtree(output_dir)
        raise
    finally:
        for stage_dir in stage_dirs:
            if stage_dir.exists():
                shutil.rmtree(stage_dir)


def main() -> int:
    args = parse_args()
    if args.experiment_source == "both":
        return run_both_sources(args)
    if args.rl_result_tag or args.augmented_result_tag:
        raise ValueError(
            "--rl-result-tag and --augmented-result-tag require "
            "--experiment-source=both"
        )
    experiment_source = args.experiment_source
    experiment_root = EXPERIMENTS_ROOT / experiment_source
    analysis_root = experiment_root / "analysis"
    datasets = load_dataset_names(args.datasets, experiment_source)
    if not args.datasets:
        payload = json.loads(DATASETS_MANIFEST.read_text(encoding="utf-8"))
        for dataset, entry in payload["datasets"].items():
            if experiment_source not in entry.get(
                "training_trace_sources", ("RL", "augmented")
            ):
                print(
                    f"[SKIP] {dataset}: {experiment_source} analysis is not "
                    "configured"
                )
    scopes = list(dict.fromkeys(args.scope or ["testing"]))
    result_tag = (
        None
        if args.result_tag is None
        else _portable_tag(args.result_tag, "--result-tag")
    )
    analysis_tag = _portable_tag(
        args.analysis_tag or result_tag or "untagged",
        "--analysis-tag",
    )
    contexts = []
    for dataset in datasets:
        automata_dir = experiment_root / dataset / "training" / "automata"
        for scope in scopes:
            if result_set_is_absent(
                dataset, scope, result_tag, experiment_source
            ):
                print(
                    f"[SKIP] {dataset}/{scope}: no matching planning result set"
                )
                continue
            if not automata_dir.is_dir():
                raise ValueError(
                    f"{dataset}: planning results exist but learned automata are "
                    f"missing under {automata_dir.relative_to(ARTIFACT_ROOT)}"
                )
            jsonl_path, manifest_path, manifest = validate_result_set(
                dataset, scope, result_tag, experiment_source
            )
            contexts.append(
                {
                    "dataset": dataset,
                    "scope": scope,
                    "jsonl": jsonl_path,
                    "manifest": manifest_path,
                    "run_count": manifest["run_count"],
                }
            )
            print(
                f"[READY] {dataset}/{scope}: {manifest['run_count']} runs from "
                f"{jsonl_path.relative_to(ARTIFACT_ROOT)}"
            )
    available_datasets = list(
        dict.fromkeys(str(context["dataset"]) for context in contexts)
    )
    if args.check:
        print(
            f"Checked {len(contexts)} available result set(s) for "
            f"{len(available_datasets)} dataset(s)."
        )
        return 0
    if not contexts:
        print("[SKIP] no matching planning result sets are available")
        return 0

    output_dir = analysis_root / analysis_tag
    if output_dir.exists():
        if not args.overwrite:
            raise ValueError(
                f"analysis output already exists: {output_dir.relative_to(ARTIFACT_ROOT)}; "
                "choose --analysis-tag or pass --overwrite"
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    scope_outputs: dict[str, list[Path]] = {
        dataset: [] for dataset in available_datasets
    }
    records_by_dataset: dict[str, list[dict[str, Any]]] = {
        dataset: [] for dataset in available_datasets
    }
    dataset_to_automata = {
        dataset: experiment_root / dataset / "training" / "automata"
        for dataset in available_datasets
    }
    for context in contexts:
        dataset = str(context["dataset"])
        scope = str(context["scope"])
        records = load_jsonl(Path(context["jsonl"]))
        scope_output = output_dir / "planning" / dataset / scope
        enriched = _scope_analysis(
            dataset,
            scope,
            records,
            dataset_to_automata[dataset],
            scope_output,
        )
        scope_outputs[dataset].append(scope_output)
        records_by_dataset[dataset].extend(enriched)
        print(f"[ANALYZED] {dataset}/{scope}: {len(enriched)} records")

    comparison_rows = combine_comparisons(
        available_datasets, scope_outputs, output_dir
    )
    planning_rows = artifact_outputs.build_planning_table_rows(
        comparison_rows, available_datasets
    )
    artifact_outputs.write_planning_tables(planning_rows, output_dir)
    automata_rows = artifact_outputs.collect_automata_rows(
        dataset_to_automata, available_datasets
    )
    artifact_outputs.write_automata_tables(automata_rows, output_dir)
    for filename, rows in (
        ("planning_table.csv", planning_rows),
        ("automata_learning_table.csv", automata_rows),
    ):
        if not rows:
            continue
        with (output_dir / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    cactus_rows = artifact_outputs.write_cactus_plots(
        records_by_dataset, output_dir / "cactus"
    )
    write_combined_scatter_plots(records_by_dataset, output_dir)
    cactus_selection = output_dir / "cactus" / "selection.csv"

    inputs = [
        {
            "dataset": context["dataset"],
            "scope": context["scope"],
            "planning_results": Path(context["jsonl"])
            .relative_to(ARTIFACT_ROOT)
            .as_posix(),
            "planning_results_sha256": sha256_file(Path(context["jsonl"])),
            "run_manifest": Path(context["manifest"])
            .relative_to(ARTIFACT_ROOT)
            .as_posix(),
            "run_manifest_sha256": sha256_file(Path(context["manifest"])),
            "run_count": context["run_count"],
        }
        for context in contexts
    ]
    manifest = {
        "schema_version": 1,
        "analysis_tag": analysis_tag,
        "result_tag": result_tag,
        "experiment_source": experiment_source,
        "datasets": available_datasets,
        "scopes": scopes,
        "inputs": inputs,
        "planning_table_rows": len(planning_rows),
        "automata_learning_table_rows": len(automata_rows),
        "cactus_plots": cactus_rows,
    }
    manifest["generated_files"] = generated_files(output_dir)
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"[DONE] wrote {len(manifest['generated_files']) + 1} files under "
        f"{output_dir.relative_to(ARTIFACT_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        KeyError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
