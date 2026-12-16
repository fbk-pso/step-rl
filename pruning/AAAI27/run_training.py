#!/usr/bin/env python3
"""Train the benchmark-specific automata in the AAAI-27 artifact."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ARTIFACT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = ARTIFACT_ROOT / "code"
EXPERIMENTS_ROOT = ARTIFACT_ROOT / "experiments"
DATASETS_MANIFEST = ARTIFACT_ROOT / "datasets.json"
TRAINING_SCRIPT = CODE_ROOT / "train_all_automata.sh"
REQUIRED_TRAINING_FILES = (
    "traces.csv",
    "domain.anml",
    "configurations.json",
    "automata_profiles.json",
)
TRACE_SOURCES = ("RL", "augmented")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the configured single and multi automata."
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        help="Dataset names to train. All four datasets are used when omitted.",
    )
    parser.add_argument(
        "--trace-source",
        choices=TRACE_SOURCES,
        default="augmented",
        help=(
            "Trace tree to train from. Automata are written under that same "
            "experiment tree; default: augmented."
        ),
    )
    parser.add_argument(
        "--methods",
        help=(
            "Optional comma-separated built-in methods. Profile-set methods run "
            "independently; restrict those with --profile-sets."
        ),
    )
    parser.add_argument(
        "--profile-sets",
        help=(
            "Optional comma-separated profile-set names from "
            "automata_profiles.json. By default all configured profile sets run."
        ),
    )
    parser.add_argument(
        "--rpni-algorithm",
        choices=("gsm", "classic"),
        default="gsm",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate training inputs without learning automata.",
    )
    return parser.parse_args()


def load_dataset_names(requested: list[str], trace_source: str) -> list[str]:
    payload = json.loads(DATASETS_MANIFEST.read_text(encoding="utf-8"))
    entries = payload["datasets"]
    available = list(entries)
    names = requested or [
        name
        for name, entry in entries.items()
        if trace_source in entry.get("training_trace_sources", TRACE_SOURCES)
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
        if trace_source not in entries[name].get(
            "training_trace_sources", TRACE_SOURCES
        )
    ]
    if unsupported:
        raise ValueError(
            f"{trace_source} training is disabled for {', '.join(unsupported)}: "
            "use --trace-source augmented"
        )
    return list(dict.fromkeys(names))


def source_training_dir(dataset: str, trace_source: str) -> Path:
    return EXPERIMENTS_ROOT / trace_source / dataset / "training"


def validate_training_dir(
    dataset: str, trace_source: str
) -> tuple[Path, list[str]]:
    directory = source_training_dir(dataset, trace_source)
    missing = [
        filename
        for filename in REQUIRED_TRAINING_FILES
        if not (directory / filename).is_file()
    ]
    if not missing:
        traces_path = directory / "traces.csv"
        if traces_path.stat().st_size == 0:
            missing.append("traces.csv (empty)")
        try:
            profiles = json.loads(
                (directory / "automata_profiles.json").read_text(encoding="utf-8")
            )
            if not profiles.get("profile_sets"):
                missing.append("automata_profiles.json (no profile_sets)")
        except (OSError, json.JSONDecodeError):
            missing.append("automata_profiles.json (invalid JSON)")
    return directory, missing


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


def main() -> int:
    args = parse_args()
    if not TRAINING_SCRIPT.is_file():
        raise ValueError(f"missing training entry point: {TRAINING_SCRIPT}")

    names = load_dataset_names(args.datasets, args.trace_source)
    if not args.datasets:
        payload = json.loads(DATASETS_MANIFEST.read_text(encoding="utf-8"))
        skipped = [
            name
            for name, entry in payload["datasets"].items()
            if args.trace_source
            not in entry.get("training_trace_sources", TRACE_SOURCES)
        ]
        for name in skipped:
            print(
                f"[SKIP] {name}: {args.trace_source} traces are not a supported "
                "training source"
            )
    ready: list[tuple[str, Path]] = []
    for name in names:
        directory, missing = validate_training_dir(name, args.trace_source)
        if missing:
            print(
                f"[PENDING] {name} ({args.trace_source}): "
                f"missing {', '.join(missing)}"
            )
        else:
            print(
                f"[READY] {name} ({args.trace_source}): "
                f"{directory.relative_to(ARTIFACT_ROOT)}"
            )
            ready.append((name, directory))

    if args.check:
        print(
            f"Checked {len(names)} dataset(s): "
            f"{len(ready)} ready, {len(names) - len(ready)} pending."
        )
        return 0
    if len(ready) != len(names):
        raise ValueError("one or more selected datasets are not ready for training")

    environment = artifact_environment()
    for name, source in ready:
        relative_directory = Path(os.path.relpath(source, CODE_ROOT))
        command = [
            "bash",
            str(TRAINING_SCRIPT),
            "--python",
            sys.executable,
            "--experiment-dir",
            str(relative_directory),
            "--rpni-algorithm",
            args.rpni_algorithm,
        ]
        if args.methods:
            command.extend(["--methods", args.methods])
        if args.profile_sets:
            command.extend(["--profile-sets", args.profile_sets])
        print(f"[TRAIN] {name} ({args.trace_source})", flush=True)
        subprocess.run(
            command,
            cwd=CODE_ROOT,
            env=environment,
            check=True,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
