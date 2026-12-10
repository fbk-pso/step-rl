#!/usr/bin/env python3
"""Generate an artifact RL trace file with the isolated RL Tool environment."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


RL_TOOL_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = RL_TOOL_ROOT.parent
CODE_ROOT = ARTIFACT_ROOT / "code"
EXPERIMENTS_ROOT = ARTIFACT_ROOT / "experiments"
BENCHMARKS = ("majsp", "kitting", "t_plant_watering", "matchcellar")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run RL Tool with an artifact benchmark configuration and save its "
            "database_traces.csv output."
        )
    )
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument(
        "--episodes",
        type=int,
        help="Override max_episodes (useful for a smoke test).",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help=(
            "Replace experiments/RL/<benchmark>/training/traces.csv with the "
            "new trace file after a successful run."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the generator and configuration without running RL.",
    )
    return parser.parse_args()


def first_configuration(raw: dict[str, object]) -> dict[str, object]:
    selected: dict[str, object] = {}
    for section in ("learning_config", "learning_planning_config"):
        values = raw.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"{section} must be a JSON object")
        for key, choices in values.items():
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"{section}.{key} must be a non-empty list")
            selected[key] = choices[0]
    return selected


def load_generator(problems: dict[str, object]):
    package = str(problems["problem_package"])
    class_name = str(problems["problem_class"])
    params = [
        tuple(value) if isinstance(value, list) else value
        for value in problems["problem_params"]  # type: ignore[index]
    ]
    module = importlib.import_module(package)
    return getattr(module, class_name)(*params)


def first_training_fold(problem_count: int, folds: int) -> list[int]:
    identifiers = list(range(problem_count))
    test_count = int(problem_count / folds)
    first_test_fold = random.Random(0).sample(identifiers, test_count)
    return sorted(set(identifiers) - set(first_test_fold))


def build_learning_configuration(
    benchmark: str,
    run_dir: Path,
    episode_override: int | None,
) -> tuple[Path, int]:
    source = (
        EXPERIMENTS_ROOT
        / "RL"
        / benchmark
        / "training"
        / "configurations.json"
    )
    raw = json.loads(source.read_text(encoding="utf-8"))
    problems = raw["problems_config"]
    if not isinstance(problems, dict):
        raise ValueError("problems_config must be a JSON object")

    generator = load_generator(problems)
    problem_count = generator.size()
    if not isinstance(problem_count, int) or problem_count <= 0:
        raise ValueError(f"{benchmark} generator returned invalid size {problem_count!r}")

    folds = int(problems.get("k", 1))
    if bool(problems.get("k-fold_cross-validation", False)):
        training_ids = first_training_fold(problem_count, folds)
    else:
        training_ids = list(range(problem_count))

    run_dir.mkdir(parents=True)
    filter_path = run_dir / "training_set.txt"
    filter_path.write_text(
        "".join(f"{identifier}\n" for identifier in training_ids),
        encoding="utf-8",
    )

    learning = first_configuration(raw)
    learning.update(
        {
            "problem_package": problems["problem_package"],
            "problem_class": problems["problem_class"],
            "problem_params": problems["problem_params"],
            "problem_filter": str(filter_path.resolve()),
            "dump_traces": True,
        }
    )
    if episode_override is not None:
        if episode_override <= 0:
            raise ValueError("--episodes must be positive")
        learning["max_episodes"] = episode_override

    configuration_path = run_dir / "learning.json"
    configuration_path.write_text(
        json.dumps(learning, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return configuration_path, len(training_ids)


def main() -> int:
    args = parse_args()
    expected_environment = RL_TOOL_ROOT / ".venv"
    if Path(sys.prefix).resolve() != expected_environment.resolve():
        raise ValueError(
            "run this script with rl-tool/.venv/bin/python after running "
            "rl-tool/setup_environment.sh"
        )

    sys.path.insert(0, str(CODE_ROOT))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = RL_TOOL_ROOT / "runs" / f"{args.benchmark}-{timestamp}"
    configuration_path, training_count = build_learning_configuration(
        args.benchmark, run_dir, args.episodes
    )
    print(
        f"[READY] {args.benchmark}: {training_count} first-fold training "
        f"instances; configuration {configuration_path.relative_to(ARTIFACT_ROOT)}"
    )
    if args.check:
        shutil.rmtree(run_dir)
        return 0

    (run_dir / "models").mkdir()
    environment = os.environ.copy()
    python_paths = [str(CODE_ROOT), str(RL_TOOL_ROOT)]
    if environment.get("PYTHONPATH"):
        python_paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)
    subprocess.run(
        [
            sys.executable,
            str(RL_TOOL_ROOT / "main.py"),
            "-f",
            str(configuration_path),
            "-o",
            str(run_dir),
            "learn",
        ],
        cwd=RL_TOOL_ROOT,
        env=environment,
        check=True,
    )

    generated = run_dir / "database_traces.csv"
    if not generated.is_file() or generated.stat().st_size == 0:
        raise ValueError(f"RL Tool did not create a non-empty trace file: {generated}")
    print(f"[DONE] generated {generated.relative_to(ARTIFACT_ROOT)}")
    if args.install:
        destination = (
            EXPERIMENTS_ROOT
            / "RL"
            / args.benchmark
            / "training"
            / "traces.csv"
        )
        shutil.copy2(generated, destination)
        print(f"[DONE] installed {destination.relative_to(ARTIFACT_ROOT)}")
    else:
        print("[NOTE] pass --install to make this trace the augmentation input")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
