#!/usr/bin/env python3
"""Verify the frozen AAAI-27 artifact structure and source integrity."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Iterable


ARTIFACT_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_ROOT = ARTIFACT_ROOT / "experiments"
RL_ROOT = EXPERIMENTS_ROOT / "RL"
AUGMENTED_ROOT = EXPERIMENTS_ROOT / "augmented"
RL_TOOL_ROOT = ARTIFACT_ROOT / "rl-tool"
MANIFEST_PATH = ARTIFACT_ROOT / "ARTIFACT_MANIFEST.json"
DATASETS_PATH = ARTIFACT_ROOT / "datasets.json"
EXPECTED_DATASETS = (
    "majsp",
    "kitting",
    "t_plant_watering",
    "matchcellar",
)
ROOT_FILES = (
    "LICENSE",
    "README.md",
    "ARTIFACT_MANIFEST.json",
    "compose.yaml",
    "datasets.json",
    "environment/build-requirements.lock",
    "environment/requirements.lock",
    "setup_environment.sh",
    "run_refinement.py",
    "run_training.py",
    "run_planning.py",
    "run_analysis.py",
    "test_installation.py",
    "test_dataset_policy.py",
    "test_dataset_build.py",
    "test_experiment_routing.py",
    "verify_artifact.py",
    "slurm/augment.sbatch",
    "slurm/train.sbatch",
    "slurm/plan.sbatch",
    "slurm/analysis.sbatch",
    "code/scripts/trace_pipeline.py",
    "code/build_dataset.py",
    "code/train_automaton.py",
    "code/train_all_automata.sh",
    "code/planning_experiment_worker.py",
    "code/tamerlite/LICENSE",
)
FROZEN_ROOT_FILES = (
    "LICENSE",
    "README.md",
    "compose.yaml",
    "datasets.json",
    "environment/build-requirements.lock",
    "environment/requirements.lock",
    "setup_environment.sh",
    "run_refinement.py",
    "run_training.py",
    "run_planning.py",
    "run_analysis.py",
    "test_installation.py",
    "test_dataset_policy.py",
    "test_dataset_build.py",
    "test_experiment_routing.py",
    "verify_artifact.py",
    "slurm/augment.sbatch",
    "slurm/train.sbatch",
    "slurm/plan.sbatch",
    "slurm/analysis.sbatch",
)
CONTAINER_DEFINITION_FILES = (
    "Dockerfile",
    ".dockerignore",
)
FROZEN_BENCHMARK_FILES = (
    "configurations.json",
    "domain.anml",
    "automata_profiles.json",
)
FORBIDDEN_PATH_FRAGMENTS = (
    "/" + "home/",
    "/" + "Users/",
    "/" + "storage/",
)


def read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.relative_to(ARTIFACT_ROOT)} is not a JSON object")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_files() -> list[Path]:
    return sorted(
        path
        for path in (ARTIFACT_ROOT / "code").rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    )


def tree_digest(paths: Iterable[Path], base: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        relative_path = path.relative_to(base).as_posix()
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def frozen_files() -> list[Path]:
    paths = [ARTIFACT_ROOT / relative_path for relative_path in FROZEN_ROOT_FILES]
    paths.extend(code_files())
    for dataset in EXPECTED_DATASETS:
        for active_root in (RL_ROOT, AUGMENTED_ROOT):
            training = active_root / dataset / "training"
            paths.extend(training / filename for filename in FROZEN_BENCHMARK_FILES)
    return sorted(set(paths))


def rl_tool_files() -> list[Path]:
    excluded_directories = {
        ".cargo",
        ".rustup",
        ".venv",
        "__pycache__",
        "build",
        "runs",
        "target",
    }
    return sorted(
        path
        for path in RL_TOOL_ROOT.rglob("*")
        if path.is_file()
        and not any(part in excluded_directories for part in path.parts)
        and not any(part.endswith(".egg-info") for part in path.parts)
        and path.suffix not in {".pyc", ".pyo"}
    )


def require_file(relative_path: str) -> None:
    path = ARTIFACT_ROOT / relative_path
    if not path.is_file():
        raise ValueError(f"missing required file: {relative_path}")


def require_directory(relative_path: str) -> None:
    path = ARTIFACT_ROOT / relative_path
    if not path.is_dir():
        raise ValueError(f"missing required directory: {relative_path}")


def validate_instance_scope(dataset: str, scope: str, active_root: Path) -> None:
    instances_root = active_root / dataset / scope / "instances_sets"
    if not instances_root.is_dir():
        raise ValueError(
            "missing required directory: "
            f"{instances_root.relative_to(ARTIFACT_ROOT)}"
        )
    set_directories = sorted(instances_root.glob("set_*"))
    if not set_directories:
        raise ValueError(
            f"{instances_root.relative_to(ARTIFACT_ROOT)} has no set_* directories"
        )
    for set_directory in set_directories:
        candidates = (
            set_directory / "planning_testing_set",
            set_directory / "testing_set",
        )
        instance_directory = next(
            (path for path in candidates if path.is_dir()),
            None,
        )
        if instance_directory is None:
            raise ValueError(
                f"{set_directory.relative_to(ARTIFACT_ROOT)} has no "
                "planning_testing_set or testing_set"
            )
        if not any(instance_directory.glob("problem_*.anml")):
            raise ValueError(
                f"{instance_directory.relative_to(ARTIFACT_ROOT)} has no "
                "problem_*.anml instances"
            )


def validate_dataset_layout(
    dataset: str,
    refinement_enabled: bool,
    training_trace_sources: list[str],
) -> tuple[bool, str | None]:
    raw_training = RL_ROOT / dataset / "training"
    training = AUGMENTED_ROOT / dataset / "training"
    for directory in (raw_training, training):
        for filename in FROZEN_BENCHMARK_FILES:
            require_file(str((directory / filename).relative_to(ARTIFACT_ROOT)))

    for scope in ("training", "testing"):
        validate_instance_scope(dataset, scope, AUGMENTED_ROOT)
        if "RL" in training_trace_sources:
            validate_instance_scope(dataset, scope, RL_ROOT)

    profiles = read_json(training / "automata_profiles.json")
    if not isinstance(profiles.get("profile_sets"), dict) or not profiles["profile_sets"]:
        raise ValueError(
            f"{(training / 'automata_profiles.json').relative_to(ARTIFACT_ROOT)} "
            "has no profile sets"
        )

    for filename in (
        "configurations.json",
        "domain.anml",
        "automata_profiles.json",
    ):
        if sha256_file(raw_training / filename) != sha256_file(training / filename):
            raise ValueError(
                f"{dataset}: active RL and augmented {filename} files differ"
            )

    configuration = read_json(raw_training / "configurations.json")
    problems_config = configuration.get("problems_config", {})
    package = str(problems_config.get("problem_package", "")).strip()
    missing_generator = None
    generator_module = None
    if package:
        generator_module = (
            ARTIFACT_ROOT / "code" / Path(*package.split("."))
        ).with_suffix(".py")
    if generator_module is None or not generator_module.is_file():
        missing_generator = package or "<unspecified problem_package>"

    has_trace = not refinement_enabled or (
        (raw_training / "traces.csv").is_file()
        or (raw_training / "traces.csv.gz").is_file()
    )
    return has_trace, missing_generator


def validate_dataset_manifest_paths(datasets_manifest: dict) -> None:
    for dataset, entry in datasets_manifest["datasets"].items():
        expected = {
            "refinement_enabled": True,
            "training_trace_sources": (
                ["augmented"]
                if dataset == "t_plant_watering"
                else ["RL", "augmented"]
            ),
            "configuration": (
                f"experiments/RL/{dataset}/training/configurations.json"
            ),
            "input": f"experiments/RL/{dataset}/training/traces.csv",
            "output": f"experiments/augmented/{dataset}/training",
        }
        if entry != expected:
            raise ValueError(
                f"datasets.json has unexpected paths for {dataset}: {entry!r}"
            )
        if any("_logs" in str(value) for value in entry.values()):
            raise ValueError(f"datasets.json must not reference removed logs: {dataset}")


def validate_no_absolute_path_leaks() -> None:
    candidates = [*frozen_files(), MANIFEST_PATH]
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for fragment in FORBIDDEN_PATH_FRAGMENTS:
            if fragment in text:
                raise ValueError(
                    f"machine-specific path fragment {fragment!r} found in "
                    f"{path.relative_to(ARTIFACT_ROOT)}"
                )


def validate_container_definitions(manifest: dict) -> list[tuple[str, str]]:
    expected_digests = manifest.get("integrity", {}).get(
        "container_definition_sha256",
        {},
    )
    if set(expected_digests) != set(CONTAINER_DEFINITION_FILES):
        raise ValueError(
            "ARTIFACT_MANIFEST.json has unexpected container definition metadata"
        )

    verified = []
    running_in_container = os.environ.get("AAAI27_CONTAINER") == "1"
    for relative_path in CONTAINER_DEFINITION_FILES:
        path = ARTIFACT_ROOT / relative_path
        if not path.is_file():
            if running_in_container:
                continue
            raise ValueError(f"missing required file: {relative_path}")
        actual_digest = sha256_file(path)
        if actual_digest != expected_digests[relative_path]:
            raise ValueError(f"{relative_path} digest mismatch")
        verified.append((relative_path, actual_digest))
    return verified


def main() -> int:
    for relative_path in ROOT_FILES:
        require_file(relative_path)

    manifest = read_json(MANIFEST_PATH)
    datasets_manifest = read_json(DATASETS_PATH)
    manifest_datasets = tuple(manifest.get("datasets", ()))
    configured_datasets = tuple(datasets_manifest.get("datasets", {}).keys())
    if manifest_datasets != EXPECTED_DATASETS:
        raise ValueError("ARTIFACT_MANIFEST.json has an unexpected dataset list")
    if configured_datasets != EXPECTED_DATASETS:
        raise ValueError("datasets.json has an unexpected dataset list")
    validate_dataset_manifest_paths(datasets_manifest)
    pending_inputs = []
    pending_generators = []
    for dataset in EXPECTED_DATASETS:
        entry = datasets_manifest["datasets"][dataset]
        has_trace, missing_generator = validate_dataset_layout(
            dataset,
            bool(entry.get("refinement_enabled", True)),
            list(entry.get("training_trace_sources", ("RL", "augmented"))),
        )
        if not has_trace:
            pending_inputs.append(dataset)
        if missing_generator is not None:
            pending_generators.append((dataset, missing_generator))

    paths = code_files()
    integrity = manifest.get("integrity", {})
    expected_count = integrity.get("code_file_count")
    expected_tree_digest = integrity.get("code_tree_sha256")
    if len(paths) != expected_count:
        raise ValueError(
            f"code file count mismatch: expected {expected_count}, found {len(paths)}"
        )
    actual_tree_digest = tree_digest(paths, ARTIFACT_ROOT / "code")
    if actual_tree_digest != expected_tree_digest:
        raise ValueError(
            "code tree digest mismatch: "
            f"expected {expected_tree_digest}, found {actual_tree_digest}"
        )

    frozen_paths = frozen_files()
    expected_frozen_count = integrity.get("frozen_file_count")
    if len(frozen_paths) != expected_frozen_count:
        raise ValueError(
            "frozen file count mismatch: "
            f"expected {expected_frozen_count}, found {len(frozen_paths)}"
        )
    actual_frozen_digest = tree_digest(frozen_paths, ARTIFACT_ROOT)
    if actual_frozen_digest != integrity.get("frozen_tree_sha256"):
        raise ValueError("frozen artifact tree digest mismatch")

    rl_paths = rl_tool_files()
    if len(rl_paths) != integrity.get("rl_tool_file_count"):
        raise ValueError(
            "RL Tool file count mismatch: "
            f"expected {integrity.get('rl_tool_file_count')}, "
            f"found {len(rl_paths)}"
        )
    actual_rl_tool_digest = tree_digest(rl_paths, RL_TOOL_ROOT)
    if actual_rl_tool_digest != integrity.get("rl_tool_tree_sha256"):
        raise ValueError("RL Tool source tree digest mismatch")
    actual_rl_lock_digest = sha256_file(RL_TOOL_ROOT / "requirements.lock")
    if actual_rl_lock_digest != integrity.get("rl_tool_requirements_lock_sha256"):
        raise ValueError("rl-tool/requirements.lock digest mismatch")

    lock_path = ARTIFACT_ROOT / "environment" / "requirements.lock"
    actual_lock_digest = sha256_file(lock_path)
    if actual_lock_digest != integrity.get("requirements_lock_sha256"):
        raise ValueError("environment/requirements.lock digest mismatch")
    build_lock_path = (
        ARTIFACT_ROOT / "environment" / "build-requirements.lock"
    )
    actual_build_lock_digest = sha256_file(build_lock_path)
    if actual_build_lock_digest != integrity.get(
        "build_requirements_lock_sha256"
    ):
        raise ValueError("environment/build-requirements.lock digest mismatch")

    verified_container_definitions = validate_container_definitions(manifest)
    validate_no_absolute_path_leaks()
    print(
        f"[OK] AAAI27 artifact: {len(paths)} frozen code files, "
        f"{len(EXPECTED_DATASETS)} active dataset layouts"
    )
    print(f"[OK] code tree SHA-256: {actual_tree_digest}")
    print(f"[OK] frozen tree SHA-256: {actual_frozen_digest}")
    print(
        f"[OK] RL Tool source SHA-256: {actual_rl_tool_digest} "
        f"({len(rl_paths)} files)"
    )
    print(f"[OK] RL Tool dependency lock SHA-256: {actual_rl_lock_digest}")
    for relative_path, digest in verified_container_definitions:
        print(f"[OK] {relative_path} SHA-256: {digest}")
    if pending_inputs:
        print(
            "[PENDING] raw RL traces: "
            + ", ".join(
                f"experiments/RL/{dataset}/training/traces.csv"
                for dataset in pending_inputs
            )
        )
    if pending_generators:
        print(
            "[PENDING] generator modules: "
            + ", ".join(
                f"{dataset}={module}"
                for dataset, module in pending_generators
            )
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
