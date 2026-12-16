#!/usr/bin/env python3
"""Run the non-writing AAAI27 installation and input readiness tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ARTIFACT_ROOT = Path(__file__).resolve().parent

TESTS = (
    (
        "Python dependency consistency",
        [sys.executable, "-m", "pip", "check"],
        False,
    ),
    (
        "artifact integrity",
        [sys.executable, str(ARTIFACT_ROOT / "verify_artifact.py")],
        False,
    ),
    (
        "four RL augmentation inputs and benchmark generators",
        [sys.executable, str(ARTIFACT_ROOT / "run_refinement.py"), "--check"],
        True,
    ),
    (
        "three supported RL automata-training inputs",
        [
            sys.executable,
            str(ARTIFACT_ROOT / "run_training.py"),
            "--trace-source",
            "RL",
            "--check",
        ],
        True,
    ),
    (
        "augmented trace and automata-training inputs",
        [
            sys.executable,
            str(ARTIFACT_ROOT / "run_training.py"),
            "--trace-source",
            "augmented",
            "--check",
        ],
        True,
    ),
    (
        "planning instances and baseline discovery",
        [
            sys.executable,
            str(ARTIFACT_ROOT / "run_planning.py"),
            "--check",
            "--method",
            "baseline",
            "--heuristic",
            "hadd",
            "--limit",
            "1",
        ],
        True,
    ),
    (
        "analysis entry point and imports",
        [sys.executable, str(ARTIFACT_ROOT / "run_analysis.py"), "--help"],
        False,
    ),
    (
        "t_plant_watering augmentation and RL experiment policy",
        [sys.executable, str(ARTIFACT_ROOT / "test_dataset_policy.py")],
        False,
    ),
    (
        "separate RL and augmented experiment routing",
        [sys.executable, str(ARTIFACT_ROOT / "test_experiment_routing.py")],
        False,
    ),
    (
        "post-refinement dataset construction",
        [sys.executable, str(ARTIFACT_ROOT / "test_dataset_build.py")],
        False,
    ),
    (
        "Slurm batch-script syntax",
        [
            "bash",
            "-n",
            str(ARTIFACT_ROOT / "slurm" / "augment.sbatch"),
            str(ARTIFACT_ROOT / "slurm" / "train.sbatch"),
            str(ARTIFACT_ROOT / "slurm" / "plan.sbatch"),
            str(ARTIFACT_ROOT / "slurm" / "analysis.sbatch"),
        ],
        False,
    ),
)


def main() -> int:
    failures: list[str] = []
    total = len(TESTS)
    for index, (label, command, reject_pending) in enumerate(TESTS, start=1):
        print(f"\n[TEST {index}/{total}] {label}", flush=True)
        completed = subprocess.run(
            command,
            cwd=ARTIFACT_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        output = completed.stdout.rstrip()
        if output:
            print(output)
        failed = completed.returncode != 0 or (
            reject_pending and "[PENDING]" in completed.stdout
        )
        if failed:
            reason = f"exit status {completed.returncode}"
            if reject_pending and "[PENDING]" in completed.stdout:
                reason += "; one or more required inputs are pending"
            failures.append(f"{label}: {reason}")
            print(f"[FAIL] {label}: {reason}")
        else:
            print(f"[PASS] {label}")

    print("\n=== AAAI27 installation test summary ===")
    if failures:
        print(f"FAILED: {len(failures)} of {total} tests failed")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(f"PASSED: all {total} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
