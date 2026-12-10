#!/usr/bin/env python3
"""Verify the t_plant_watering augmentation and RL experiment policy."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CODE_ROOT = ROOT / "code"
for path in (CODE_ROOT / "tamerlite", CODE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from trace_preprocessing.true_shortest_bad_traces import _find_initial_deviations


class _FakeAction:
    idx = 0


class _UnreplayableSearchSpace:
    def __init__(self) -> None:
        self.state = object()

    def initial_state(self):
        return self.state

    def get_successor_state(self, state, action):
        return None


class _UnreplayableEncoder:
    def __init__(self) -> None:
        self._search_space = _UnreplayableSearchSpace()
        self._action_by_name = {"invalid-action": _FakeAction()}
CASES = (
    (
        "RL refinement",
        [
            sys.executable,
            str(ROOT / "run_refinement.py"),
            "t_plant_watering",
            "--check",
        ],
        0,
        "[READY] t_plant_watering:",
    ),
    (
        "RL automata training",
        [
            sys.executable,
            str(ROOT / "run_training.py"),
            "t_plant_watering",
            "--trace-source",
            "RL",
            "--check",
        ],
        2,
        "RL training is disabled for t_plant_watering",
    ),
    (
        "RL automata planning",
        [
            sys.executable,
            str(ROOT / "run_planning.py"),
            "t_plant_watering",
            "--automata-source",
            "RL",
            "--method",
            "baseline",
            "--check",
        ],
        2,
        "RL experiments are disabled for t_plant_watering",
    ),
    (
        "mixed-source planning",
        [
            sys.executable,
            str(ROOT / "run_planning.py"),
            "t_plant_watering",
            "--automata-source",
            "RL",
            "--automata-source",
            "augmented",
            "--method",
            "baseline",
            "--limit",
            "1",
            "--check",
        ],
        2,
        "select exactly one --automata-source",
    ),
)


def main() -> int:
    output = StringIO()
    with redirect_stdout(output):
        deviations = list(
            _find_initial_deviations(
                _UnreplayableEncoder(),
                {("invalid-action", "finish")},
                set(),
            )
        )
    if deviations or "[WARN] Skipping an unreplayable positive trace" not in output.getvalue():
        raise RuntimeError(
            "unreplayable positive traces must be skipped with a warning"
        )
    print("[OK] unreplayable temporal positive traces are skipped safely")

    for label, command, expected_status, expected_text in CASES:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if (
            completed.returncode != expected_status
            or expected_text not in completed.stdout
        ):
            print(completed.stdout, end="")
            print(
                f"[FAIL] {label}: expected exit {expected_status} containing "
                f"{expected_text!r}, "
                f"found exit {completed.returncode}"
            )
            return 1
        print(f"[OK] {label} follows the t_plant_watering policy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
