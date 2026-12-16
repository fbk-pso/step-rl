#!/usr/bin/env python3
"""Smoke-test the reproducible post-refinement dataset build."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import run_refinement


ROOT = Path(__file__).resolve().parent
BUILDER = ROOT / "code" / "build_dataset.py"


def main() -> int:
    expected_tmp = ROOT / "experiments" / "augmented" / "tmp"
    if run_refinement.TMP_ROOT != expected_tmp:
        raise RuntimeError(
            f"refinement workspace must be {expected_tmp}, found "
            f"{run_refinement.TMP_ROOT}"
        )
    if run_refinement.NEGATIVE_SAMPLE_COUNT != 150_000:
        raise RuntimeError("refinement must request 150,000 sampled negatives")
    if run_refinement.DATASET_SEED != 42:
        raise RuntimeError("refinement dataset seed must be 42")

    with tempfile.TemporaryDirectory(prefix="aaai27-dataset-build-") as tmp:
        temporary_root = Path(tmp)
        inputs = temporary_root / "refined_datasets"
        inputs.mkdir()
        (inputs / "dataset_0.json").write_text(
            json.dumps(
                [
                    [["move(a,b)"], False],
                    [["move(a,b)", "pick(b)"], False],
                    [["wait(a)"], True],
                    [["drop(a)"], True],
                ]
            ),
            encoding="utf-8",
        )
        (inputs / "dataset_1.json").write_text(
            json.dumps(
                [
                    [["open(c)"], False],
                    [["close(c)"], True],
                    [["inspect(c)"], True],
                ]
            ),
            encoding="utf-8",
        )
        output = temporary_root / "traces.csv"
        completed = subprocess.run(
            [
                sys.executable,
                str(BUILDER),
                str(inputs),
                str(output),
                "3",
                "--seed",
                "42",
                "--db-path",
                str(temporary_root / "build_dataset.tmp_db"),
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if completed.returncode != 0:
            print(completed.stdout, end="")
            raise RuntimeError(
                f"build_dataset.py exited with status {completed.returncode}"
            )

        with output.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if list(rows[0]) != ["problem_id", "solved", "trace"]:
            raise RuntimeError("built trace CSV has an unexpected header")
        positives = [row for row in rows if row["solved"] == "True"]
        negatives = [row for row in rows if row["solved"] == "False"]
        if len(positives) != 2:
            raise RuntimeError(
                "positive-prefix removal did not retain the expected 2 positives"
            )
        if len(negatives) != 3:
            raise RuntimeError("dataset build did not sample 3 negatives")
        if (temporary_root / "build_dataset.tmp_db").exists():
            raise RuntimeError("temporary SQLite database was not removed")

    print(
        "[OK] refinement intermediates use experiments/augmented/tmp; "
        "the builder retains positives, samples seeded negatives, and removes its DB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
