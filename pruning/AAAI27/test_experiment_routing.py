#!/usr/bin/env python3
"""Verify that RL and augmented experiment paths never cross roots."""

from __future__ import annotations

from pathlib import Path
import tempfile

import run_analysis
import run_planning
import run_training


ROOT = Path(__file__).resolve().parent


def require_under(paths: tuple[Path, ...], expected_root: Path) -> None:
    for path in paths:
        if not path.resolve().is_relative_to(expected_root.resolve()):
            raise RuntimeError(f"{path} is outside {expected_root}")


def main() -> int:
    for source in ("RL", "augmented"):
        source_root = ROOT / "experiments" / source
        training = run_training.source_training_dir("majsp", source)
        require_under((training,), source_root)

        planning_paths = run_planning.result_paths(
            "majsp", "testing", "routing-test", source
        )
        require_under(planning_paths, source_root)

        analysis_paths = run_analysis.result_paths(
            "majsp", "testing", "routing-test", source
        )
        require_under(analysis_paths, source_root)

        instances = run_planning.discover_instances("majsp", "testing", source)
        if not instances:
            raise RuntimeError(f"no {source} testing instances discovered")
        require_under(tuple(record[2] for record in instances), source_root)
        print(f"[OK] {source} training, planning, and analysis stay under {source_root}")

    if "training_rl" in (ROOT / "run_training.py").read_text(encoding="utf-8"):
        raise RuntimeError("obsolete training_rl staging path is still present")

    with tempfile.TemporaryDirectory(prefix="aaai27-analysis-output-") as tmp:
        temporary_root = Path(tmp)
        original_experiments_root = run_analysis.EXPERIMENTS_ROOT
        try:
            run_analysis.EXPERIMENTS_ROOT = temporary_root / "experiments"
            if not run_analysis.result_set_is_absent(
                "majsp", "testing", "partial", "augmented"
            ):
                raise RuntimeError("an absent result set was reported as available")
            jsonl, _ = run_analysis.result_paths(
                "majsp", "testing", "partial", "augmented"
            )
            jsonl.parent.mkdir(parents=True)
            jsonl.write_text("{}\n", encoding="utf-8")
            if run_analysis.result_set_is_absent(
                "majsp", "testing", "partial", "augmented"
            ):
                raise RuntimeError("an incomplete result set was silently skipped")
        finally:
            run_analysis.EXPERIMENTS_ROOT = original_experiments_root
        print("[OK] analysis skips absent result sets but detects incomplete ones")

        tables = temporary_root / "tables"
        tables.mkdir()
        run_analysis.artifact_outputs.write_planning_tables(
            [
                {
                    "dataset": "majsp",
                    "split": "testing",
                    "instances": 1,
                    "tamerlite_solved": 1,
                    "monolithic_solved": 1,
                    "decomposed_solved": 1,
                    "decomposed_method": "multi:robot",
                }
            ],
            tables,
        )
        run_analysis.artifact_outputs.write_automata_tables(
            [
                {
                    "dataset": "majsp",
                    "method": "single_abstract",
                    "profiles": "monolithic",
                    "positive_examples": 1,
                    "negative_examples": 1,
                    "pta_states": 1,
                    "states": 1,
                    "transitions": 1,
                    "training_seconds": 0.1,
                }
            ],
            tables,
        )
        table_files = sorted(path.name for path in tables.iterdir())
        if table_files != ["automata_learning_table.pdf", "planning_table.pdf"]:
            raise RuntimeError(f"tables must be PDF-only, found {table_files}")

        staged = temporary_root / "staged"
        (staged / "cactus").mkdir(parents=True)
        (staged / "scatter").mkdir()
        (staged / "planning_table.pdf").write_bytes(b"planning")
        (staged / "automata_learning_table.pdf").write_bytes(b"automata")
        (staged / "cactus" / "majsp__hadd.pdf").write_bytes(b"cactus")
        (staged / "cactus" / "majsp__hadd.svg").write_text("svg")
        (staged / "scatter" / "majsp__time.pdf").write_bytes(b"scatter")
        combined = temporary_root / "combined"
        combined.mkdir()
        copied = run_analysis._copy_combined_pdfs(staged, combined, "RL")
        expected = {
            "without_augmentation__planning_table.pdf",
            "without_augmentation__automata_learning_table.pdf",
            "without_augmentation__cactus__majsp__hadd.pdf",
            "without_augmentation__scatter__majsp__time.pdf",
        }
        if set(copied) != expected:
            raise RuntimeError(f"unexpected combined PDF names: {copied}")
        if {path.name for path in combined.iterdir()} != expected:
            raise RuntimeError("combined outputs are not flat or PDF-only")
        print("[OK] combined analysis outputs are flat and tables are PDF-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
