#!/usr/bin/env python3
from pathlib import Path
import runpy
import sys


REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
TRACE_PREPROCESSING_DIR = SRC_DIR / "trace_preprocessing"
TAMERLITE_DIR = REPO_ROOT / "tamerlite"

for candidate in reversed((SRC_DIR, TRACE_PREPROCESSING_DIR, TAMERLITE_DIR)):
    candidate_text = str(candidate)
    while candidate_text in sys.path:
        sys.path.remove(candidate_text)
    sys.path.insert(0, candidate_text)


if __name__ == "__main__":
    runpy.run_path(str(SRC_DIR / "train_automaton.py"), run_name="__main__")
