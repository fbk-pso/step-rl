#!/usr/bin/env python3
"""Restore the two GitHub-compressed trace CSVs and verify their original hashes."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parent
TRACES = (
    "artifact_data/RL/kitting/training/traces.csv",
    "artifact_data/augmented/t_plant_watering/training/traces.csv",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    checksums = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        checksums[relative] = digest

    for relative in TRACES:
        output = ROOT / relative
        packed = ROOT / (relative + ".gz")
        if sha256(packed) != checksums[relative + ".gz"]:
            raise ValueError(f"Compressed trace checksum mismatch: {packed}")
        if output.exists() and sha256(output) == checksums[relative]:
            print(f"[OK] {relative}")
            continue
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            try:
                with gzip.open(packed, "rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        temporary.write(chunk)
                temporary.flush()
                if sha256(temporary_path) != checksums[relative]:
                    raise ValueError(f"Restored trace checksum mismatch: {relative}")
                temporary_path.replace(output)
            finally:
                temporary_path.unlink(missing_ok=True)
        print(f"[OK] restored {relative}")


if __name__ == "__main__":
    main()
