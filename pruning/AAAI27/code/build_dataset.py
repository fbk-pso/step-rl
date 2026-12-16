#!/usr/bin/env python3
"""
End-to-end dataset builder for AAAI27 planning traces.

Combines three previously-separate stages into one pass:
  1. MERGE   : ingest per-problem_id JSON trace files into a globally
               deduplicated set of (trace, is_positive, problem_id) rows.
               Positive wins on conflicts (matches merge_final_datasets_no_memory.py).
  2. PREFIX  : within each problem_id, drop positive traces that are a proper
               action-aligned prefix of another positive trace (matches
               remove_prefix_traces.py).
  3. SAMPLE  : write ALL surviving positives, plus a stratified sample of
               negatives uniform across problem_id (per-problem_id quota =
               N // P, shortest traces first, leftover room filled uniformly
               at random from negatives that didn't make quota; matches
               sample_shortest_negatives.py).

Design:
  * One on-disk SQLite database is the single source of truth. No
    intermediate CSV is written.
  * Ingest uses INSERT ... ON CONFLICT DO UPDATE (single statement per row)
    instead of SELECT+INSERT/UPDATE, avoiding a round-trip per row.
  * n_actions is stored at ingest time so an index on (problem_id, n_actions)
    lets negatives be scanned in per-problem sorted order without a sort.
  * Prefix removal streams positives ordered by problem_id and processes one
    group at a time -> memory bounded by the largest single problem's
    positives, not the whole dataset.
  * Sampling walks all negatives once in (problem_id, n_actions) order:
    the first `quota` in each group are quota-selected shortest, the
    remainder feed a fixed-capacity reservoir sampler (Algorithm R).

Usage:
    python build_dataset.py <input_dir> <output_csv> <n_negatives> [--seed SEED]
"""

import argparse
import csv
import json
import os
import random
import sqlite3
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class ReservoirSampler:
    """Algorithm R: uniform reservoir sample, fixed capacity, O(capacity) memory."""

    __slots__ = ('capacity', 'reservoir', 'seen')

    def __init__(self, capacity: int):
        self.capacity = max(0, capacity)
        self.reservoir = []
        self.seen = 0

    def add(self, item) -> None:
        if self.capacity == 0:
            return
        self.seen += 1
        if len(self.reservoir) < self.capacity:
            self.reservoir.append(item)
        else:
            j = random.randint(1, self.seen)
            if j <= self.capacity:
                self.reservoir[j - 1] = item


def problem_id_from_path(fp: Path) -> str:
    """Extract <problem_id> from a file named 'dataset_<problem_id>.json'."""
    stem = fp.stem
    if not stem.startswith('dataset_'):
        raise SystemExit(
            f"Unexpected filename {fp.name!r}: expected 'dataset_<problem_id>.json'"
        )
    pid = stem[len('dataset_'):]
    if not pid:
        raise SystemExit(f"Empty problem_id in filename {fp.name!r}")
    return pid


def find_prefix_traces(traces):
    """
    Given an iterable of pipe-separated trace strings, return the subset that
    are a proper action-aligned prefix of at least one other trace in the set.
    (Identical semantics to remove_prefix_traces.py.)
    """
    unique = set(traces)
    root = {}
    for tr in unique:
        node = root
        for action in tr.split('|'):
            node = node.setdefault(action, {})
        node['$end'] = tr

    to_remove = set()
    stack = [root]
    while stack:
        node = stack.pop()
        end_trace = node.get('$end')
        has_children = any(k != '$end' for k in node)
        if end_trace is not None and has_children:
            to_remove.add(end_trace)
        for k, child in node.items():
            if k != '$end':
                stack.append(child)
    return to_remove


# ---------------------------------------------------------------------------
# Phase 1: ingest JSON files -> SQLite (global dedup, positive-wins)
# ---------------------------------------------------------------------------

INGEST_UPSERT_SQL = """
INSERT INTO traces (trace_text, problem_id, is_positive, n_actions)
VALUES (?, ?, ?, ?)
ON CONFLICT(trace_text) DO UPDATE SET
    problem_id  = excluded.problem_id,
    is_positive = 1
WHERE excluded.is_positive = 1 AND traces.is_positive = 0
"""

# Batch size for executemany — big enough to amortize Python/SQLite overhead,
# small enough to keep per-transaction memory low.
INGEST_BATCH = 10_000


def phase1_ingest(input_dir: Path, conn: sqlite3.Connection) -> int:
    cursor = conn.cursor()
    cursor.executescript("""
        PRAGMA synchronous = OFF;
        PRAGMA journal_mode = MEMORY;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -200000;  /* ~200 MB page cache */
        DROP TABLE IF EXISTS traces;
        CREATE TABLE traces (
            trace_text  TEXT PRIMARY KEY,
            problem_id  TEXT NOT NULL,
            is_positive INTEGER NOT NULL,
            n_actions   INTEGER NOT NULL
        ) WITHOUT ROWID;
    """)
    conn.commit()

    # Sort by numeric problem_id when possible, else lexicographically.
    def _sort_key(fp: Path):
        pid = problem_id_from_path(fp)
        return (0, int(pid), '') if pid.isdigit() else (1, 0, pid)

    json_files = sorted(input_dir.rglob('dataset_*.json'), key=_sort_key)
    if not json_files:
        raise SystemExit(f"No dataset_*.json files found under {input_dir}")

    total_entries = 0
    for idx, fp in enumerate(json_files):
        try:
            with open(fp, 'r') as f:
                data = json.load(f)
        except json.JSONDecodeError:
            print(f"  WARN: could not parse {fp.name}, skipping", file=sys.stderr)
            continue

        pid = problem_id_from_path(fp)
        batch = []
        append = batch.append
        for entry in data:
            trace, label = entry
            # label True -> negative (is_positive=0), label False -> positive (is_positive=1)
            is_positive = 0 if label else 1
            trace_str = '|'.join(trace)
            n_actions = trace_str.count('|') + 1 if trace_str else 0
            append((trace_str, pid, is_positive, n_actions))
            if len(batch) >= INGEST_BATCH:
                cursor.executemany(INGEST_UPSERT_SQL, batch)
                batch.clear()
        if batch:
            cursor.executemany(INGEST_UPSERT_SQL, batch)
        total_entries += len(data)
        conn.commit()

        if (idx + 1) % 100 == 0 or idx == len(json_files) - 1:
            print(f"  ingested {idx + 1}/{len(json_files)} files "
                  f"({total_entries:,} entries scanned)", file=sys.stderr)

    print("  building index on negatives (problem_id, n_actions)...", file=sys.stderr)
    cursor.execute(
        "CREATE INDEX idx_neg_pid_len ON traces(problem_id, n_actions) "
        "WHERE is_positive = 0"
    )
    cursor.execute(
        "CREATE INDEX idx_pos_pid ON traces(problem_id) "
        "WHERE is_positive = 1"
    )
    conn.commit()

    return total_entries


# ---------------------------------------------------------------------------
# Phase 2: per-problem_id prefix removal on positives
# ---------------------------------------------------------------------------

def phase2_prefix_removal(conn: sqlite3.Connection) -> int:
    """Delete positive rows whose trace is a proper prefix of another positive
    trace within the same problem_id. Returns count of removed rows."""
    cur_read = conn.cursor()
    cur_write = conn.cursor()

    cur_read.execute(
        "SELECT problem_id, trace_text FROM traces "
        "WHERE is_positive = 1 ORDER BY problem_id"
    )

    DELETE_SQL = "DELETE FROM traces WHERE trace_text = ?"
    DELETE_BATCH = 5_000

    current_pid = None
    current_traces = []
    delete_batch = []
    total_removed = 0

    def flush_group():
        nonlocal total_removed
        if not current_traces:
            return
        to_remove = find_prefix_traces(current_traces)
        if to_remove:
            for t in to_remove:
                delete_batch.append((t,))
                if len(delete_batch) >= DELETE_BATCH:
                    cur_write.executemany(DELETE_SQL, delete_batch)
                    delete_batch.clear()
            total_removed += len(to_remove)

    for pid, trace_text in cur_read:
        if pid != current_pid:
            flush_group()
            current_pid = pid
            current_traces = [trace_text]
        else:
            current_traces.append(trace_text)
    flush_group()

    if delete_batch:
        cur_write.executemany(DELETE_SQL, delete_batch)
    conn.commit()

    return total_removed


# ---------------------------------------------------------------------------
# Phase 3: write final CSV (all positives + stratified shortest negatives)
# ---------------------------------------------------------------------------

def phase3_write_output(conn: sqlite3.Connection, output_csv: Path,
                        n: int, seed) -> None:
    if seed is not None:
        random.seed(seed)

    cursor = conn.cursor()

    # Per-problem negative counts and total count of positives (for reporting).
    cursor.execute(
        "SELECT problem_id, COUNT(*) FROM traces "
        "WHERE is_positive = 0 GROUP BY problem_id"
    )
    neg_counts = dict(cursor.fetchall())
    P = len(neg_counts)
    quota = n // P if P > 0 else 0
    guaranteed = sum(min(quota, c) for c in neg_counts.values())
    leftover_room = max(0, n - guaranteed)

    cursor.execute("SELECT COUNT(*) FROM traces WHERE is_positive = 1")
    n_positives_total = cursor.fetchone()[0]

    print(f"  positives surviving prefix removal:  {n_positives_total:,}", file=sys.stderr)
    print(f"  distinct problem_ids with negatives: {P:,}", file=sys.stderr)
    print(f"  per-problem_id quota:                {quota:,}", file=sys.stderr)
    print(f"  guaranteed selected (quota):         {guaranteed:,}", file=sys.stderr)
    print(f"  leftover room (random fill):         {leftover_room:,}", file=sys.stderr)

    reservoir = ReservoirSampler(leftover_room)

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    n_pos_written = 0
    n_quota_written = 0

    with open(output_csv, 'w', newline='') as f_out:
        writer = csv.writer(f_out)
        writer.writerow(['problem_id', 'solved', 'trace'])

        # --- All positives ---
        cursor.execute(
            "SELECT problem_id, trace_text FROM traces WHERE is_positive = 1"
        )
        for pid, trace_text in cursor:
            writer.writerow([pid, 'True', trace_text])
            n_pos_written += 1
            if n_pos_written % 100_000 == 0:
                print(f"  positives written: {n_pos_written:,}", file=sys.stderr)

        # --- Negatives: single ordered scan, per-group counter ---
        # Index idx_neg_pid_len lets SQLite walk this in order without a sort.
        cursor.execute(
            "SELECT problem_id, trace_text FROM traces "
            "WHERE is_positive = 0 ORDER BY problem_id, n_actions"
        )
        current_pid = None
        picked_in_group = 0
        row_ct = 0
        for pid, trace_text in cursor:
            row_ct += 1
            if pid != current_pid:
                current_pid = pid
                picked_in_group = 0
            if picked_in_group < quota:
                writer.writerow([pid, 'False', trace_text])
                picked_in_group += 1
                n_quota_written += 1
            else:
                reservoir.add((pid, trace_text))
            if row_ct % 1_000_000 == 0:
                print(f"  negatives scanned: {row_ct:,} "
                      f"(quota-selected: {n_quota_written:,})", file=sys.stderr)

        # --- Leftover random fill ---
        for pid, trace_text in reservoir.reservoir:
            writer.writerow([pid, 'False', trace_text])

    n_leftover = len(reservoir.reservoir)
    total_out = n_pos_written + n_quota_written + n_leftover
    print(f"Positives written:              {n_pos_written:,}")
    print(f"Negatives from quota:           {n_quota_written:,}")
    print(f"Negatives from random leftover: {n_leftover:,}")
    print(f"Total negatives written:        {n_quota_written + n_leftover:,} "
          f"(target was {n:,})")
    print(f"Total rows written:             {total_out:,}")
    print(f"Output CSV: {output_csv}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('input_dir', help='Directory containing per-problem JSON trace files')
    p.add_argument('output_csv', help='Final output CSV path')
    p.add_argument('n', type=int, help='Total number of negative traces to sample')
    p.add_argument('--seed', type=int, default=None,
                   help='Random seed for the leftover-fill reservoir sampler')
    p.add_argument('--db-path', default=None,
                   help='Path for temporary SQLite database '
                        '(default: <output_csv>.tmp_db)')
    p.add_argument('--keep-db', action='store_true',
                   help='Do not delete the temporary SQLite database after finishing')
    args = p.parse_args()

    input_dir = Path(args.input_dir)
    output_csv = Path(args.output_csv)

    if not input_dir.is_dir():
        raise SystemExit(f"Not a directory: {input_dir}")

    db_path = Path(args.db_path) if args.db_path else output_csv.with_suffix('.tmp_db')
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        print("Phase 1/3: ingesting JSON files -> SQLite (global dedup, positive-wins)",
              file=sys.stderr)
        phase1_ingest(input_dir, conn)

        print("Phase 2/3: removing positive prefix traces per problem_id",
              file=sys.stderr)
        n_prefix_removed = phase2_prefix_removal(conn)
        print(f"  removed {n_prefix_removed:,} positive prefix traces", file=sys.stderr)

        print("Phase 3/3: writing final CSV (positives + stratified shortest negatives)",
              file=sys.stderr)
        phase3_write_output(conn, output_csv, args.n, args.seed)
    finally:
        conn.close()
        if not args.keep_db and db_path.exists():
            db_path.unlink()


if __name__ == '__main__':
    main()
