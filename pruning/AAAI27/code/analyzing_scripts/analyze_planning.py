#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import re
import tarfile
import xml.etree.ElementTree as ET
from math import ceil, floor, log10
from pathlib import Path


def _short_variant_label(kind: str, variant_name: str) -> str:
    aliases = {
        "single_plain": "plain",
        "single_split": "split",
        "single_abstract": "abstract",
        "multi_plain": "plain",
        "multi-unary": "abstract-unary_types",
        "multi-unary-goals": "abstract-unary_types-goals",
        "multi-unary-goals-init": "abstract-unary_types-goals-init",
        "multi-unary-compact-goals-init": "abstract-unary_types-goals-init-compact",
        "multi-unary-compact-no-neg-goals-init": "abstract-unary_types-goals-init-compact-no-neg",
        "multi-unary-int": "abstract-unary_types-int",
        "multi-unary-goals-int": "abstract-unary_types-goals-int",
        "multi-unary-goals-init-int": "abstract-unary_types-goals-init-int",
        "multi-unary-compact-goals-init-int": "abstract-unary_types-goals-init-compact-int",
        "multi-unary-compact-no-neg-goals-init-int": "abstract-unary_types-goals-init-compact-no-neg-int",
        "multi-unary-const-actions": "abstract-unary_types-const-actions",
        "multi-unary-int-const-actions": "abstract-unary_types-int-const-actions",
        "multi-action": "abstract-action_signatures",
        "multi-action-goals": "abstract-action_signatures-goals",
        "multi-action-goals-init": "abstract-action_signatures-goals-init",
        "multi-action-compact-goals-init": "abstract-action_signatures-goals-init-compact",
        "multi-action-compact-no-neg-goals-init": "abstract-action_signatures-goals-init-compact-no-neg",
        "multi-action-int": "abstract-action_signatures-int",
        "multi-action-goals-int": "abstract-action_signatures-goals-int",
        "multi-action-goals-init-int": "abstract-action_signatures-goals-init-int",
        "multi-action-compact-goals-init-int": "abstract-action_signatures-goals-init-compact-int",
        "multi-action-compact-no-neg-goals-init-int": "abstract-action_signatures-goals-init-compact-no-neg-int",
        "multi-repeated": "abstract-repeated_type_cores_with_unary_types",
        "multi-repeated-goals": "abstract-repeated_type_cores_with_unary_types-goals",
        "multi-repeated-goals-init": "abstract-repeated_type_cores_with_unary_types-goals-init",
        "multi-repeated-compact-goals-init": "abstract-repeated_type_cores_with_unary_types-goals-init-compact",
        "multi-repeated-compact-no-neg-goals-init": "abstract-repeated_type_cores_with_unary_types-goals-init-compact-no-neg",
        "multi-repeated-int": "abstract-repeated_type_cores_with_unary_types-int",
        "multi-repeated-goals-int": "abstract-repeated_type_cores_with_unary_types-goals-int",
        "multi-repeated-goals-init-int": "abstract-repeated_type_cores_with_unary_types-goals-init-int",
        "multi-repeated-compact-goals-init-int": "abstract-repeated_type_cores_with_unary_types-goals-init-compact-int",
        "multi-repeated-compact-no-neg-goals-init-int": "abstract-repeated_type_cores_with_unary_types-goals-init-compact-no-neg-int",
    }
    if variant_name in aliases:
        return aliases[variant_name]
    prefixes = [f"{kind}_"]
    if kind == "single":
        prefixes.append("single_dfa_")
    if kind == "multi":
        prefixes.append("multi_dfa_")
        prefixes.append("multi-")
    for prefix in prefixes:
        if variant_name.startswith(prefix):
            return variant_name[len(prefix):]
    return variant_name


def _is_multi_variant_name(variant_name: str) -> bool:
    return (
        variant_name.startswith("multi_")
        or variant_name.startswith("multi_dfa_")
        or variant_name.startswith("multi-")
    )


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input-dir", type=Path, required=True)
    parser.add_argument("-d", "--results-dir", default="planning_res")
    parser.add_argument(
        "--skip-scatter-plots",
        action="store_true",
        help=(
            "Analyze this workload without retaining workload-local scatter plots. "
            "Use this in benchmark pipelines that finish with --combine-scopes."
        ),
    )
    parser.add_argument(
        "--combine-scopes",
        action="store_true",
        help=(
            "Treat --input-dir as a benchmark directory, combine analyzed training "
            "and testing planning_results.jsonl files, and write one scatter set "
            "under <benchmark>/scatter."
        ),
    )
    return parser


def _method_group_key(value: str) -> str:
    """Match the unambiguous method suffix used in planning group names."""
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", value.replace(":", "_"))
    return re.sub(r"_+", "_", sanitized).strip("_")


def _legacy_method_group_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", value.replace(":", "_"))


def _normalized_method_lookup(methods: list[dict[str, object]]) -> dict[str, dict[str, str]]:
    def add_alias(lookup: dict[str, dict[str, str]], alias: str, method_info: dict[str, str]) -> None:
        lookup.setdefault(_method_group_key(alias), method_info)
        # Continue recognizing tarballs generated before hyphens were
        # preserved in planning group names.
        lookup.setdefault(_legacy_method_group_key(alias), method_info)

    def add_multi_profile_aliases(
        lookup: dict[str, dict[str, str]], method: dict[str, object], method_info: dict[str, str]
    ) -> None:
        root_value = method.get("automata_root")
        if not root_value:
            return
        root = Path(str(root_value))
        if not root.is_dir():
            return
        for profile_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            profile_name = profile_dir.name
            add_alias(lookup, f"{method['name']}__{profile_name}", method_info)
            add_alias(lookup, f"single:{method['name']}__{profile_name}", method_info)
            flattened_name = f"{method['name']}_{profile_name}".replace("__", "_")
            add_alias(lookup, flattened_name, method_info)
            add_alias(lookup, f"single_{flattened_name}", method_info)

    lookup = {
        "baseline": {
            "label": "baseline",
            "kind": "baseline",
        }
    }
    for method in methods:
        normalized_key = _method_group_key(str(method["label"]))
        method_info = {
            "label": str(method["label"]),
            "kind": str(method["kind"]),
        }
        lookup[normalized_key] = method_info
        lookup.setdefault(
            _legacy_method_group_key(str(method["label"])),
            method_info,
        )
        method_name = str(method.get("name", ""))
        if str(method.get("kind")) == "multi_dfa" and _is_multi_variant_name(method_name):
            add_alias(lookup, f"single:{method_name}", method_info)
            flattened_name = method_name.replace("__", "_")
            add_alias(lookup, flattened_name, method_info)
            add_alias(lookup, f"single_{flattened_name}", method_info)
            add_multi_profile_aliases(lookup, method, method_info)
    return lookup


def _build_method_aliases(methods: list[dict[str, object]]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for method in methods:
        label = str(method["label"])
        name = str(method.get("name", ""))
        kind = str(method.get("kind", ""))
        if kind == "multi_dfa" and _is_multi_variant_name(name):
            aliases[f"single:{name}"] = label
            root_value = method.get("automata_root")
            if root_value:
                root = Path(str(root_value))
                if root.is_dir():
                    for profile_dir in sorted(path for path in root.iterdir() if path.is_dir()):
                        profile_name = profile_dir.name
                        aliases[f"single:{name}__{profile_name}"] = label
                        aliases[f"multi:{_short_variant_label('multi', name)}__{profile_name}"] = label
    return aliases


def _discover_local_methods(experiment_dir: Path) -> list[dict[str, object]]:
    automata_dir = experiment_dir / "automata"
    discovered: list[dict[str, object]] = []

    def infer_kind_from_variant(variant_name: str) -> str:
        if _is_multi_variant_name(variant_name):
            return "multi_dfa"
        return "single_dfa"

    for variant_dir in sorted(path for path in automata_dir.iterdir() if path.is_dir()):
        variant_name = str(variant_dir.relative_to(automata_dir)).replace("/", "__") or variant_dir.name
        method_kind = infer_kind_from_variant(variant_name)

        if method_kind == "multi_dfa":
            summary_path = variant_dir / "summary.json"
            if summary_path.exists():
                discovered.append(
                    {
                        "kind": "multi_dfa",
                        "label": f"multi:{_short_variant_label('multi', variant_name)}",
                        "name": variant_name,
                        "summary_path": str(summary_path),
                    }
                )
                continue

            if any(variant_dir.rglob("automaton.dot")):
                discovered.append(
                    {
                        "kind": "multi_dfa",
                        "label": f"multi:{_short_variant_label('multi', variant_name)}",
                        "name": variant_name,
                        "automata_root": str(variant_dir),
                    }
                )
            continue

        dot_path = variant_dir / "automaton.dot"
        if dot_path.exists():
            discovered.append(
                {
                    "kind": "single_dfa",
                    "label": f"single:{_short_variant_label('single', variant_name)}",
                    "name": variant_name,
                    "dot_path": str(dot_path),
                }
            )
    return discovered


def _label_from_training_method_name(method_name: str) -> tuple[str, str]:
    if method_name.startswith("single_"):
        return "single_dfa", f"single:{_short_variant_label('single', method_name)}"
    if _is_multi_variant_name(method_name):
        return "multi_dfa", f"multi:{_short_variant_label('multi', method_name)}"
    raise ValueError(f"Unsupported training method name: {method_name}")


def _merge_methods_with_training_manifest(
    methods: list[dict[str, object]], experiment_dir: Path
) -> list[dict[str, object]]:
    manifest_path = experiment_dir / "automata" / "training_manifest.json"
    if not manifest_path.exists():
        return methods
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_methods = [str(entry) for entry in payload.get("selected_methods") or payload.get("methods") or ()]
    merged = {str(method["label"]): dict(method) for method in methods}
    for method_name in expected_methods:
        try:
            kind, label = _label_from_training_method_name(method_name)
        except ValueError:
            continue
        merged.setdefault(
            label,
            {
                "name": method_name,
                "kind": kind,
                "label": label,
            },
        )
    return sorted(merged.values(), key=lambda item: str(item["label"]))


def _merge_methods_with_local_discovery(
    methods: list[dict[str, object]], experiment_dir: Path
) -> list[dict[str, object]]:
    merged: dict[str, dict[str, object]] = {str(method["label"]): dict(method) for method in methods}
    by_name: dict[str, str] = {}
    for label, method in merged.items():
        method_name = method.get("name")
        if method_name:
            by_name[str(method_name)] = label
    for method in _discover_local_methods(experiment_dir):
        method_name = str(method.get("name", ""))
        if str(method.get("kind")) == "multi_dfa" and method_name:
            stale_labels = [
                label
                for label, current in merged.items()
                if str(current.get("name", "")).startswith(f"{method_name}__")
                or label.startswith(f"single:{method_name}__")
                or label.startswith(f"multi:{_short_variant_label('multi', method_name)}__")
            ]
            for stale_label in stale_labels:
                merged.pop(stale_label, None)
        existing_label = by_name.get(method_name) if method_name else None
        if existing_label is not None and existing_label != str(method["label"]):
            merged.pop(existing_label, None)
        merged[str(method["label"])] = method
        if method_name:
            by_name[method_name] = str(method["label"])
    return sorted(merged.values(), key=lambda item: str(item["label"]))


def _validate_record_method(
    record: dict[str, object],
    allowed_methods: set[str],
    tarball_path: Path,
    member_name: str,
    method_aliases: dict[str, str] | None = None,
) -> dict[str, object]:
    normalized = dict(record)
    method = str(normalized.get("method"))
    if method_aliases and method in method_aliases:
        normalized["method"] = method_aliases[method]
        method = str(normalized["method"])
    if method not in allowed_methods:
        raise ValueError(
            f"Unsupported method label '{method}' in {tarball_path.name}:{member_name}. "
            f"Only short labels are supported: {', '.join(sorted(allowed_methods))}."
        )
    if "kind" in normalized and normalized["kind"] is not None:
        normalized["kind"] = str(normalized["kind"])
    return normalized


def _parse_tarball_group_name(tarball_path: Path) -> str:
    name = tarball_path.name
    if name.endswith(".tar.bz2"):
        return name[: -len(".tar.bz2")]
    return tarball_path.stem


def _normalize_workload_scope(group_name: str) -> str | None:
    normalized = group_name.lower()
    for heuristic in ("hff", "hadd", "blind"):
        marker = f"_{heuristic}_"
        if marker in normalized:
            normalized = normalized.split(marker, 1)[0]
            break
    normalized = re.sub(r"(?:__|_)set(?:__|_)\d+$", "", normalized)

    # Classic benchmarks divide their testing instances into workload
    # directories such as testing_workloads/easy.  Their tarball prefixes are
    # flattened to names such as "testing_workloads_easy_..."; preserve the
    # difficulty instead of collapsing all three workloads into "testing".
    for difficulty in ("easy", "old_easy", "new_easy", "medium", "hard"):
        for prefix in (
            f"testing_workloads_{difficulty}",
            f"testing_workloads__{difficulty}",
            f"testing_{difficulty}",
            f"testing__{difficulty}",
            difficulty,
        ):
            if normalized == prefix or normalized.startswith(f"{prefix}_"):
                return f"testing__{difficulty}"

    if normalized == "training" or normalized.startswith("training_"):
        return normalized
    if normalized == "testing" or normalized.startswith("testing_"):
        return normalized
    return None


def _summary_scope_label(workload_scope: str | None, heuristic: str) -> str:
    if workload_scope:
        return f"{workload_scope}__{heuristic}"
    return heuristic


def _workload_scope_from_experiment_dir(experiment_dir: Path) -> str | None:
    """Return the workload folder represented by an analysis directory."""
    folder_name = experiment_dir.name.lower()
    if folder_name == "training" or folder_name == "testing":
        return folder_name
    if folder_name.startswith(("training_", "testing_")):
        return folder_name
    if experiment_dir.parent.name.lower() == "testing_workloads":
        return f"testing__{folder_name}"
    return None


def _extract_group_context(group_name: str) -> tuple[str | None, str | None, str | None]:
    heuristic = None
    method_suffix = None
    for candidate in ("hff", "hadd", "blind"):
        marker = f"_{candidate}_"
        if marker in group_name:
            heuristic = candidate
            method_suffix = group_name.split(marker, 1)[1]
            break
    return _normalize_workload_scope(group_name), heuristic, method_suffix


def _parse_real_time(stats_text: str) -> float:
    for pattern in (r"^real:\s*([0-9]+(?:\.[0-9]+)?)\s*$", r"wall-clock time\s+([0-9]+(?:\.[0-9]+)?)"):
        match = re.search(pattern, stats_text, flags=re.MULTILINE)
        if match:
            return float(match.group(1))
    return 0.0


def _payload_indicates_timeout(payload: dict[str, str]) -> bool:
    combined_text = "\n".join(payload.values()).lower()
    explicit_timeout_patterns = (
        r"\btimeout\b",
        r"\btimed out\b",
        r"\bout of time\b",
        r"\btime limit\b",
        r"\bwall-clock limit\b",
        r"\bexit[_ ]?code\s*[:=]\s*124\b",
        r"\bexitcode\s*:\s*124\b",
        r"\bretval\s+-9\b",
        r"\bkeyboardinterrupt\b",
        r"\bsigint\b",
    )
    if any(re.search(pattern, combined_text) for pattern in explicit_timeout_patterns):
        return True

    failure_patterns = (
        r"\btraceback\b",
        r"\bmemoryerror\b",
        r"\bout of memory\b",
        r"\boom[-_ ]?kill",
        r"\bpanicked at\b",
        r"\bsegmentation fault\b",
        r"\bexception\b",
        r"\berror:",
    )
    has_failure = any(re.search(pattern, combined_text) for pattern in failure_patterns)
    planner_started = (
        "we cannot establish whether tamerlite can solve this problem" in combined_text
        or "you are using the following planning engine" in combined_text
    )
    # The worker catches ordinary planner exceptions and emits a JSON record. If
    # planning started but neither a record nor an error was written, the outer
    # benchtools/Slurm wall-clock limit interrupted the process before cleanup.
    return planner_started and not has_failure


def _record_outcome(record: dict[str, object]) -> str:
    if bool(record.get("solved")):
        return "solved"
    if str(record.get("status", "")).lower().startswith("timeout"):
        return "timeout"
    raw_status = str(record.get("raw_status", "")).upper()
    status = str(record.get("status", "")).lower()
    if "UNSOLVABLE" in raw_status or status.startswith("unsolvable"):
        return "unsolvable"
    return "unknown"


def _resolve_training_stats_path(method: dict[str, object], experiment_dir: Path) -> Path | None:
    candidate: Path | None = None
    if "dot_path" in method:
        candidate = Path(str(method["dot_path"])).resolve().parent / "training_stats.json"
    elif "summary_path" in method:
        candidate = Path(str(method["summary_path"])).resolve().parent / "training_stats.json"
    elif "automata_root" in method:
        candidate = Path(str(method["automata_root"])).resolve() / "training_stats.json"

    if candidate is not None and candidate.exists():
        return candidate

    method_name = method.get("name")
    if method_name:
        fallback = experiment_dir / "automata" / str(method_name) / "training_stats.json"
        if fallback.exists():
            return fallback

    return candidate


def _latest_training_log_for_method(method_name: str, experiment_dir: Path) -> Path | None:
    log_dir = experiment_dir / "automata" / "slurm_logs"
    if not log_dir.is_dir():
        return None
    candidates = []
    pattern = re.compile(r"^train_(.+)-(\d+)\.out$")
    for path in sorted(log_dir.glob("train_*.out")):
        match = pattern.match(path.name)
        if match is None:
            continue
        if match.group(1) != method_name:
            continue
        candidates.append(path)
    if not candidates:
        return None

    def sort_key(path: Path) -> tuple[int, float]:
        match = re.search(r"-(\d+)\.out$", path.name)
        job_id = int(match.group(1)) if match else -1
        return (job_id, path.stat().st_mtime)

    return max(candidates, key=sort_key)


def _assess_automata_method_health(method: dict[str, object], experiment_dir: Path) -> dict[str, object]:
    if str(method["label"]) in {"baseline", "baseline_fd"}:
        return {
            "automata_status": "baseline",
            "automata_ready": True,
            "automata_error": None,
            "automata_log_path": None,
        }

    log_path = _latest_training_log_for_method(str(method.get("name", "")), experiment_dir)
    log_text = ""
    if log_path is not None and log_path.exists():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")

    stats_path = _resolve_training_stats_path(method, experiment_dir)
    has_training_stats = stats_path is not None and stats_path.exists()

    if "availability_error" in method:
        return {
            "automata_status": "error",
            "automata_ready": False,
            "automata_error": str(method["availability_error"]),
            "automata_log_path": str(log_path) if log_path is not None else None,
        }

    required_artifact_exists = False
    if str(method.get("kind")) == "single_dfa":
        required_artifact_exists = "dot_path" in method and Path(str(method["dot_path"])).exists()
    elif str(method.get("kind")) == "multi_dfa":
        required_artifact_exists = "summary_path" in method and Path(str(method["summary_path"])).exists()

    if required_artifact_exists and has_training_stats:
        return {
            "automata_status": "ready",
            "automata_ready": True,
            "automata_error": None,
            "automata_log_path": str(log_path) if log_path is not None else None,
        }

    log_has_error = bool(
        log_text
        and re.search(r"Traceback|FileNotFoundError|ValueError|RuntimeError|Exception", log_text)
    )
    log_has_success = bool(log_text and re.search(r"Summary saved to|Model saved to", log_text))
    if log_has_error:
        error_line = next(
            (
                line.strip()
                for line in log_text.splitlines()
                if re.search(r"Traceback|FileNotFoundError|ValueError|RuntimeError|Exception", line)
            ),
            "Training log contains an error.",
        )
        return {
            "automata_status": "error",
            "automata_ready": False,
            "automata_error": error_line,
            "automata_log_path": str(log_path) if log_path is not None else None,
        }

    if not required_artifact_exists:
        missing_name = "summary.json" if str(method.get("kind")) == "multi_dfa" else "automaton.dot"
        detail = f"Missing required automata artifact: {missing_name}"
    elif not has_training_stats:
        detail = "Missing training_stats.json"
    elif log_path is None:
        detail = "Missing training log"
    elif not log_text.strip():
        detail = "Training log is empty"
    elif not log_has_success:
        detail = "Training appears incomplete; success marker missing from log"
    else:
        detail = "Automata training artifacts are incomplete"

    return {
        "automata_status": "error",
        "automata_ready": False,
        "automata_error": detail,
        "automata_log_path": str(log_path) if log_path is not None else None,
    }


def load_automata_training_stats(
    methods: list[dict[str, object]], experiment_dir: Path
) -> dict[str, dict[str, object] | None]:
    stats_by_method: dict[str, dict[str, object] | None] = {
        "baseline": {
            "automata_status": "baseline",
            "automata_ready": True,
            "automata_error": None,
            "automata_log_path": None,
        },
        "baseline_fd": {
            "automata_status": "baseline",
            "automata_ready": True,
            "automata_error": None,
            "automata_log_path": None,
        },
    }
    for method in methods:
        label = str(method["label"])
        health = _assess_automata_method_health(method, experiment_dir)
        stats_path = _resolve_training_stats_path(method, experiment_dir)
        if stats_path is None:
            stats_by_method[label] = health
            continue

        if not stats_path.exists():
            stats_by_method[label] = health
            continue

        payload = json.loads(stats_path.read_text(encoding="utf-8"))
        payload["training_stats_path"] = str(stats_path)
        payload.update(health)
        stats_by_method[label] = payload
    return stats_by_method


def _synthesize_record(
    tarball_path: Path,
    instance_name: str,
    payload: dict[str, str],
    method_lookup: dict[str, dict[str, str]],
    *,
    slurm_timed_out: bool = False,
) -> dict[str, object] | None:
    group_name = _parse_tarball_group_name(tarball_path)
    workload_scope, heuristic, method_suffix = _extract_group_context(group_name)
    if heuristic is None or method_suffix is None:
        return None

    method_info = method_lookup.get(method_suffix)
    if method_info is None:
        return None

    timed_out = slurm_timed_out or _payload_indicates_timeout(payload)
    solve_time = _parse_real_time(payload.get("stats", ""))
    return {
        "expanded_states": 0,
        "goal_depth": None,
        "heuristic": heuristic,
        "instance": instance_name,
        "kind": method_info["kind"],
        "method": method_info["label"],
        "pruned_states": 0,
        "pruned_states_by_label": {},
        "raw_status": "SYNTHETIC_TIMEOUT" if timed_out else "SYNTHETIC_NO_JSON_RESULT",
        "solved": False,
        "solve_wall_clock_seconds": solve_time,
        "solved_wall_clock_seconds": None,
        "status": "timeout" if timed_out else "unknown",
        "timeout_limit_seconds": None,
        "workload_scope": workload_scope,
    }


def _slurm_time_limit_sub_ids(results_dir: Path, group_name: str) -> set[int]:
    """Return one-based BenchTools sub-IDs cancelled by the Slurm time limit."""
    logs_dir = results_dir / "slurm_logs"
    if not logs_dir.is_dir():
        return set()

    timed_out_sub_ids = set()
    prefix = f"test_{group_name}-"
    for log_path_str in glob.glob(str(logs_dir / f"{glob.escape(prefix)}*.err")):
        log_path = Path(log_path_str)
        match = re.search(r"_(\d+)\.err$", log_path.name)
        if match is None:
            continue
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if "DUE TO TIME LIMIT" in log_text.upper():
            timed_out_sub_ids.add(int(match.group(1)))
    return timed_out_sub_ids


def _benchtools_instance_sort_key(instance_name: str) -> str:
    """Match the instance ordering written by generate_planning_run.py."""
    pddl_match = re.fullmatch(r"p(\d+)\.pddl", instance_name)
    if pddl_match is not None:
        # Classic PDDL p01 corresponds to ANML problem_0.  The generated
        # BenchTools instance list follows the lexicographic ANML ordering.
        return f"problem_{int(pddl_match.group(1)) - 1}.anml"
    return instance_name


def _comparison_instance_name(record: dict[str, object]) -> str:
    instance_name = str(record["instance"])
    if str(record.get("method")) != "baseline_fd":
        return instance_name
    pddl_match = re.fullmatch(r"p(\d+)\.pddl", instance_name)
    if pddl_match is None:
        return instance_name
    return f"problem_{int(pddl_match.group(1)) - 1}.anml"


def collect_records(
    results_dir: Path, methods: list[dict[str, object]]
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    records = []
    skipped_tarballs = []
    seen_run_groups: set[tuple[str, str, str]] = set()
    method_lookup = _normalized_method_lookup(methods)
    method_aliases = _build_method_aliases(methods)
    allowed_methods = {"baseline", *(str(method["label"]) for method in methods)}
    for tarball_path in sorted(results_dir.glob("*.tar.bz2")):
        try:
            tarball_records = []
            group_name = _parse_tarball_group_name(tarball_path)
            workload_scope, heuristic, method_suffix = _extract_group_context(
                group_name
            )
            canonical_group = None
            method_info = (
                method_lookup.get(method_suffix)
                if method_suffix is not None
                else None
            )
            if heuristic is not None and method_info is not None:
                run_prefix = group_name.split(f"_{heuristic}_", 1)[0]
                canonical_group = (
                    run_prefix,
                    heuristic,
                    method_info["label"],
                )
                if canonical_group in seen_run_groups:
                    continue
            with tarfile.open(tarball_path, "r:bz2") as tar:
                payloads_by_instance = {}
                instances_with_record = set()
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    if not (
                        member.name.endswith(".stdout")
                        or member.name.endswith(".stderr")
                        or member.name.endswith(".stats")
                    ):
                        continue
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        continue
                    raw_text = extracted.read().decode("utf-8", errors="replace").strip()
                    basename = Path(member.name).name
                    suffix = None
                    instance_name = None
                    for candidate_suffix in (".stdout", ".stderr", ".stats"):
                        if basename.endswith(candidate_suffix):
                            suffix = candidate_suffix[1:]
                            instance_name = basename[: -len(candidate_suffix)]
                            break
                    if (
                        suffix is None
                        or instance_name is None
                        or not instance_name.endswith((".anml", ".pddl"))
                    ):
                        continue
                    payload = payloads_by_instance.setdefault(instance_name, {})
                    payload[suffix] = raw_text
                    if suffix != "stdout" or not raw_text:
                        continue
                    lines = [line for line in raw_text.splitlines() if line.strip()]
                    for line in reversed(lines):
                        try:
                            record = _validate_record_method(
                                json.loads(line),
                                allowed_methods,
                                tarball_path,
                                member.name,
                                method_aliases,
                            )
                        except json.JSONDecodeError:
                            continue
                        record.setdefault("workload_scope", workload_scope)
                        tarball_records.append(record)
                        instances_with_record.add(instance_name)
                        break
                ordered_instance_names = sorted(payloads_by_instance, key=_benchtools_instance_sort_key)
                slurm_time_limit_sub_ids = _slurm_time_limit_sub_ids(results_dir, group_name)
                slurm_timed_out_instances = {
                    instance_name
                    for sub_id, instance_name in enumerate(ordered_instance_names, start=1)
                    if sub_id in slurm_time_limit_sub_ids
                }
                for instance_name, payload in payloads_by_instance.items():
                    if instance_name in instances_with_record:
                        continue
                    record = _synthesize_record(
                        tarball_path,
                        instance_name,
                        payload,
                        method_lookup,
                        slurm_timed_out=instance_name in slurm_timed_out_instances,
                    )
                    if record is not None:
                        tarball_records.append(record)
            records.extend(tarball_records)
            if canonical_group is not None:
                seen_run_groups.add(canonical_group)
        except (tarfile.ReadError, EOFError, ValueError) as exc:
            skipped_tarballs.append(
                {
                    "tarball": str(tarball_path),
                    "reason": str(exc),
                }
            )
    return records, skipped_tarballs


def initialize_summary(method_entry: dict[str, object]) -> dict[str, object]:
    summary = {
        "kind": method_entry["kind"],
        "instances_total": 0,
        "solved_count": 0,
        "timeout_count": 0,
        "unsolvable_count": 0,
        "unknown_count": 0,
        "total_expanded_states": 0,
        "total_solve_wall_clock_seconds": 0.0,
        "total_goal_depth": 0,
        "average_expanded_states": 0.0,
        "average_solve_wall_clock_seconds": 0.0,
        "average_goal_depth": None,
        "baseline_average_expanded_states": 0.0,
        "expanded_states_percentage_of_baseline": None,
        "average_expanded_states_on_shared_solved_instances": None,
        "baseline_average_expanded_states_on_shared_solved_instances": None,
        "shared_solved_instances_count": 0,
        "baseline_average_solve_wall_clock_seconds": 0.0,
        "solve_wall_clock_percentage_of_baseline": None,
        "average_solve_wall_clock_seconds_on_shared_solved_instances": None,
        "baseline_average_solve_wall_clock_seconds_on_shared_solved_instances": None,
        "average_goal_depth_on_shared_solved_instances": None,
        "baseline_average_goal_depth_on_shared_solved_instances": None,
        "useful_vs_baseline_count": 0,
        "solved_only_with_pruning_count": 0,
        "fewer_expanded_states_count": 0,
        "equal_expanded_states_count": 0,
        "more_expanded_states_count": 0,
        "baseline_solved_method_unsolved_count": 0,
        "total_pruned_states": 0,
        "total_pruned_states_by_label": {},
    }
    for key in (
        "state_count",
        "transition_count",
        "split_ground_actions",
        "abstract_ground_actions",
        "per_type_state_count",
        "per_type_transition_count",
        "abstract_other_objects",
    ):
        if key in method_entry:
            summary[key] = method_entry[key]
    return summary


def summarize(records: list[dict[str, object]], methods: list[dict[str, object]]) -> dict[str, object]:
    records = [{**record, "outcome": _record_outcome(record)} for record in records]
    methods_by_label = {str(entry["label"]): entry for entry in methods}
    methods_by_label["baseline"] = {
        "kind": "baseline",
        "label": "baseline",
        "name": "baseline",
    }
    
    def summary_scope(record: dict[str, object]) -> str:
        return _summary_scope_label(record.get("workload_scope"), str(record["heuristic"]))

    scopes = sorted({summary_scope(record) for record in records})

    baselines = {
        (
            str(record.get("workload_scope") or ""),
            _comparison_instance_name(record),
            str(record["heuristic"]),
        ): record
        for record in records
        if record["method"] == "baseline"
    }

    per_scope_summary = {
        scope: {
            label: initialize_summary(methods_by_label[label])
            for label in methods_by_label
        }
        for scope in scopes
    }
    skipped_comparisons = []
    comparable_expanded_stats = {
        scope: {
            label: {
                "count": 0,
                "method_total_expanded_states": 0,
                "baseline_total_expanded_states": 0,
                "method_total_solve_wall_clock_seconds": 0.0,
                "baseline_total_solve_wall_clock_seconds": 0.0,
                "method_total_goal_depth": 0,
                "baseline_total_goal_depth": 0,
            }
            for label in methods_by_label
        }
        for scope in scopes
    }

    enriched_records = []
    for record in records:
        scope = summary_scope(record)
        method_summary = per_scope_summary[scope][str(record["method"])]
        method_summary["instances_total"] += 1
        method_summary["total_expanded_states"] += int(record["expanded_states"])
        method_summary["total_solve_wall_clock_seconds"] += float(record.get("solve_wall_clock_seconds", 0.0))
        outcome = str(record["outcome"])
        if outcome == "solved":
            method_summary["solved_count"] += 1
            if record.get("goal_depth") is not None:
                method_summary["total_goal_depth"] += int(record["goal_depth"])
        elif outcome == "timeout":
            method_summary["timeout_count"] += 1
        elif outcome == "unsolvable":
            method_summary["unsolvable_count"] += 1
        else:
            method_summary["unknown_count"] += 1

        if record["method"] == "baseline":
            enriched_records.append(record)
            continue

        key = (
            str(record.get("workload_scope") or ""),
            _comparison_instance_name(record),
            str(record["heuristic"]),
        )
        baseline = baselines.get(key)
        if baseline is None:
            enriched = dict(record)
            enriched["baseline_status"] = None
            enriched["baseline_solved"] = None
            enriched["baseline_expanded_states"] = None
            enriched["expanded_states_delta_vs_baseline"] = None
            enriched["useful_vs_baseline"] = None
            enriched_records.append(enriched)
            skipped_comparisons.append(
                {
                    "instance": str(record["instance"]),
                    "heuristic": str(record["heuristic"]),
                    "workload_scope": record.get("workload_scope"),
                    "method": str(record["method"]),
                    "reason": "missing baseline record",
                }
            )
            continue
        baseline_solved = bool(baseline["solved"])
        method_solved = bool(record["solved"])
        baseline_expanded = int(baseline["expanded_states"])
        method_expanded = int(record["expanded_states"])

        useful = method_solved and (
            (not baseline_solved) or method_expanded < baseline_expanded
        )
        expanded_delta = method_expanded - baseline_expanded

        summary = method_summary
        summary["total_pruned_states"] += int(record["pruned_states"])
        if method_solved and not baseline_solved:
            summary["solved_only_with_pruning_count"] += 1
        elif method_solved and method_expanded < baseline_expanded:
            summary["fewer_expanded_states_count"] += 1
        elif method_expanded == baseline_expanded:
            summary["equal_expanded_states_count"] += 1
        else:
            summary["more_expanded_states_count"] += 1
        if baseline_solved and not method_solved:
            summary["baseline_solved_method_unsolved_count"] += 1
        if useful:
            summary["useful_vs_baseline_count"] += 1
        if method_solved and baseline_solved:
            comparable = comparable_expanded_stats[scope][str(record["method"])]
            comparable["count"] += 1
            comparable["method_total_expanded_states"] += method_expanded
            comparable["baseline_total_expanded_states"] += baseline_expanded
            comparable["method_total_solve_wall_clock_seconds"] += float(record.get("solve_wall_clock_seconds", 0.0))
            comparable["baseline_total_solve_wall_clock_seconds"] += float(
                baseline.get("solve_wall_clock_seconds", 0.0)
            )
            if record.get("goal_depth") is not None and baseline.get("goal_depth") is not None:
                comparable["method_total_goal_depth"] += int(record["goal_depth"])
                comparable["baseline_total_goal_depth"] += int(baseline["goal_depth"])
        for label, count in dict(record.get("pruned_states_by_label", {})).items():
            current = summary["total_pruned_states_by_label"]
            current[label] = current.get(label, 0) + int(count)

        enriched = dict(record)
        enriched["baseline_status"] = baseline["status"]
        enriched["baseline_solved"] = baseline_solved
        enriched["baseline_expanded_states"] = baseline_expanded
        enriched["expanded_states_delta_vs_baseline"] = expanded_delta
        enriched["useful_vs_baseline"] = useful
        enriched_records.append(enriched)

    overall_summary = {}
    for label, entry in methods_by_label.items():
        merged = initialize_summary(entry)
        for scope in scopes:
            scope_summary = per_scope_summary[scope][label]
            for key, value in scope_summary.items():
                if key in (
                    "kind",
                    "state_count",
                    "transition_count",
                    "split_ground_actions",
                    "abstract_ground_actions",
                    "per_type_state_count",
                    "per_type_transition_count",
                    "abstract_other_objects",
                ):
                    merged[key] = value
                elif key == "total_pruned_states_by_label":
                    for prune_label, count in value.items():
                        merged[key][prune_label] = merged[key].get(prune_label, 0) + int(count)
                elif value is None:
                    continue
                else:
                    if isinstance(value, float):
                        merged[key] += float(value)
                    else:
                        merged[key] += int(value)
        if merged["solved_count"]:
            merged["average_solve_wall_clock_seconds"] = (
                merged["total_solve_wall_clock_seconds"] / merged["solved_count"]
            )
            merged["average_expanded_states"] = merged["total_expanded_states"] / merged["solved_count"]
            merged["average_goal_depth"] = merged["total_goal_depth"] / merged["solved_count"]
        else:
            merged["average_solve_wall_clock_seconds"] = None
            merged["average_expanded_states"] = None
            merged["average_goal_depth"] = None
        overall_summary[label] = merged

    for scope in scopes:
        for label, scope_summary in per_scope_summary[scope].items():
            if scope_summary["solved_count"]:
                scope_summary["average_solve_wall_clock_seconds"] = (
                    scope_summary["total_solve_wall_clock_seconds"] / scope_summary["solved_count"]
                )
                scope_summary["average_expanded_states"] = (
                    scope_summary["total_expanded_states"] / scope_summary["solved_count"]
                )
                scope_summary["average_goal_depth"] = (
                    scope_summary["total_goal_depth"] / scope_summary["solved_count"]
                )
            else:
                scope_summary["average_solve_wall_clock_seconds"] = None
                scope_summary["average_expanded_states"] = None
                scope_summary["average_goal_depth"] = None

        baseline_summary = per_scope_summary[scope]["baseline"]
        baseline_time_avg = per_scope_summary[scope]["baseline"]["average_solve_wall_clock_seconds"]
        for label, scope_summary in per_scope_summary[scope].items():
            if label != "baseline":
                comparable = comparable_expanded_stats[scope][label]
                if comparable["count"] > 0:
                    scope_summary["shared_solved_instances_count"] = comparable["count"]
                    scope_summary["average_expanded_states_on_shared_solved_instances"] = (
                        comparable["method_total_expanded_states"] / comparable["count"]
                    )
                    scope_summary["baseline_average_expanded_states_on_shared_solved_instances"] = (
                        comparable["baseline_total_expanded_states"] / comparable["count"]
                    )
                    scope_summary["average_goal_depth_on_shared_solved_instances"] = (
                        comparable["method_total_goal_depth"] / comparable["count"]
                    )
                    scope_summary["baseline_average_goal_depth_on_shared_solved_instances"] = (
                        comparable["baseline_total_goal_depth"] / comparable["count"]
                    )
                    scope_summary["average_solve_wall_clock_seconds_on_shared_solved_instances"] = (
                        comparable["method_total_solve_wall_clock_seconds"] / comparable["count"]
                    )
                    scope_summary["baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"] = (
                        comparable["baseline_total_solve_wall_clock_seconds"] / comparable["count"]
                    )
                else:
                    scope_summary["shared_solved_instances_count"] = 0
                    scope_summary["average_expanded_states_on_shared_solved_instances"] = None
                    scope_summary["baseline_average_expanded_states_on_shared_solved_instances"] = None
                    scope_summary["average_goal_depth_on_shared_solved_instances"] = None
                    scope_summary["baseline_average_goal_depth_on_shared_solved_instances"] = None
                    scope_summary["average_solve_wall_clock_seconds_on_shared_solved_instances"] = None
                    scope_summary["baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"] = None
            else:
                scope_summary["shared_solved_instances_count"] = scope_summary["solved_count"]
                scope_summary["baseline_average_expanded_states"] = scope_summary["average_expanded_states"]
                scope_summary["average_expanded_states_on_shared_solved_instances"] = scope_summary["average_expanded_states"]
                scope_summary["baseline_average_expanded_states_on_shared_solved_instances"] = scope_summary["average_expanded_states"]
                scope_summary["average_goal_depth_on_shared_solved_instances"] = scope_summary["average_goal_depth"]
                scope_summary["baseline_average_goal_depth_on_shared_solved_instances"] = scope_summary["average_goal_depth"]
                scope_summary["average_solve_wall_clock_seconds_on_shared_solved_instances"] = scope_summary["average_solve_wall_clock_seconds"]
                scope_summary["baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"] = scope_summary["average_solve_wall_clock_seconds"]

            scope_summary["baseline_average_expanded_states"] = baseline_summary["average_expanded_states"]
            baseline_avg = scope_summary["baseline_average_expanded_states_on_shared_solved_instances"]
            if baseline_avg and scope_summary["average_expanded_states_on_shared_solved_instances"] is not None:
                scope_summary["expanded_states_percentage_of_baseline"] = (
                    100.0 * scope_summary["average_expanded_states_on_shared_solved_instances"] / baseline_avg
                )
            else:
                scope_summary["expanded_states_percentage_of_baseline"] = None
            scope_summary["baseline_average_solve_wall_clock_seconds"] = baseline_time_avg
            if (
                baseline_time_avg is not None
                and baseline_time_avg > 0
                and scope_summary["average_solve_wall_clock_seconds"] is not None
            ):
                scope_summary["solve_wall_clock_percentage_of_baseline"] = (
                    100.0 * scope_summary["average_solve_wall_clock_seconds"] / baseline_time_avg
                )
            else:
                scope_summary["solve_wall_clock_percentage_of_baseline"] = None

    overall_comparable_by_method = {
        label: {
            "count": 0,
            "method_total_expanded_states": 0,
            "baseline_total_expanded_states": 0,
            "method_total_solve_wall_clock_seconds": 0.0,
            "baseline_total_solve_wall_clock_seconds": 0.0,
            "method_total_goal_depth": 0,
            "baseline_total_goal_depth": 0,
        }
        for label in methods_by_label
    }
    for scope in scopes:
        for label, comparable in comparable_expanded_stats[scope].items():
            overall_comparable_by_method[label]["count"] += comparable["count"]
            overall_comparable_by_method[label]["method_total_expanded_states"] += comparable["method_total_expanded_states"]
            overall_comparable_by_method[label]["baseline_total_expanded_states"] += comparable["baseline_total_expanded_states"]
            overall_comparable_by_method[label]["method_total_solve_wall_clock_seconds"] += comparable["method_total_solve_wall_clock_seconds"]
            overall_comparable_by_method[label]["baseline_total_solve_wall_clock_seconds"] += comparable["baseline_total_solve_wall_clock_seconds"]
            overall_comparable_by_method[label]["method_total_goal_depth"] += comparable["method_total_goal_depth"]
            overall_comparable_by_method[label]["baseline_total_goal_depth"] += comparable["baseline_total_goal_depth"]

    overall_baseline_time_avg = overall_summary["baseline"]["average_solve_wall_clock_seconds"]
    for label, merged in overall_summary.items():
        if label != "baseline":
            comparable = overall_comparable_by_method[label]
            if comparable["count"] > 0:
                merged["shared_solved_instances_count"] = comparable["count"]
                merged["average_expanded_states_on_shared_solved_instances"] = (
                    comparable["method_total_expanded_states"] / comparable["count"]
                )
                merged["baseline_average_expanded_states_on_shared_solved_instances"] = (
                    comparable["baseline_total_expanded_states"] / comparable["count"]
                )
                merged["average_goal_depth_on_shared_solved_instances"] = (
                    comparable["method_total_goal_depth"] / comparable["count"]
                )
                merged["baseline_average_goal_depth_on_shared_solved_instances"] = (
                    comparable["baseline_total_goal_depth"] / comparable["count"]
                )
                merged["average_solve_wall_clock_seconds_on_shared_solved_instances"] = (
                    comparable["method_total_solve_wall_clock_seconds"] / comparable["count"]
                )
                merged["baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"] = (
                    comparable["baseline_total_solve_wall_clock_seconds"] / comparable["count"]
                )
            else:
                merged["shared_solved_instances_count"] = 0
                merged["average_expanded_states_on_shared_solved_instances"] = None
                merged["baseline_average_expanded_states_on_shared_solved_instances"] = None
                merged["average_goal_depth_on_shared_solved_instances"] = None
                merged["baseline_average_goal_depth_on_shared_solved_instances"] = None
                merged["average_solve_wall_clock_seconds_on_shared_solved_instances"] = None
                merged["baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"] = None
        else:
            merged["shared_solved_instances_count"] = merged["solved_count"]
            merged["baseline_average_expanded_states"] = merged["average_expanded_states"]
            merged["average_expanded_states_on_shared_solved_instances"] = merged["average_expanded_states"]
            merged["baseline_average_expanded_states_on_shared_solved_instances"] = merged["average_expanded_states"]
            merged["average_goal_depth_on_shared_solved_instances"] = merged["average_goal_depth"]
            merged["baseline_average_goal_depth_on_shared_solved_instances"] = merged["average_goal_depth"]
            merged["average_solve_wall_clock_seconds_on_shared_solved_instances"] = merged["average_solve_wall_clock_seconds"]
            merged["baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"] = merged["average_solve_wall_clock_seconds"]

        merged["baseline_average_expanded_states"] = overall_summary["baseline"]["average_expanded_states"]
        overall_baseline_avg = merged["baseline_average_expanded_states_on_shared_solved_instances"]
        if overall_baseline_avg and merged["average_expanded_states_on_shared_solved_instances"] is not None:
            merged["expanded_states_percentage_of_baseline"] = (
                100.0 * merged["average_expanded_states_on_shared_solved_instances"] / overall_baseline_avg
            )
        else:
            merged["expanded_states_percentage_of_baseline"] = None
        merged["baseline_average_solve_wall_clock_seconds"] = overall_baseline_time_avg
        if (
            overall_baseline_time_avg is not None
            and overall_baseline_time_avg > 0
            and merged["average_solve_wall_clock_seconds"] is not None
        ):
            merged["solve_wall_clock_percentage_of_baseline"] = (
                100.0 * merged["average_solve_wall_clock_seconds"] / overall_baseline_time_avg
            )
        else:
            merged["solve_wall_clock_percentage_of_baseline"] = None

    return {
        "records": enriched_records,
        "per_heuristic_summary": per_scope_summary,
        "overall_summary": overall_summary,
        "heuristics": scopes,
        "skipped_comparisons": skipped_comparisons,
    }


def write_csv(records: list[dict[str, object]], output_csv: Path) -> None:
    headers = sorted({key for record in records for key in record.keys()})
    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=headers)
        writer.writeheader()
        for record in records:
            normalized = {
                key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                for key, value in record.items()
            }
            writer.writerow(normalized)


def write_method_comparison_csv(
    per_heuristic_summary: dict[str, dict[str, dict[str, object]]],
    overall_summary: dict[str, dict[str, object]],
    automata_training_stats: dict[str, dict[str, object] | None],
    output_csv: Path,
) -> None:
    rows, headers = build_method_comparison_rows(
        per_heuristic_summary,
        overall_summary,
        automata_training_stats,
    )
    write_table(rows, headers, output_csv, delimiter=",")


def build_method_comparison_rows(
    per_heuristic_summary: dict[str, dict[str, dict[str, object]]],
    overall_summary: dict[str, dict[str, object]],
    automata_training_stats: dict[str, dict[str, object] | None],
) -> tuple[list[dict[str, object]], list[str]]:
    def format_decimal(value, *, digits: int = 2):
        if value is None:
            return None
        if not isinstance(value, (int, float)):
            return value
        formatted = f"{float(value):.{digits}f}"
        if "." in formatted:
            formatted = formatted.rstrip("0").rstrip(".")
        return formatted

    def format_with_percentage(value, baseline_value):
        if value is None:
            return None
        formatted_value = format_decimal(value)
        if baseline_value in (None, 0):
            return formatted_value
        return f"{formatted_value} ({100.0 * value / baseline_value:.1f}%)"

    def learning_fields(method: str) -> tuple[object, object, object]:
        stats = automata_training_stats.get(method)
        if not stats:
            return None, None, None
        time_taken = format_decimal(
            stats.get("time_to_learn_seconds", stats.get("training_wall_clock_seconds"))
        )
        if stats.get("method_kind") == "multi_dfa":
            state_count = stats.get("per_type_state_count")
            transition_count = stats.get("per_type_transition_count")
        else:
            state_count = stats.get("state_count")
            transition_count = stats.get("transition_count")
        return time_taken, state_count, transition_count

    def automata_fields(method: str) -> tuple[object, object, object]:
        stats = automata_training_stats.get(method)
        if not stats:
            return None, None, None
        return (
            stats.get("automata_status"),
            stats.get("automata_error"),
            stats.get("automata_log_path"),
        )

    def reshape_row(scope: str, method: str, summary: dict[str, object]) -> dict[str, object]:
        useful_against_baseline = summary.get("useful_vs_baseline_count")
        time_taken, state_count, transition_count = learning_fields(method)
        automata_status, automata_error, automata_log_path = automata_fields(method)
        if method == "baseline":
            useful_against_baseline = None
            useless_against_baseline = None
            solved_only_with_baseline = None
        else:
            useless_against_baseline = int(summary.get("instances_total", 0)) - int(
                summary.get("useful_vs_baseline_count", 0)
            )
            solved_only_with_baseline = summary.get("baseline_solved_method_unsolved_count")
        return {
            "method": method,
            "scope": scope,
            "time_taken": time_taken,
            "state_count": state_count,
            "transition_count": transition_count,
            "automata_status": automata_status,
            "automata_error": automata_error,
            "automata_log_path": automata_log_path,
            "total_instances": summary.get("instances_total"),
            "solved": summary.get("solved_count"),
            "timeout": summary.get("timeout_count"),
            "unsolvable": summary.get("unsolvable_count"),
            "unknown": summary.get("unknown_count"),
            "shared_solved_instances": summary.get("shared_solved_instances_count"),
            "average_goal_depth": format_decimal(summary.get("average_goal_depth")),
            "average_expanded_states": summary.get("average_expanded_states"),
            "baseline_average_expanded_states_on_shared_solved_instances": summary.get(
                "baseline_average_expanded_states_on_shared_solved_instances"
            ),
            "average_expanded_states_on_shared_solved_instances": summary.get(
                "average_expanded_states_on_shared_solved_instances"
            ),
            "baseline_average_goal_depth_on_shared_solved_instances": format_decimal(
                summary.get("baseline_average_goal_depth_on_shared_solved_instances")
            ),
            "average_goal_depth_on_shared_solved_instances": format_decimal(
                summary.get("average_goal_depth_on_shared_solved_instances")
            ),
            "baseline_average_solve_wall_clock_seconds": format_decimal(
                summary.get("baseline_average_solve_wall_clock_seconds")
            ),
            "average_solve_wall_clock_seconds": summary.get("average_solve_wall_clock_seconds"),
            "baseline_average_solve_wall_clock_seconds_on_shared_solved_instances": summary.get(
                "baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"
            ),
            "average_solve_wall_clock_seconds_on_shared_solved_instances": summary.get(
                "average_solve_wall_clock_seconds_on_shared_solved_instances"
            ),
            "useful_against_baseline": useful_against_baseline,
            "useless_against_baseline": useless_against_baseline,
            "solved_only_with_pruning": summary.get("solved_only_with_pruning_count"),
            "solved_only_with_baseline": solved_only_with_baseline,
            "fewer_expanded_states": summary.get("fewer_expanded_states_count"),
            "equal_expanded_states": summary.get("equal_expanded_states_count"),
            "more_expanded_states": summary.get("more_expanded_states_count"),
        }

    rows = []
    for heuristic, methods in per_heuristic_summary.items():
        for method, summary in methods.items():
            row_summary = dict(summary)
            row_summary.pop("expanded_states_percentage_of_baseline", None)
            row_summary.pop("solve_wall_clock_percentage_of_baseline", None)
            row_summary["average_expanded_states"] = format_decimal(summary.get("average_expanded_states"))
            row_summary["baseline_average_expanded_states_on_shared_solved_instances"] = format_decimal(
                summary.get("baseline_average_expanded_states_on_shared_solved_instances")
            )
            row_summary["average_expanded_states_on_shared_solved_instances"] = format_with_percentage(
                summary.get("average_expanded_states_on_shared_solved_instances"),
                summary.get("baseline_average_expanded_states_on_shared_solved_instances"),
            )
            row_summary["baseline_average_solve_wall_clock_seconds"] = format_decimal(
                summary.get("baseline_average_solve_wall_clock_seconds")
            )
            row_summary["average_solve_wall_clock_seconds"] = format_decimal(
                summary.get("average_solve_wall_clock_seconds")
            )
            row_summary["baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"] = format_decimal(
                summary.get("baseline_average_solve_wall_clock_seconds_on_shared_solved_instances")
            )
            row_summary["average_solve_wall_clock_seconds_on_shared_solved_instances"] = format_with_percentage(
                summary.get("average_solve_wall_clock_seconds_on_shared_solved_instances"),
                summary.get("baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"),
            )
            rows.append(reshape_row(heuristic, method, row_summary))
    for method, summary in overall_summary.items():
        row_summary = dict(summary)
        row_summary.pop("expanded_states_percentage_of_baseline", None)
        row_summary.pop("solve_wall_clock_percentage_of_baseline", None)
        row_summary["average_expanded_states"] = format_decimal(summary.get("average_expanded_states"))
        row_summary["baseline_average_expanded_states_on_shared_solved_instances"] = format_decimal(
            summary.get("baseline_average_expanded_states_on_shared_solved_instances")
        )
        row_summary["average_expanded_states_on_shared_solved_instances"] = format_with_percentage(
            summary.get("average_expanded_states_on_shared_solved_instances"),
            summary.get("baseline_average_expanded_states_on_shared_solved_instances"),
        )
        row_summary["baseline_average_solve_wall_clock_seconds"] = format_decimal(
            summary.get("baseline_average_solve_wall_clock_seconds")
        )
        row_summary["average_solve_wall_clock_seconds"] = format_decimal(
            summary.get("average_solve_wall_clock_seconds")
        )
        row_summary["baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"] = format_decimal(
            summary.get("baseline_average_solve_wall_clock_seconds_on_shared_solved_instances")
        )
        row_summary["average_solve_wall_clock_seconds_on_shared_solved_instances"] = format_with_percentage(
            summary.get("average_solve_wall_clock_seconds_on_shared_solved_instances"),
            summary.get("baseline_average_solve_wall_clock_seconds_on_shared_solved_instances"),
        )
        rows.append(reshape_row("overall", method, row_summary))

    preferred_headers = [
        "method",
        "scope",
        "time_taken",
        "state_count",
        "transition_count",
        "automata_status",
        "automata_error",
        "automata_log_path",
        "total_instances",
        "solved",
        "timeout",
        "unsolvable",
        "unknown",
        "shared_solved_instances",
        "average_goal_depth",
        "average_expanded_states",
        "baseline_average_expanded_states_on_shared_solved_instances",
        "average_expanded_states_on_shared_solved_instances",
        "baseline_average_goal_depth_on_shared_solved_instances",
        "average_goal_depth_on_shared_solved_instances",
        "baseline_average_solve_wall_clock_seconds",
        "average_solve_wall_clock_seconds",
        "baseline_average_solve_wall_clock_seconds_on_shared_solved_instances",
        "average_solve_wall_clock_seconds_on_shared_solved_instances",
        "useful_against_baseline",
        "useless_against_baseline",
        "solved_only_with_pruning",
        "solved_only_with_baseline",
        "fewer_expanded_states",
        "equal_expanded_states",
        "more_expanded_states",
    ]
    discovered_headers = {key for row in rows for key in row.keys()}
    headers = [header for header in preferred_headers if header in discovered_headers]
    headers.extend(sorted(discovered_headers - set(headers)))
    return rows, headers


def write_table(
    rows: list[dict[str, object]],
    headers: list[str],
    output_path: Path,
    *,
    delimiter: str,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=headers, delimiter=delimiter)
        writer.writeheader()
        for row in rows:
            normalized = {
                key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                for key, value in row.items()
            }
            writer.writerow(normalized)


def _svg_escape(text: object) -> str:
    value = str(text)
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _pdf_color(value: str) -> tuple[float, float, float]:
    value = value.strip()
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", value):
        return tuple(int(value[index : index + 2], 16) / 255.0 for index in (1, 3, 5))
    return (0.0, 0.0, 0.0)


def _pdf_text(value: str) -> str:
    superscript_digits = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
    exponent_match = re.fullmatch(r"10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", value)
    if exponent_match is not None:
        value = "10^" + exponent_match.group(1).translate(superscript_digits)
    replacements = str.maketrans(
        {
            "—": "-",
            "–": "-",
        }
    )
    ascii_value = value.translate(replacements).encode("ascii", errors="replace").decode("ascii")
    return ascii_value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _write_scatter_plot_pdf(svg_path: Path, output_path: Path) -> None:
    """Convert the restricted SVG emitted above into a dependency-free vector PDF."""
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    width = float(root.attrib["width"])
    height = float(root.attrib["height"])
    commands: list[str] = ["1 J", "1 j"]
    class_styles = {
        "title": (22.0, True, "#222222"),
        "axis-label": (16.0, True, "#222222"),
        "tick": (12.0, False, "#444444"),
        "legend": (13.0, False, "#222222"),
        "note": (13.0, False, "#555555"),
        "band-label": (12.0, True, "#444444"),
    }

    def number(attributes: dict[str, str], key: str, default: float = 0.0) -> float:
        return float(attributes.get(key, default))

    def merged_style(
        inherited: dict[str, str], attributes: dict[str, str]
    ) -> dict[str, str]:
        style = dict(inherited)
        for key in (
            "fill",
            "stroke",
            "stroke-width",
            "stroke-dasharray",
            "text-anchor",
            "class",
            "transform",
        ):
            if key in attributes:
                style[key] = attributes[key]
        for declaration in attributes.get("style", "").split(";"):
            if ":" in declaration:
                key, value = declaration.split(":", 1)
                style[key.strip()] = value.strip()
        return style

    def set_stroke(style: dict[str, str]) -> None:
        red, green, blue = _pdf_color(style.get("stroke", "#000000"))
        commands.append(f"{red:.4f} {green:.4f} {blue:.4f} RG")
        commands.append(f"{float(style.get('stroke-width', '1')):.3f} w")
        dash = style.get("stroke-dasharray")
        if dash:
            values = " ".join(dash.replace(",", " ").split())
            commands.append(f"[{values}] 0 d")
        else:
            commands.append("[] 0 d")

    def paint(style: dict[str, str]) -> None:
        fill = style.get("fill")
        stroke = style.get("stroke")
        has_fill = fill not in {None, "none"}
        has_stroke = stroke not in {None, "none"}
        if has_fill:
            red, green, blue = _pdf_color(str(fill))
            commands.append(f"{red:.4f} {green:.4f} {blue:.4f} rg")
        if has_stroke:
            set_stroke(style)
        commands.append("B" if has_fill and has_stroke else "f" if has_fill else "S")

    def draw(element: ET.Element, inherited: dict[str, str]) -> None:
        tag = element.tag.rsplit("}", 1)[-1]
        if tag in {"style", "title"}:
            return
        style = merged_style(inherited, element.attrib)
        if tag == "rect":
            x = number(element.attrib, "x")
            y = number(element.attrib, "y")
            rect_width = number(element.attrib, "width")
            rect_height = number(element.attrib, "height")
            commands.append(
                f"{x:.3f} {height - y - rect_height:.3f} "
                f"{rect_width:.3f} {rect_height:.3f} re"
            )
            paint(style)
        elif tag == "line":
            x1 = number(element.attrib, "x1")
            y1 = height - number(element.attrib, "y1")
            x2 = number(element.attrib, "x2")
            y2 = height - number(element.attrib, "y2")
            set_stroke(style)
            commands.append(f"{x1:.3f} {y1:.3f} m {x2:.3f} {y2:.3f} l S")
        elif tag == "circle":
            center_x = number(element.attrib, "cx")
            center_y = height - number(element.attrib, "cy")
            radius = number(element.attrib, "r")
            control = radius * 0.5522847498
            commands.extend(
                [
                    f"{center_x + radius:.3f} {center_y:.3f} m",
                    f"{center_x + radius:.3f} {center_y + control:.3f} "
                    f"{center_x + control:.3f} {center_y + radius:.3f} "
                    f"{center_x:.3f} {center_y + radius:.3f} c",
                    f"{center_x - control:.3f} {center_y + radius:.3f} "
                    f"{center_x - radius:.3f} {center_y + control:.3f} "
                    f"{center_x - radius:.3f} {center_y:.3f} c",
                    f"{center_x - radius:.3f} {center_y - control:.3f} "
                    f"{center_x - control:.3f} {center_y - radius:.3f} "
                    f"{center_x:.3f} {center_y - radius:.3f} c",
                    f"{center_x + control:.3f} {center_y - radius:.3f} "
                    f"{center_x + radius:.3f} {center_y - control:.3f} "
                    f"{center_x + radius:.3f} {center_y:.3f} c",
                ]
            )
            paint(style)
        elif tag == "text":
            text = "".join(element.itertext()).strip()
            if text:
                class_name = style.get("class", "")
                font_size, bold, default_fill = class_styles.get(
                    class_name, (12.0, False, "#222222")
                )
                fill = style.get("fill", default_fill)
                red, green, blue = _pdf_color(fill)
                x = number(element.attrib, "x")
                y = height - number(element.attrib, "y")
                plain_text = _pdf_text(text)
                estimated_width = len(plain_text) * font_size * 0.54
                anchor = style.get("text-anchor", "start")
                offset = -estimated_width / 2.0 if anchor == "middle" else -estimated_width if anchor == "end" else 0.0
                commands.extend(
                    [
                        "BT",
                        f"/{'F2' if bold else 'F1'} {font_size:.2f} Tf",
                        f"{red:.4f} {green:.4f} {blue:.4f} rg",
                    ]
                )
                if style.get("transform", "").startswith("rotate(-90"):
                    commands.append(f"0 1 -1 0 {x:.3f} {y:.3f} Tm")
                    commands.append(f"{offset:.3f} 0 Td")
                else:
                    commands.append(f"1 0 0 1 {x + offset:.3f} {y:.3f} Tm")
                commands.extend([f"({plain_text}) Tj", "ET"])

        for child in element:
            draw(child, style)

    draw(root, {})
    content = "\n".join(commands).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:.3f} {height:.3f}] "
            "/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> "
            "/Contents 4 0 R >>"
        ).encode("ascii"),
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    payload = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(payload))
        payload.extend(f"{object_number} 0 obj\n".encode("ascii"))
        payload.extend(body)
        payload.extend(b"\nendobj\n")
    xref_offset = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    payload.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        payload.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    payload.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    output_path.write_bytes(payload)


def _profile_scatter_series(method_label: str) -> str | None:
    if method_label == "single:abstract":
        return "Monolithic"
    # Cluster result archives use labels such as ``multi:profile-robot`` while
    # the artifact-local runner uses the shorter ``multi:robot`` label.  Both
    # represent the decomposed/profile automata family.
    if method_label.startswith("multi:"):
        return "Decomposed"
    return None


def load_combined_scope_records(
    benchmark_dir: Path,
) -> tuple[list[dict[str, object]], list[Path]]:
    """Load analyzed training/testing records below one benchmark directory."""
    records: list[dict[str, object]] = []
    sources: list[Path] = []
    for result_path in sorted(benchmark_dir.rglob("planning_results.jsonl")):
        if result_path.parent == benchmark_dir:
            continue
        workload_scope = _workload_scope_from_experiment_dir(result_path.parent)
        if workload_scope is None:
            continue
        source_records: list[dict[str, object]] = []
        for line_number, line in enumerate(
            result_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(
                    f"{result_path}:{line_number}: expected a JSON object"
                )
            payload["workload_scope"] = (
                str(payload.get("workload_scope") or workload_scope)
            )
            source_records.append(payload)
        if source_records:
            sources.append(result_path)
            records.extend(source_records)
    if not records:
        raise ValueError(
            f"No analyzed training/testing planning_results.jsonl files under "
            f"{benchmark_dir}"
        )
    return records, sources


def _collect_scatter_points(
    records: list[dict[str, object]],
    heuristic: str,
    metric_key: str,
) -> list[dict[str, object]]:
    baselines = {
        (str(record.get("workload_scope") or ""), str(record["instance"])): record
        for record in records
        if str(record["method"]) == "baseline" and str(record["heuristic"]) == heuristic
    }
    points = []
    for record in records:
        if str(record["heuristic"]) != heuristic:
            continue
        method_label = str(record["method"])
        series = _profile_scatter_series(method_label)
        if series is None:
            continue
        baseline = baselines.get(
            (str(record.get("workload_scope") or ""), str(record["instance"]))
        )
        if baseline is None:
            continue

        def classify(run: dict[str, object]) -> tuple[str, float | None]:
            status = str(run.get("status", ""))
            if bool(run.get("solved")):
                value = run.get(metric_key)
                return "solved", None if value is None else float(value)
            if status.startswith("timeout"):
                return "timeout", None
            return "not solved", None

        baseline_status, baseline_value = classify(baseline)
        method_status, method_value = classify(record)
        if (
            (baseline_status == "solved" and baseline_value is None)
            or (method_status == "solved" and method_value is None)
        ):
            continue
        points.append(
            {
                "instance": str(record["instance"]),
                "heuristic": heuristic,
                "method": method_label,
                "series": series,
                "workload_scope": record.get("workload_scope"),
                "baseline_status": baseline_status,
                "baseline_value": baseline_value,
                "method_status": method_status,
                "method_value": method_value,
            }
        )
    return points


def _collect_monolithic_decomposed_scatter_points(
    records: list[dict[str, object]],
    heuristic: str,
    metric_key: str,
) -> list[dict[str, object]]:
    monolithic = {
        (str(record.get("workload_scope") or ""), str(record["instance"])): record
        for record in records
        if str(record["method"]) == "single:abstract"
        and str(record["heuristic"]) == heuristic
    }
    points = []
    for record in records:
        if (
            str(record["heuristic"]) != heuristic
            or _profile_scatter_series(str(record["method"])) != "Decomposed"
        ):
            continue
        monolithic_record = monolithic.get(
            (str(record.get("workload_scope") or ""), str(record["instance"]))
        )
        if monolithic_record is None:
            continue

        def classify(run: dict[str, object]) -> tuple[str, float | None]:
            status = str(run.get("status", ""))
            if bool(run.get("solved")):
                value = run.get(metric_key)
                return "solved", None if value is None else float(value)
            if status.startswith("timeout"):
                return "timeout", None
            return "not solved", None

        monolithic_status, monolithic_value = classify(monolithic_record)
        decomposed_status, decomposed_value = classify(record)
        if (
            (monolithic_status == "solved" and monolithic_value is None)
            or (decomposed_status == "solved" and decomposed_value is None)
        ):
            continue
        points.append(
            {
                "instance": str(record["instance"]),
                "heuristic": heuristic,
                "method": str(record["method"]),
                "series": "Decomposed",
                "workload_scope": record.get("workload_scope"),
                "baseline_status": monolithic_status,
                "baseline_value": monolithic_value,
                "method_status": decomposed_status,
                "method_value": decomposed_value,
            }
        )
    return points


def _format_exponent_tick(exponent: int) -> str:
    superscript = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return "10" + str(exponent).translate(superscript)


def _write_scatter_plot_svg(
    points: list[dict[str, object]],
    title: str,
    x_label: str,
    y_label: str,
    output_path: Path,
    *,
    x_tooltip_label: str = "baseline",
    y_tooltip_label: str = "method",
    show_series_legend: bool = True,
) -> None:
    width = 820
    height = 840
    margin_left = 90
    margin_right = 30
    margin_top = 70
    margin_bottom = 70
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    plot_left = margin_left
    plot_top = margin_top
    plot_bottom = plot_top + plot_height
    plot_right = plot_left + plot_width
    series_styles = {
        "Monolithic": {"marker": "circle", "color": "#0072B2"},
        "Decomposed": {"marker": "plus", "color": "#D55E00"},
    }
    background = "#ffffff"
    plot_background = "#ffffff"
    axis_color = "#555555"
    diagonal_color = "#777777"

    solved_values = [
        float(point["baseline_value"])
        for point in points
        if point["baseline_value"] is not None and float(point["baseline_value"]) > 0
    ]
    solved_values.extend(
        float(point["method_value"])
        for point in points
        if point["method_value"] is not None and float(point["method_value"]) > 0
    )

    if solved_values:
        solved_log_min = floor(log10(min(solved_values)))
        solved_log_max = log10(max(solved_values) * 1.05)
    else:
        solved_log_min = 0
        solved_log_max = 1
    if solved_log_max - solved_log_min < 0.25:
        solved_log_min -= 1
    solved_log_span = solved_log_max - solved_log_min
    tick_stride = max(1, ceil(solved_log_span / 8))
    tick_exponents = list(
        range(solved_log_min, floor(solved_log_max) + 1, tick_stride)
    )

    solved_band_fraction = 0.88
    status_gap_fraction = 0.06
    timeout_band_fraction = 0.03
    unsolvable_band_fraction = 0.03
    timeout_start = solved_band_fraction + status_gap_fraction
    unsolvable_start = timeout_start + timeout_band_fraction
    status_bands = (
        {
            "label": "TO",
            "start": timeout_start,
            "fraction": timeout_band_fraction,
            "fill": "#FDE68A",
            "stroke": "#92400E",
        },
        {
            "label": "UN",
            "start": unsolvable_start,
            "fraction": unsolvable_band_fraction,
            "fill": "#FCA5A5",
            "stroke": "#991B1B",
        },
    )

    def project_solved_value(value: float) -> float:
        clamped_value = max(float(value), 10.0**solved_log_min)
        solved_position = (
            log10(clamped_value) - solved_log_min
        ) / solved_log_span
        return min(max(solved_position, 0.0), 1.0) * solved_band_fraction

    def project_value(status: str, value: float | None) -> float:
        if status == "solved" and value is not None:
            return project_solved_value(value)
        if status == "timeout":
            return timeout_start + timeout_band_fraction / 2.0
        return unsolvable_start + unsolvable_band_fraction / 2.0

    def scale_x(value: float) -> float:
        return plot_left + value * plot_width

    def scale_y(value: float) -> float:
        return plot_bottom - value * plot_height

    def project_exponent(exponent: int) -> float:
        return (
            (exponent - solved_log_min)
            / solved_log_span
            * solved_band_fraction
        )

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>',
        'text { font-family: "DejaVu Sans", sans-serif; fill: #222; }',
        '.title { font-size: 22px; font-weight: 600; }',
        '.axis-label { font-size: 16px; font-weight: 600; }',
        '.tick { font-size: 12px; fill: #444; }',
        '.legend { font-size: 13px; }',
        '.note { font-size: 13px; fill: #555; }',
        '.band-label { font-size: 12px; font-weight: 600; fill: #444; }',
        '</style>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{background}" />',
        f'<text class="title" x="{width / 2}" y="36" text-anchor="middle">{_svg_escape(title)}</text>',
        f'<rect x="{plot_left}" y="{plot_top}" width="{plot_width}" height="{plot_height}" fill="{plot_background}" stroke="{axis_color}" stroke-width="1.2" />',
    ]

    for band in status_bands:
        band_start = float(band["start"])
        band_fraction = float(band["fraction"])
        band_x = scale_x(band_start)
        band_y_top = scale_y(band_start + band_fraction)
        band_y_bottom = scale_y(band_start)
        lines.append(
            f'<rect x="{band_x:.2f}" y="{plot_top}" '
            f'width="{band_fraction * plot_width:.2f}" height="{plot_height}" '
            f'fill="{band["fill"]}" fill-opacity="0.42" />'
        )
        lines.append(
            f'<rect x="{plot_left}" y="{band_y_top:.2f}" '
            f'width="{plot_width}" height="{band_y_bottom - band_y_top:.2f}" '
            f'fill="{band["fill"]}" fill-opacity="0.42" />'
        )

    for tick_exponent in tick_exponents:
        projected_tick = project_exponent(tick_exponent)
        x = scale_x(projected_tick)
        y = scale_y(projected_tick)
        tick_label = _format_exponent_tick(tick_exponent)
        lines.append(
            f'<text class="tick" x="{x:.2f}" y="{plot_bottom + 22}" text-anchor="middle">{tick_label}</text>'
        )
        lines.append(
            f'<text class="tick" x="{plot_left - 10}" y="{y + 4:.2f}" text-anchor="end">{tick_label}</text>'
        )

    for band in status_bands:
        special_value = float(band["start"]) + float(band["fraction"]) / 2.0
        special_label = str(band["label"])
        special_color = str(band["stroke"])
        x = scale_x(special_value)
        y = scale_y(special_value)
        lines.append(f'<line x1="{x:.2f}" y1="{plot_top}" x2="{x:.2f}" y2="{plot_bottom}" stroke="{special_color}" stroke-opacity="0.8" stroke-dasharray="4 4" />')
        lines.append(f'<line x1="{plot_left}" y1="{y:.2f}" x2="{plot_right}" y2="{y:.2f}" stroke="{special_color}" stroke-opacity="0.8" stroke-dasharray="4 4" />')
        lines.append(
            f'<text class="tick" x="{x:.2f}" y="{plot_bottom + 22}" '
            f'text-anchor="middle" style="fill:{special_color}">{special_label}</text>'
        )
        lines.append(
            f'<text class="tick" x="{plot_left - 10}" y="{y + 4:.2f}" '
            f'text-anchor="end" style="fill:{special_color}">{special_label}</text>'
        )

    # y = x reference under identical x/y scales.
    lines.append(
        f'<line x1="{plot_left}" y1="{scale_y(0):.2f}" '
        f'x2="{scale_x(solved_band_fraction):.2f}" '
        f'y2="{scale_y(solved_band_fraction):.2f}" '
        f'stroke="{diagonal_color}" stroke-dasharray="6 6" />'
    )

    for point in points:
        x_value = project_value(str(point["baseline_status"]), point["baseline_value"])
        y_value = project_value(str(point["method_status"]), point["method_value"])
        x = scale_x(x_value)
        y = scale_y(y_value)
        series = str(point["series"])
        marker = series_styles[series]["marker"]
        marker_color = series_styles[series]["color"]
        workload_scope = str(point.get("workload_scope") or "")
        point_name = str(point["instance"])
        if workload_scope:
            point_name = f"{workload_scope}/{point_name}"
        tooltip = (
            f'{point_name} | {point["heuristic"]} | {point["method"]} | '
            f'{x_tooltip_label}={point["baseline_status"]}'
        )
        if point["baseline_value"] is not None:
            tooltip += f' ({float(point["baseline_value"]):.3f})'
        tooltip += f' | {y_tooltip_label}={point["method_status"]}'
        if point["method_value"] is not None:
            tooltip += f' ({float(point["method_value"]):.3f})'
        if marker == "circle":
            lines.append(
                f'<circle data-series="{series}" cx="{x:.2f}" cy="{y:.2f}" r="4.8" '
                f'fill="none" stroke="{marker_color}" stroke-width="1.8">'
                f'<title>{_svg_escape(tooltip)}</title></circle>'
            )
        else:
            radius = 5.5
            lines.append(
                f'<g data-series="{series}" data-marker="plus" stroke="{marker_color}" '
                f'stroke-width="1.8" stroke-linecap="round">'
                f'<title>{_svg_escape(tooltip)}</title>'
                f'<line x1="{x - radius:.2f}" y1="{y:.2f}" '
                f'x2="{x + radius:.2f}" y2="{y:.2f}" />'
                f'<line x1="{x:.2f}" y1="{y - radius:.2f}" '
                f'x2="{x:.2f}" y2="{y + radius:.2f}" /></g>'
            )

    lines.append(
        f'<text class="axis-label" x="{plot_left + plot_width / 2}" y="{height - 28}" text-anchor="middle">'
        f'{_svg_escape(x_label)}</text>'
    )
    lines.append(
        f'<text class="axis-label" x="24" y="{plot_top + plot_height / 2}" text-anchor="middle" '
        f'transform="rotate(-90 24 {plot_top + plot_height / 2})">{_svg_escape(y_label)}</text>'
    )

    if show_series_legend:
        legend_x = plot_left + 18
        legend_y = plot_top + 62
        for idx, (series, style) in enumerate(series_styles.items()):
            x = legend_x + idx * 145
            y = legend_y
            marker_y = y - 4
            marker = style["marker"]
            marker_color = style["color"]
            if marker == "circle":
                lines.append(
                    f'<circle cx="{x}" cy="{marker_y}" r="5" fill="none" '
                    f'stroke="{marker_color}" stroke-width="1.8" />'
                )
            else:
                lines.append(
                    f'<g stroke="{marker_color}" stroke-width="1.8" stroke-linecap="round">'
                    f'<line x1="{x - 5}" y1="{marker_y}" x2="{x + 5}" y2="{marker_y}" />'
                    f'<line x1="{x}" y1="{marker_y - 5}" x2="{x}" y2="{marker_y + 5}" /></g>'
                )
            lines.append(
                f'<text class="legend" x="{x + 12}" y="{y}" dominant-baseline="middle">{series}</text>'
            )

    if not points:
        lines.append(
            f'<text class="note" x="{plot_left + plot_width / 2}" y="{plot_top + plot_height / 2}" '
            'text-anchor="middle">No shared solved pairs available.</text>'
        )

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _remove_scatter_plots(experiment_dir: Path) -> None:
    for extension in ("svg", "pdf"):
        for stale_plot in experiment_dir.glob(f"scatter_*_vs_baseline.{extension}"):
            stale_plot.unlink()
        for stale_plot in experiment_dir.glob(f"scatter_*_vs_monolithic.{extension}"):
            stale_plot.unlink()


def _scatter_scope_title(records: list[dict[str, object]]) -> str:
    scopes = sorted(
        {
            str(record.get("workload_scope") or "")
            for record in records
            if str(record.get("workload_scope") or "")
        },
        key=lambda scope: (
            0
            if scope.startswith("training")
            else 1
            if scope.startswith("testing")
            else 2,
            scope,
        ),
    )
    return " + ".join(
        scope.replace("__", " ").replace("_", " ").title()
        for scope in scopes
    )


def write_scatter_plots(
    records: list[dict[str, object]],
    experiment_dir: Path,
    *,
    title_prefix: str | None = None,
) -> list[str]:
    experiment_dir.mkdir(parents=True, exist_ok=True)
    _remove_scatter_plots(experiment_dir)

    heuristics = sorted(
        {
            str(record["heuristic"])
            for record in records
            if _profile_scatter_series(str(record.get("method", ""))) is not None
        }
    )
    plot_specs = []
    for heuristic in heuristics:
        heuristic_slug = re.sub(r"[^A-Za-z0-9_]+", "_", heuristic).strip("_")
        plot_specs.extend(
            [
                (
                    heuristic,
                    heuristic_slug,
                    "expanded_states",
                    "expanded_states",
                    "Expanded States",
                ),
                (
                    heuristic,
                    heuristic_slug,
                    "solve_wall_clock_seconds",
                    "time_taken",
                    "Solve Time",
                ),
                (
                    heuristic,
                    heuristic_slug,
                    "goal_depth",
                    "plan_length",
                    "Plan Length",
                ),
            ]
        )
    generated_files = []
    scope_title = _scatter_scope_title(records)
    for (
        heuristic,
        heuristic_slug,
        metric_key,
        metric_slug,
        metric_title,
    ) in plot_specs:
        points = _collect_scatter_points(records, heuristic, metric_key)
        output_path = (
            experiment_dir
            / f"scatter_{metric_slug}_{heuristic_slug}_monolithic_decomposed_vs_baseline.svg"
        )
        title = f"{metric_title} — {heuristic}"
        if title_prefix:
            title = f"{title_prefix} — {title}"
        if scope_title:
            title = f"{title} — {scope_title}"
        _write_scatter_plot_svg(
            points,
            title=title,
            x_label="Baseline",
            y_label="Monolithic/Decomposed",
            output_path=output_path,
        )
        pdf_path = output_path.with_suffix(".pdf")
        _write_scatter_plot_pdf(output_path, pdf_path)
        generated_files.extend((output_path.name, pdf_path.name))

    if any(part.lower() == "majsp" for part in experiment_dir.parts):
        for heuristic in heuristics:
            heuristic_slug = re.sub(r"[^A-Za-z0-9_]+", "_", heuristic).strip("_")
            for metric_key, metric_slug, metric_title in (
                ("expanded_states", "expanded_states", "Expanded States"),
                ("solve_wall_clock_seconds", "time_taken", "Solve Time"),
                ("goal_depth", "plan_length", "Plan Length"),
            ):
                points = _collect_monolithic_decomposed_scatter_points(
                    records,
                    heuristic,
                    metric_key,
                )
                if not points:
                    continue
                output_path = (
                    experiment_dir
                    / f"scatter_{metric_slug}_{heuristic_slug}_decomposed_vs_monolithic.svg"
                )
                title = (
                    f"{metric_title} — {heuristic} — "
                    "Monolithic vs Decomposed"
                )
                if title_prefix:
                    title = f"{title_prefix} — {title}"
                if scope_title:
                    title = f"{title} — {scope_title}"
                _write_scatter_plot_svg(
                    points,
                    title=title,
                    x_label="Monolithic",
                    y_label="Decomposed",
                    output_path=output_path,
                    x_tooltip_label="monolithic",
                    y_tooltip_label="decomposed",
                    show_series_legend=False,
                )
                pdf_path = output_path.with_suffix(".pdf")
                _write_scatter_plot_pdf(output_path, pdf_path)
                generated_files.extend((output_path.name, pdf_path.name))
    return generated_files


def main():
    args = build_parser().parse_args()
    experiment_dir = args.input_dir
    if args.combine_scopes:
        records, sources = load_combined_scope_records(experiment_dir)
        scatter_dir = experiment_dir / "scatter"
        generated_plot_files = write_scatter_plots(
            records,
            scatter_dir,
            title_prefix=experiment_dir.name,
        )
        (scatter_dir / "combined_scatter_manifest.json").write_text(
            json.dumps(
                {
                    "benchmark": experiment_dir.name,
                    "record_count": len(records),
                    "scopes": sorted(
                        {
                            str(record.get("workload_scope") or "")
                            for record in records
                        }
                    ),
                    "sources": [
                        source.relative_to(experiment_dir).as_posix()
                        for source in sources
                    ],
                    "generated_scatter_plots": generated_plot_files,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"Wrote {len(generated_plot_files)} combined scatter files under "
            f"{scatter_dir}"
        )
        return
    results_dir_arg = Path(args.results_dir)
    results_dir = results_dir_arg if results_dir_arg.is_absolute() else experiment_dir / results_dir_arg
    methods_manifest = json.loads((experiment_dir / "methods_manifest.json").read_text(encoding="utf-8"))
    methods = _merge_methods_with_local_discovery(methods_manifest["methods"], experiment_dir)
    methods = _merge_methods_with_training_manifest(methods, experiment_dir)
    automata_training_stats = load_automata_training_stats(methods, experiment_dir)
    records, skipped_tarballs = collect_records(results_dir, methods)
    workload_scope = _workload_scope_from_experiment_dir(experiment_dir)
    if workload_scope is not None:
        for record in records:
            record["workload_scope"] = workload_scope
    methods_ready = {
        label
        for label, payload in automata_training_stats.items()
        if payload is not None and bool(payload.get("automata_ready", False))
    }
    records = [
        record
        for record in records
        if str(record.get("method")) == "baseline" or str(record.get("method")) == "baseline_fd" or str(record.get("method")) in methods_ready
    ]
    summary = summarize(records, methods)

    (experiment_dir / "planning_results.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in summary["records"]),
        encoding="utf-8",
    )
    write_csv(summary["records"], experiment_dir / "planning_results.csv")
    write_method_comparison_csv(
        summary["per_heuristic_summary"],
        summary["overall_summary"],
        automata_training_stats,
        experiment_dir / "planning_method_comparison.csv",
    )
    rows, headers = build_method_comparison_rows(
        summary["per_heuristic_summary"],
        summary["overall_summary"],
        automata_training_stats,
    )
    write_table(
        rows,
        headers,
        experiment_dir / "planning_method_comparison.tsv",
        delimiter="\t",
    )
    if args.skip_scatter_plots:
        _remove_scatter_plots(experiment_dir)
        generated_plot_files = []
    else:
        generated_plot_files = write_scatter_plots(
            summary["records"], experiment_dir
        )
    (experiment_dir / "planning_summary.json").write_text(
        json.dumps(
            {
                "methods": methods,
                "automata_training_stats": automata_training_stats,
                "heuristics": summary["heuristics"],
                "generated_scatter_plots": generated_plot_files,
                "skipped_tarballs": skipped_tarballs,
                "skipped_comparisons": summary["skipped_comparisons"],
                "per_heuristic_summary": summary["per_heuristic_summary"],
                "overall_summary": summary["overall_summary"],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    if skipped_tarballs:
        print("Skipped unreadable tarballs:")
        for entry in skipped_tarballs:
            print(f"- {entry['tarball']}: {entry['reason']}")


if __name__ == "__main__":
    main()
