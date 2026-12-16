import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Dict

from unified_planning.io import ANMLReader

from abstract_traces_by_object_type import (
    build_abstract_trace_sets_by_profile,
    build_abstract_trace_sets_by_type,
    build_abstract_trace_sets_from_rows_by_profile,
    has_eligible_constant_actions,
    profile_label,
    write_dataset,
)
from profile_selection import (
    PROFILE_SELECTION_METHODS,
    PROFILE_SELECTION_METHOD_ALIASES,
    canonicalize_selector_name,
    select_profiles,
)
from profile_sets import PROFILE_FEATURE_ORDER, SINGLE_ABSTRACT_PROFILE, profile_digest
from positive_traces_strategy import WithoutPrefixes
from goal_trace_utils import TRACE_START_TOKEN
from trace_conversion_utils import (
    canonical_parameter_type,
    convert_ground_action_to_abstract_split_tokens,
    convert_ground_action_to_abstract_token,
    convert_ground_action_to_split_tokens,
    read_domain_symbols,
    split_trace,
)
from trace_sanitizer import TraceSanitizerFactory

from aalpy.learning_algs import run_RPNI
from aalpy.utils import save_automaton_to_file


SINGLE_METHODS = (
    "single_plain",
    "single_split",
    "single_abstract",
)
MULTI_METHOD_BASES = (
    "multi",
    "multi_abstract",
)


def save_automaton_metadata(
    output_path: Path,
    metadata: Dict[str, object],
) -> Path:
    payload = {
        "format": "automaton_metadata/v1",
        "metadata": metadata,
    }
    output_path = output_path.with_suffix(".json")
    output_path.write_text(__import__("json").dumps(payload, indent=2), encoding="utf-8")
    return output_path


def compute_pta_stats(positive_traces, negative_traces) -> dict[str, int]:
    state_ids_by_prefix = {tuple(): 0}
    next_state_id = 1
    transition_count = 0

    for trace in [*positive_traces, *negative_traces]:
        prefix = tuple()
        for token in trace:
            next_prefix = (*prefix, token)
            if next_prefix not in state_ids_by_prefix:
                state_ids_by_prefix[next_prefix] = next_state_id
                next_state_id += 1
                transition_count += 1
            prefix = next_prefix

    return {
        "pta_state_count": len(state_ids_by_prefix),
        "pta_transition_count": transition_count,
    }


def train_dfa_rpni_model_from_flat_traces(positive_traces, negative_traces, algorithm: str):
    pta_stats = compute_pta_stats(positive_traces, negative_traces)
    rpni_data = (
        [(tuple(trace), True) for trace in positive_traces]
        + [(tuple(trace), False) for trace in negative_traces]
    )
    model = run_RPNI(
        rpni_data,
        automaton_type="dfa",
        algorithm=algorithm,
        print_info=False,
    )
    if model is None:
        raise RuntimeError("RPNI could not learn a deterministic DFA from the flat converted dataset.")

    stats = {
        "state_count": len(model.states),
        "transition_count": sum(len(state.transitions) for state in model.states),
        "rpni_algorithm": algorithm,
        **pta_stats,
    }
    return model, stats

def save_dfa_rpni_model(model, output_path: Path) -> Path:
    save_automaton_to_file(model, path=output_path)
    return output_path.with_suffix(".dot")


def save_training_stats(output_path: Path, payload: Dict[str, object]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return output_path


def valid_existing_csv_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"the path '{path_str}' does not exists.")
    if path.suffix.lower() != ".csv":
        raise argparse.ArgumentTypeError(f"the path '{path_str}' must be a CSV file.")
    return path


def valid_existing_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"the path '{path_str}' does not exists.")
    return path


def valid_existing_dir(path_str: str) -> Path:
    path = Path(path_str)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"the path '{path_str}' does not exists.")
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"the path '{path_str}' must be a directory.")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input-dir",
        dest="experiment_dir",
        type=valid_existing_dir,
        required=True,
        help="Experiment directory containing the inputs.",
    )
    parser.add_argument(
        "--method",
        required=True,
        help=(
            "Automaton variant to train. Single variants use fixed names such as "
            "'single_plain'. Multi variants can encode the profile selector "
            "in the method name, for example 'multi-action', "
            "'multi-action-goals', or "
            "'multi-action-compact-no-neg-goals-init-int-const-actions'."
        ),
    )
    parser.add_argument(
        "--rpni_algorithm",
        choices=("gsm", "classic"),
        default="gsm",
        help="RPNI backend to use.",
    )
    parser.add_argument(
        "--flip-acceptance",
        dest="flip_acceptance",
        action="store_true",
        default=True,
        help="Swap accepted and rejected traces before exporting the dataset and training. Enabled by default.",
    )
    parser.add_argument(
        "--no-flip-acceptance",
        dest="flip_acceptance",
        action="store_false",
        help="Disable acceptance flipping.",
    )
    parser.add_argument(
        "--include-positive-prefixes",
        dest="include_positive_prefixes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include prefixes of the converted or abstracted positive traces, including the empty trace. Enabled by default.",
    )
    parser.add_argument(
        "--abstract-other-objects",
        action="store_true",
        help="For multi training: abstract non-focus parameters too.",
    )
    parser.add_argument(
        "--tuple-profile",
        action="append",
        default=[],
        help=(
            "For multi training: add an explicit ordered tuple profile such as 'waypoint,waypoint' "
            "or 'rover,waypoint,waypoint'. Can be combined with selector methods."
        ),
    )
    parser.add_argument(
        "--profiles-only",
        action="store_true",
        help=(
            "For multi training: use only the explicit --tuple-profile values instead "
            "of adding the default unary profiles."
        ),
    )
    parser.add_argument(
        "--profile-set-name",
        default=None,
        help=(
            "Stable user-defined profile-set name. Multi outputs are written as "
            "multi-profile-<name>; single_abstract records the name as provenance."
        ),
    )
    parser.add_argument(
        "--profile-config-digest",
        default=None,
        help="SHA-256 digest of the resolved user-defined profile set.",
    )
    parser.add_argument(
        "--include-goals-init-prefixes",
        dest="requested_goals_init_prefixes",
        action="store_true",
        help="For a user profile set: include both goal and initial-state prefixes.",
    )
    parser.add_argument(
        "--compact-init-prefixes",
        dest="requested_compact_init_prefixes",
        action="store_true",
        help="For a user profile set with goals/init: compact its initial-state prefixes.",
    )
    parser.add_argument(
        "--drop-negative-init-predicates",
        dest="requested_drop_negative_init_predicates",
        action="store_true",
        help="For a user profile set with goals/init: omit negative initial predicates.",
    )
    parser.add_argument(
        "--include-constant-actions",
        dest="requested_constant_actions",
        action="store_true",
        help="For a user profile set: include eligible constant actions in every profile.",
    )
    parser.add_argument(
        "--profile-selector",
        action="append",
        default=[],
        choices=tuple(sorted(PROFILE_SELECTION_METHODS)),
        help=(
            "For multi training: apply a profile-selection method. "
            "Can be passed multiple times; resulting profiles are unioned with --tuple-profile."
        ),
    )
    refinement_group = parser.add_mutually_exclusive_group()
    refinement_group.add_argument(
        "--refine-negatives-tsbt",
        action="store_true",
        help="Refine negative traces using true-shortest-bad-traces preprocessing before learning.",
    )
    refinement_group.add_argument(
        "--refine-negatives-oplen",
        action="store_true",
        help="Refine negative traces by cutting them to the optimal-plan length before learning.",
    )
    parser.add_argument(
        "--positive-trace-relaxation",
        type=float,
        default=0.0,
        help=(
            "Allow solved traces up to this fractional slack over the per-instance base length. "
            "By default the base is the shortest solved RL trace; with --planner-traces it becomes the "
            "maximum of the shortest solved RL trace and the maximum planner-trace length for that instance. "
            "Default: 0.0."
        ),
    )
    parser.add_argument(
        "--keep-all-positive-traces",
        action="store_true",
        help=(
            "Keep every solved trace as positive, bypassing the per-instance positive-length filter. "
            "When enabled, --positive-trace-relaxation is ignored for positive-trace selection."
        ),
    )
    parser.add_argument(
        "--planner-traces",
        type=valid_existing_csv_path,
        default=None,
        help=(
            "Optional CSV with columns problem_id,trace containing additional solved planner traces. "
            "These traces are appended as positives, and their per-instance maximum length is combined with "
            "the shortest solved RL trace via max(...) to define the positive-length filter and negative cutoff, "
            "with --positive-trace-relaxation applied on top."
        ),
    )
    parser.add_argument(
        "--add-integer-monitor",
        action="store_true",
        help="Include integer pseudo-type profiles for multi-abstract training.",
    )
    parser.add_argument(
        "--negative-traces",
        type=int,
        default=None,
        help=(
            "Reservoir-sample at most this many negative rows from the input CSV while keeping all positive rows. "
            "Sampling is performed as a streaming pre-pass before training. Disabled by default."
        ),
    )
    return parser


def _normalize_bool_field(value: object) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes"}


def _sample_input_dataset_rows(
    source_csv: Path,
    output_csv: Path,
    *,
    negative_limit: int,
) -> dict[str, int]:
    if negative_limit < 0:
        raise ValueError("negative_limit must be non-negative.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temp_output_csv = output_csv.with_suffix(output_csv.suffix + ".tmp")
    sampled_negative_rows: list[dict[str, object]] = []
    positive_row_count = 0
    negative_row_count_seen = 0
    negative_row_count_written = 0
    total_row_count = 0

    with source_csv.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV has no header: {source_csv}")
        fieldnames = [fieldname.strip() for fieldname in reader.fieldnames]
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"Input CSV has duplicate columns after trimming whitespace: {source_csv}")
        missing_fields = {"problem_id", "solved", "trace"} - set(fieldnames)
        if missing_fields:
            raise ValueError(
                f"Input CSV is missing required columns {sorted(missing_fields)}: {source_csv}"
            )

        with temp_output_csv.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()

            for raw_row in reader:
                total_row_count += 1
                row = {
                    key.strip(): (value if value is not None else "")
                    for key, value in raw_row.items()
                    if key is not None
                }
                if _normalize_bool_field(row.get("solved")):
                    writer.writerow(row)
                    positive_row_count += 1
                    continue

                negative_row_count_seen += 1
                if negative_limit == 0:
                    continue
                if len(sampled_negative_rows) < negative_limit:
                    sampled_negative_rows.append(row)
                    continue

                replacement_index = random.randrange(negative_row_count_seen)
                if replacement_index < negative_limit:
                    sampled_negative_rows[replacement_index] = row

            for row in sampled_negative_rows:
                writer.writerow(row)
                negative_row_count_written += 1

    temp_output_csv.replace(output_csv)
    return {
        "input_total_row_count": total_row_count,
        "input_positive_row_count": positive_row_count,
        "input_negative_row_count": negative_row_count_seen,
        "sampled_negative_row_count": negative_row_count_written,
        "output_total_row_count": positive_row_count + negative_row_count_written,
    }


def _resolve_save_path(save_path: Path) -> Path:
    if save_path.exists() and save_path.is_dir():
        output_dir = save_path
    elif save_path.suffix:
        output_dir = save_path.with_suffix("")
    else:
        output_dir = save_path
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / "automaton"


def _resolve_multi_automata_root(save_path: Path) -> Path:
    if save_path.exists() and save_path.is_dir():
        return save_path
    if save_path.suffix:
        return save_path.with_suffix("")
    return save_path


def _resolve_experiment_inputs(experiment_dir: Path) -> tuple[Path, Path, Path | None]:
    config_candidates = (
        experiment_dir / "configuration.json",
        experiment_dir / "configurations.json",
    )
    dataset_candidates = (
        experiment_dir / "traces.csv",
        experiment_dir / "database_traces.csv",
    )
    domain_path = experiment_dir / "domain.anml"

    config_path = next((candidate for candidate in config_candidates if candidate.exists()), None)
    dataset_path = next((candidate for candidate in dataset_candidates if candidate.exists()), None)
    if dataset_path is None:
        raise FileNotFoundError(
            f"Expected traces CSV in '{experiment_dir}'. Tried: "
            + ", ".join(candidate.name for candidate in dataset_candidates)
        )

    if not domain_path.exists():
        raise FileNotFoundError(f"Expected domain file '{domain_path.name}' in '{experiment_dir}'.")

    return dataset_path, domain_path, config_path


def _sanitize_variant_component(value: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in {"_", "-"} else "_"
        for character in value.strip().lower()
    ).strip("_")
    return cleaned or "custom"


def _canonical_method_selector_name(selector_name: str) -> str:
    return canonicalize_selector_name(selector_name)


def _parse_multi_method(method_name: str) -> tuple[str, str | None, bool, bool, bool, bool, bool, bool]:
    include_goals = False
    include_init = False
    compact_init_prefixes = False
    drop_negative_init_predicates = False
    include_integer_monitor = False
    include_constant_actions = False
    normalized_method_name = method_name
    if normalized_method_name.endswith("-const-actions"):
        include_constant_actions = True
        normalized_method_name = normalized_method_name[: -len("-const-actions")]
    if normalized_method_name.endswith("-int"):
        include_integer_monitor = True
        normalized_method_name = normalized_method_name[: -len("-int")]
    if normalized_method_name.endswith("-compact-no-neg-goals-init"):
        include_goals = True
        include_init = True
        compact_init_prefixes = True
        drop_negative_init_predicates = True
        normalized_method_name = normalized_method_name[: -len("-compact-no-neg-goals-init")]
    elif normalized_method_name.endswith("-compact-goals-init"):
        include_goals = True
        include_init = True
        compact_init_prefixes = True
        drop_negative_init_predicates = False
        normalized_method_name = normalized_method_name[: -len("-compact-goals-init")]
    elif normalized_method_name.endswith("-goals-init-compact-no-neg"):
        include_goals = True
        include_init = True
        compact_init_prefixes = True
        drop_negative_init_predicates = True
        normalized_method_name = normalized_method_name[: -len("-goals-init-compact-no-neg")]
    elif normalized_method_name.endswith("-goals-init-compact"):
        include_goals = True
        include_init = True
        compact_init_prefixes = True
        drop_negative_init_predicates = False
        normalized_method_name = normalized_method_name[: -len("-goals-init-compact")]
    elif normalized_method_name.endswith("-goals-init"):
        include_goals = True
        include_init = True
        normalized_method_name = normalized_method_name[: -len("-goals-init")]
    elif normalized_method_name.endswith("-goals"):
        include_goals = True
        normalized_method_name = normalized_method_name[: -len("-goals")]
    for base_method in sorted(MULTI_METHOD_BASES, key=len, reverse=True):
        if normalized_method_name == base_method:
            return (
                base_method,
                None,
                include_goals,
                include_init,
                compact_init_prefixes,
                drop_negative_init_predicates,
                include_integer_monitor,
                include_constant_actions,
            )
        prefix = f"{base_method}-"
        if normalized_method_name.startswith(prefix):
            selector_name = _canonical_method_selector_name(normalized_method_name[len(prefix):].strip())
            if not selector_name:
                raise ValueError(f"Missing profile selector suffix in method '{method_name}'.")
            return (
                base_method,
                selector_name,
                include_goals,
                include_init,
                compact_init_prefixes,
                drop_negative_init_predicates,
                include_integer_monitor,
                include_constant_actions,
            )
    raise ValueError(
        f"Unknown method '{method_name}'. Supported single methods: {', '.join(SINGLE_METHODS)}. "
        f"Supported multi bases: {', '.join(MULTI_METHOD_BASES)}."
    )


def _resolve_multi_method_variant(
    method_name: str,
    profile_selectors: list[str],
    tuple_profiles: list[str],
    *,
    profiles_only: bool = False,
    profile_set_name: str | None = None,
) -> tuple[str, str, list[str], bool, bool, bool, bool, bool, bool]:
    (
        base_method,
        method_selector,
        include_goals,
        include_init,
        compact_init_prefixes,
        drop_negative_init_predicates,
        include_integer_monitor,
        include_constant_actions,
    ) = _parse_multi_method(method_name)
    canonical_base_method = "multi" if base_method in {"multi", "multi_abstract"} else base_method
    if profiles_only and method_selector is not None:
        raise ValueError(
            f"Method '{method_name}' encodes profile selector '{method_selector}', "
            "which conflicts with --profiles-only."
        )
    if profiles_only and profile_selectors:
        raise ValueError("--profiles-only cannot be combined with --profile-selector.")
    if profiles_only and not tuple_profiles:
        raise ValueError("--profiles-only requires at least one --tuple-profile.")
    if profile_set_name and not profiles_only:
        raise ValueError("--profile-set-name for multi training requires --profiles-only.")
    if include_integer_monitor and base_method not in {"multi", "multi_abstract"}:
        raise ValueError(
            f"Method '{method_name}' uses the '-int' suffix, but integer monitors are only supported "
            "for multi methods."
        )
    resolved_selectors = list(profile_selectors)
    if method_selector is not None:
        method_selector = _canonical_method_selector_name(method_selector)
        if method_selector not in PROFILE_SELECTION_METHODS:
            raise ValueError(
                f"Unknown profile selector '{method_selector}' in method '{method_name}'. "
                f"Available selectors: {', '.join(sorted(PROFILE_SELECTION_METHODS))}."
            )
        resolved_selectors = [_canonical_method_selector_name(entry) for entry in resolved_selectors]
        if resolved_selectors and resolved_selectors != [method_selector]:
            raise ValueError(
                f"Method '{method_name}' encodes profile selector '{method_selector}', which conflicts with "
                f"--profile-selector {resolved_selectors}."
            )
        resolved_selectors = [method_selector]
    else:
        resolved_selectors = [_canonical_method_selector_name(entry) for entry in resolved_selectors]
    if not resolved_selectors and not profiles_only:
        resolved_selectors = ["unary"]

    if profile_set_name:
        variant_parts = [
            canonical_base_method,
            "profile",
            _sanitize_variant_component(profile_set_name),
        ]
    else:
        variant_parts = [canonical_base_method]
        if method_selector is not None:
            variant_parts.append(_sanitize_variant_component(method_selector))
        elif profile_selectors:
            variant_parts.append("__".join(_sanitize_variant_component(entry) for entry in resolved_selectors))
        if tuple_profiles:
            profile_slug_source = "__".join(sorted(tuple_profiles))
            profile_slug = hashlib.sha1(profile_slug_source.encode("utf-8")).hexdigest()[:10]
            variant_parts.append(f"profiles-{profile_slug}")
    if include_init:
        if compact_init_prefixes:
            suffix = "compact-no-neg-goals-init" if drop_negative_init_predicates else "compact-goals-init"
        else:
            suffix = "goals-init"
        variant_parts.append(suffix)
    elif include_goals:
        variant_parts.append("goals")
    if include_integer_monitor:
        variant_parts.append("int")
    if include_constant_actions:
        variant_parts.append("const-actions")
    variant_name = "-".join(variant_parts)
    return (
        canonical_base_method,
        variant_name,
        resolved_selectors,
        include_goals,
        include_init,
        compact_init_prefixes,
        drop_negative_init_predicates,
        include_integer_monitor,
        include_constant_actions,
    )


def _flip_samples(positive_samples, negative_samples, metadata):
    flipped_positive = negative_samples
    flipped_negative = positive_samples
    flipped_metadata = {
        **metadata,
        "positive_count": len(flipped_positive),
        "negative_count": len(flipped_negative),
        "acceptance_flipped": True,
    }
    return flipped_positive, flipped_negative, flipped_metadata


def _ensure_repeated_type_selector_adds_non_unary_profiles(
    method_name: str,
    selector_names: list[str],
    selected_profiles: list[tuple[str, ...]],
) -> None:
    if "repeated" not in selector_names:
        return
    if any(len(profile) > 1 for profile in selected_profiles):
        return
    raise ValueError(
        f"Method '{method_name}' selected only unary profiles for "
        "'repeated'. This would duplicate the unary run, "
        "so training is aborted."
    )


def _normalize_conflicting_flat_traces(positive_traces, negative_traces):
    positive_unique = set(positive_traces)
    negative_unique = set(negative_traces)
    conflicting = positive_unique & negative_unique
    filtered_negative = negative_unique - conflicting
    filtered_positive = sorted(positive_unique, key=lambda current: (len(current), current))
    filtered_negative = sorted(filtered_negative, key=lambda current: (len(current), current))
    stats = {
        "conflicting_trace_count": len(conflicting),
        "dropped_negative_trace_count": len(conflicting),
    }
    return filtered_positive, filtered_negative, stats


def _build_multi_automata_flat_traces(rows, *, include_positive_prefixes: bool, protect_state_prefixes: bool = False):
    positive_unique = set()
    negative_unique = set()

    for row in rows:
        trace_value = row["trace"]
        if not trace_value:
            continue
        trace = split_trace(str(trace_value))
        if not trace:
            continue
        if row["solved"]:
            positive_unique.add(trace)
            continue
        negative_unique.add(trace)

    if include_positive_prefixes:
        positive_unique = set(_add_positive_prefixes(positive_unique))
    if protect_state_prefixes:
        positive_unique = set(_add_state_prefixes(positive_unique))

    filtered_positive, filtered_negative, conflict_stats = _normalize_conflicting_flat_traces(
        positive_unique,
        negative_unique,
    )
    stats = {
        "conflicting_abstract_trace_count": conflict_stats["conflicting_trace_count"],
        "dropped_negative_trace_count": conflict_stats["dropped_negative_trace_count"],
        "positive_full_trace_count": len(positive_unique),
        "positive_example_count": len(filtered_positive),
        "state_prefixes_protected": protect_state_prefixes,
    }
    return filtered_positive, filtered_negative, stats


def _print_flat_trace_stats(metadata):
    print(f"number of total positive traces is : {metadata['positive_count']}")
    print(f"number of total negative traces is : {metadata['negative_count']}")
    print(f"distinct tokens: {metadata['distinct_token_count']}")
    if "planner_trace_unique_count_raw" in metadata:
        print(
            "planner traces raw/used/dropped : "
            f"{metadata['planner_trace_unique_count_raw']}/"
            f"{metadata['planner_trace_unique_count_used']}/"
            f"{metadata['planner_trace_unique_count_dropped_due_to_length']}"
        )
        print(
            "rl positives raw/used/dropped : "
            f"{metadata['rl_positive_unique_count_raw']}/"
            f"{metadata['rl_positive_unique_count_used']}/"
            f"{metadata['rl_positive_unique_count_dropped_due_to_length']}"
        )


def convert_trace_for_dfa(
    trace,
    *,
    split_ground_actions: bool,
    abstract_ground_actions: bool,
    object_type_by_name: dict[str, str],
    action_parameter_types: dict[str, list[str]],
):
    converted_trace = []
    for action_str in trace:
        if split_ground_actions and abstract_ground_actions:
            converted_trace.extend(
                convert_ground_action_to_abstract_split_tokens(
                    action_str,
                    object_type_by_name=object_type_by_name,
                    action_parameter_types=action_parameter_types,
                )
            )
        elif split_ground_actions:
            converted_trace.extend(
                convert_ground_action_to_split_tokens(
                    action_str,
                    object_type_by_name=object_type_by_name,
                    action_parameter_types=action_parameter_types,
                )
            )
        elif abstract_ground_actions:
            converted_trace.append(
                convert_ground_action_to_abstract_token(
                    action_str,
                    object_type_by_name=object_type_by_name,
                    action_parameter_types=action_parameter_types,
                )
            )
        else:
            converted_trace.append(action_str)
    return tuple(converted_trace)


def _build_preprocessed_trace_sets(args):
    factory = TraceSanitizerFactory(
        args.path_to_dataset_traces,
        args.path_to_configuration_file,
        positive_trace_relaxation=args.positive_trace_relaxation,
        keep_all_positive_traces=args.keep_all_positive_traces,
        planner_traces_path=args.planner_traces,
    )
    positive_sanitizer = factory.with_strategy(WithoutPrefixes())

    negative_sanitizer = positive_sanitizer
    if args.refine_negatives_tsbt:
        if args.path_to_configuration_file is None:
            raise ValueError("--refine-negatives-tsbt requires configuration.json/configurations.json.")
        from trace_sanitizer_decorator import TraceSanitizerRefinedNegativesWrtTSBT
        negative_sanitizer = TraceSanitizerRefinedNegativesWrtTSBT(factory, args.path_to_configuration_file)
    elif args.refine_negatives_oplen:
        from trace_sanitizer_decorator import TraceSanitizerRefinedNegativesWrtOpLen
        negative_sanitizer = TraceSanitizerRefinedNegativesWrtOpLen(factory)

    positive_traces = set(positive_sanitizer.all_positive_traces)
    negative_traces = set(negative_sanitizer.negative_traces) - positive_traces

    positive_raw = sorted(positive_traces, key=lambda current: (len(current), current))
    negative_raw = sorted(negative_traces, key=lambda current: (len(current), current))
    return positive_raw, negative_raw, dict(factory._wrapped.trace_source_stats)


def _load_problem_data_by_id(config_path: Path) -> tuple[dict[int, dict[object, object]], dict[int, list[object]]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    problems_config = config["problems_config"]
    module = importlib.import_module(problems_config["problem_package"])
    problem_params = [
        tuple(parameter) if isinstance(parameter, list) else parameter
        for parameter in problems_config["problem_params"]
    ]
    problems_generator = getattr(module, problems_config["problem_class"])(*problem_params)
    initial_values_by_problem = {}
    goals_by_problem = {}
    for problem_id, (initial_values, _, goals) in enumerate(problems_generator.get_problems()):
        initial_values_by_problem[problem_id] = dict(initial_values)
        goals_by_problem[problem_id] = list(goals)
    return initial_values_by_problem, goals_by_problem


def _load_problem_data_by_experiment_dir(
    experiment_dir: Path,
    config_path: Path | None,
) -> tuple[dict[int, dict[object, object]], dict[int, list[object]]]:
    del experiment_dir
    if config_path is None:
        raise FileNotFoundError(
            "Goal/init-prefix methods require configuration.json or configurations.json "
            "in the experiment directory."
        )
    return _load_problem_data_by_id(config_path)


def _validate_problem_data_coverage(
    rows: list[dict[str, object]],
    *,
    problem_initial_values_by_id: dict[int, dict[object, object]] | None,
    problem_goals_by_id: dict[int, list[object]] | None,
    include_init_prefixes: bool,
    include_goal_prefixes: bool,
) -> None:
    trace_problem_ids = {int(row["problem_id"]) for row in rows}
    missing_initial_values = (
        trace_problem_ids - set(problem_initial_values_by_id or {})
        if include_init_prefixes
        else set()
    )
    missing_goals = (
        trace_problem_ids - set(problem_goals_by_id or {})
        if include_goal_prefixes
        else set()
    )
    missing_problem_ids = missing_initial_values | missing_goals
    if not missing_problem_ids:
        return

    available_problem_ids = set(problem_initial_values_by_id or {}) | set(problem_goals_by_id or {})
    missing_text = ", ".join(str(problem_id) for problem_id in sorted(missing_problem_ids))
    raise ValueError(
        "Goal/init-prefix training cannot augment every trace: "
        f"the trace dataset references {len(trace_problem_ids)} problem IDs, but the "
        f"configuration generated metadata for {len(available_problem_ids)} problem IDs. "
        f"Missing problem IDs: {missing_text}. "
        "Use the configuration that generated the trace dataset."
    )


def _load_problem_data_by_id_from_instance_set(
    experiment_dir: Path,
) -> tuple[dict[int, dict[object, object]], dict[int, list[object]]] | None:
    instances_root = experiment_dir / "instances_sets"
    if not instances_root.exists():
        return None

    anml_dirs = []
    for set_dir in sorted(instances_root.glob("set_*")):
        planning_testing_dir = set_dir / "planning_testing_set"
        if planning_testing_dir.exists():
            anml_dirs.append(planning_testing_dir)
            continue
        testing_dir = set_dir / "testing_set"
        if testing_dir.exists():
            anml_dirs.append(testing_dir)

    if not anml_dirs:
        return None

    problem_pattern = re.compile(r"problem_(\d+)\.anml$")
    reader = ANMLReader()
    initial_values_by_problem: dict[int, dict[object, object]] = {}
    goals_by_problem: dict[int, list[object]] = {}

    for anml_dir in anml_dirs:
        allowed_problem_ids = None
        training_filter_path = anml_dir.parent / "training_set.txt"
        if training_filter_path.exists():
            allowed_problem_ids = {
                int(line.strip())
                for line in training_filter_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
        for problem_path in sorted(anml_dir.glob("problem_*.anml")):
            match = problem_pattern.match(problem_path.name)
            if match is None:
                continue
            problem_id = int(match.group(1))
            if allowed_problem_ids is not None and problem_id not in allowed_problem_ids:
                continue
            problem = reader.parse_problem(str(problem_path))
            assert len(problem.timed_goals) == 0, "Timed Goals not supported"
            initial_values_by_problem[problem_id] = dict(problem.initial_values)
            goals_by_problem[problem_id] = list(problem.goals)

    if not initial_values_by_problem and not goals_by_problem:
        return None
    return initial_values_by_problem, goals_by_problem


def _build_preprocessed_rows(args) -> tuple[list[dict[str, object]], dict[str, object]]:
    factory = TraceSanitizerFactory(
        args.path_to_dataset_traces,
        args.path_to_configuration_file,
        positive_trace_relaxation=args.positive_trace_relaxation,
        keep_all_positive_traces=args.keep_all_positive_traces,
        planner_traces_path=args.planner_traces,
    )
    positive_sanitizer = factory.with_strategy(WithoutPrefixes())

    negative_sanitizer = positive_sanitizer
    if args.refine_negatives_tsbt:
        if args.path_to_configuration_file is None:
            raise ValueError("--refine-negatives-tsbt requires configuration.json/configurations.json.")
        from trace_sanitizer_decorator import TraceSanitizerRefinedNegativesWrtTSBT

        negative_sanitizer = TraceSanitizerRefinedNegativesWrtTSBT(factory, args.path_to_configuration_file)
    elif args.refine_negatives_oplen:
        from trace_sanitizer_decorator import TraceSanitizerRefinedNegativesWrtOpLen

        negative_sanitizer = TraceSanitizerRefinedNegativesWrtOpLen(factory)

    rows = []
    for problem_id, traces in positive_sanitizer.positive_traces_by_problem.items():
        for index, trace in enumerate(sorted(traces, key=lambda current: (len(current), current))):
            rows.append(
                {
                    "episode": "",
                    "problem_id": int(problem_id),
                    "solved": True,
                    "source_trace_id": f"positive:{problem_id}:{index}",
                    "trace": trace,
                }
            )
    for problem_id, traces in negative_sanitizer.negative_traces_by_problem.items():
        for index, trace in enumerate(sorted(traces, key=lambda current: (len(current), current))):
            rows.append(
                {
                    "episode": "",
                    "problem_id": int(problem_id),
                    "solved": False,
                    "source_trace_id": f"negative:{problem_id}:{index}",
                    "trace": trace,
                }
            )
    return rows, dict(factory._wrapped.trace_source_stats)


def _save_multi_automata_summary(output_path: Path, summary: dict[str, object]) -> Path:
    summary_copy = json.loads(json.dumps(summary))
    base_dir = output_path.parent
    for entry in (summary_copy.get("automata") or {}).values():
        for key in ("abstract_csv", "metadata_json", "dataset_json", "dot_path"):
            raw_path = entry.get(key)
            if not raw_path:
                continue
            path = Path(raw_path)
            resolved_path = path if path.is_absolute() else (Path.cwd() / path).resolve()
            try:
                entry[key] = os.path.relpath(resolved_path, base_dir.resolve())
            except ValueError:
                entry[key] = str(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary_copy, indent=2), encoding="utf-8")
    return output_path


def _add_positive_prefixes(positive_traces):
    positive_with_prefixes = set(positive_traces)
    positive_with_prefixes.add(tuple())
    for trace in positive_traces:
        for prefix_length in range(1, len(trace)):
            positive_with_prefixes.add(trace[:prefix_length])
    return sorted(positive_with_prefixes, key=lambda current: (len(current), current))


def _add_state_prefixes(positive_traces):
    positive_with_state_prefixes = set(positive_traces)
    for trace in positive_traces:
        if TRACE_START_TOKEN not in trace:
            continue
        trace_start_index = trace.index(TRACE_START_TOKEN)
        for prefix_length in range(1, trace_start_index + 1):
            positive_with_state_prefixes.add(trace[:prefix_length])
    return sorted(positive_with_state_prefixes, key=lambda current: (len(current), current))


def _add_positive_prefix_rows(rows):
    prefix_rows = []
    seen_prefixes = set()
    for row in rows:
        if not row["solved"]:
            continue
        trace = tuple(row["trace"])
        for prefix_length in range(1, len(trace)):
            prefix_trace = trace[:prefix_length]
            dedupe_key = (int(row["problem_id"]), prefix_trace)
            if dedupe_key in seen_prefixes:
                continue
            seen_prefixes.add(dedupe_key)
            prefix_rows.append(
                {
                    "episode": row["episode"],
                    "problem_id": int(row["problem_id"]),
                    "solved": True,
                    "source_trace_id": f"{row['source_trace_id']}:prefix:{prefix_length}",
                    "trace": prefix_trace,
                }
            )
    return [*rows, *prefix_rows]


def _resolve_row_conflicts(rows):
    positive_traces = {tuple(row["trace"]) for row in rows if row["solved"]}
    filtered_rows = []
    for row in rows:
        trace = tuple(row["trace"])
        if not row["solved"] and trace in positive_traces:
            continue
        filtered_rows.append(row)
    return filtered_rows


def _prepare_rows_before_state_augmentation(rows, *, include_positive_prefixes: bool):
    prepared_rows = list(rows)
    if include_positive_prefixes:
        prepared_rows = _add_positive_prefix_rows(prepared_rows)
    return _resolve_row_conflicts(prepared_rows)


def _build_output_rows_from_flat_traces(positive_traces, negative_traces, object_type: str):
    rows = []
    for index, trace in enumerate(positive_traces):
        rows.append(
            {
                "episode": "",
                "problem_id": -1,
                "solved": True,
                "source_trace_id": f"positive:{index}",
                "focus_type": object_type,
                "focus_object": "",
                "trace": "|".join(trace),
            }
        )
    for index, trace in enumerate(negative_traces):
        rows.append(
            {
                "episode": "",
                "problem_id": -1,
                "solved": False,
                "source_trace_id": f"negative:{index}",
                "focus_type": object_type,
                "focus_object": "",
                "trace": "|".join(trace),
            }
        )
    return rows


def _train_multi_profile_worker(payload: dict[str, object]) -> dict[str, object] | None:
    profile = tuple(payload["profile"])
    object_type = profile_label(profile)
    include_goal_prefixes = bool(payload["include_goal_prefixes"])
    include_init_prefixes = bool(payload["include_init_prefixes"])
    compact_init_prefixes = bool(payload.get("compact_init_prefixes", False))
    drop_negative_init_predicates = bool(payload.get("drop_negative_init_predicates", False))
    include_constant_actions = bool(payload.get("include_constant_actions", False))
    include_integer_profiles = bool(payload.get("include_integer_profiles", False))

    if include_goal_prefixes or include_init_prefixes:
        datasets_by_type = build_abstract_trace_sets_from_rows_by_profile(
            payload["rows"],
            profiles=[profile],
            object_type_labels=payload["object_type_labels"],
            action_parameter_types=payload["action_parameter_types"],
            object_type_by_name=payload["object_type_by_name"],
            drop_wildcards=True,
            abstract_other_objects=bool(payload["abstract_other_objects"]),
            problem_initial_values_by_id=payload["problem_initial_values_by_id"] if include_init_prefixes else None,
            problem_goals_by_id=payload["problem_goals_by_id"] if include_goal_prefixes else None,
            compact_init_prefixes=compact_init_prefixes,
            drop_negative_init_predicates=drop_negative_init_predicates,
            include_constant_actions=include_constant_actions,
            include_integer_profiles=include_integer_profiles,
        )
    else:
        datasets_by_type = build_abstract_trace_sets_by_profile(
            payload["positive_raw"],
            payload["negative_raw"],
            profiles=[profile],
            object_type_labels=payload["object_type_labels"],
            action_parameter_types=payload["action_parameter_types"],
            object_type_by_name=payload["object_type_by_name"],
            drop_wildcards=True,
            abstract_other_objects=bool(payload["abstract_other_objects"]),
            include_constant_actions=include_constant_actions,
            include_integer_profiles=include_integer_profiles,
        )

    dataset = datasets_by_type.get(object_type)
    if not dataset:
        return None

    positive_traces, negative_traces, conflict_stats = _build_multi_automata_flat_traces(
        dataset["rows"],
        include_positive_prefixes=bool(payload["include_positive_prefixes"]),
        protect_state_prefixes=include_goal_prefixes or include_init_prefixes,
    )
    preflip_positive_traces = list(positive_traces)
    preflip_negative_traces = list(negative_traces)
    metadata = {
        "positive_count": len(positive_traces),
        "negative_count": len(negative_traces),
        "distinct_token_count": len({token for trace in positive_traces + negative_traces for token in trace}),
        "source_csv": payload["source_csv"],
        "source_domain": payload["source_domain"],
        "source_config": payload["source_config"],
        "conversion_target": "multi-automata",
        "focus_type": object_type,
        "focus_profile": list(dataset.get("profile_types", (object_type,))),
        "placeholder": dataset["placeholder"],
        "slot_placeholders": list(dataset.get("slot_placeholders", (dataset["placeholder"],))),
        "drop_wildcards": True,
        "abstract_other_objects": bool(payload["abstract_other_objects"]),
        "include_positive_prefixes": bool(payload["include_positive_prefixes"]),
        "negative_refinement": payload["negative_refinement"],
        "signature": {
            "focus_type": object_type,
            "focus_profile": list(dataset.get("profile_types", (object_type,))),
            "placeholder": dataset["placeholder"],
            "slot_placeholders": list(dataset.get("slot_placeholders", (dataset["placeholder"],))),
            "action_parameter_types": payload["action_parameter_types"],
            "placeholders_by_type": dict(dataset.get("placeholders_by_type", {})),
            "drop_wildcards": True,
        "abstract_other_objects": bool(payload["abstract_other_objects"]),
        "const_actions_enabled": include_constant_actions,
        "goal_prefixes_included": include_goal_prefixes,
            "init_prefixes_included": include_init_prefixes,
            "include_positive_prefixes": bool(payload["include_positive_prefixes"]),
        },
        **conflict_stats,
    }
    if bool(payload["flip_acceptance"]):
        positive_traces, negative_traces, metadata = _flip_samples(positive_traces, negative_traces, metadata)

    type_dir = Path(payload["output_root"]) / object_type
    type_dir.mkdir(parents=True, exist_ok=True)
    abstract_csv_path = type_dir / "abstracted.csv"
    write_dataset(
        abstract_csv_path,
        _build_output_rows_from_flat_traces(
            preflip_positive_traces,
            preflip_negative_traces,
            object_type=object_type,
        ),
    )
    metadata_path = save_automaton_metadata(type_dir / "automaton.metadata.json", metadata=metadata)
    model, stats = train_dfa_rpni_model_from_flat_traces(
        positive_traces=positive_traces,
        negative_traces=negative_traces,
        algorithm=payload["rpni_algorithm"],
    )
    dot_path = save_dfa_rpni_model(model, type_dir / "automaton")

    return {
        "focus_type": object_type,
        "dataset": {
            "placeholder": dataset["placeholder"],
            "profile_types": list(dataset.get("profile_types", (object_type,))),
            "slot_placeholders": list(dataset.get("slot_placeholders", (dataset["placeholder"],))),
            "placeholders_by_type": dict(dataset.get("placeholders_by_type", {})),
        },
        "metadata": metadata,
        "stats": stats,
        "abstract_csv": str(abstract_csv_path),
        "metadata_json": str(metadata_path),
        "dot_path": str(dot_path),
    }


def main():
    start_time = time.perf_counter()
    args = build_parser().parse_args()
    if args.profile_set_name:
        normalized_profile_set_name = _sanitize_variant_component(args.profile_set_name)
        if normalized_profile_set_name != args.profile_set_name:
            raise ValueError(
                "--profile-set-name must already be a lowercase slug containing only "
                "letters, digits, underscores, or hyphens."
            )
    if bool(args.profile_set_name) != bool(args.profile_config_digest):
        raise ValueError(
            "--profile-set-name and --profile-config-digest must be provided together."
        )
    if args.profile_config_digest and not re.fullmatch(r"[0-9a-f]{64}", args.profile_config_digest):
        raise ValueError("--profile-config-digest must be a lowercase SHA-256 hex digest.")
    single_method_settings = {
        "single_plain": (False, False),
        "single_split": (True, False),
        "single_abstract": (False, True),
    }
    if args.method in SINGLE_METHODS:
        if args.profiles_only:
            raise ValueError("--profiles-only is only supported for multi training.")
        if args.tuple_profile:
            raise ValueError("--tuple-profile is only supported for multi training.")
        if args.profile_set_name and args.method != "single_abstract":
            raise ValueError(
                "--profile-set-name can only annotate single_abstract or define a multi profile set."
            )
        args.base_method = args.method
        args.resolved_method = args.method
        args.resolved_profile_selectors = [canonicalize_selector_name(entry) for entry in list(args.profile_selector)] or ["unary"]
        args.include_goal_prefixes = False
        args.include_init_prefixes = False
        args.compact_init_prefixes = False
        args.drop_negative_init_predicates = False
        method_requests_integer_monitor = False
    else:
        (
            args.base_method,
            args.resolved_method,
            args.resolved_profile_selectors,
            args.include_goal_prefixes,
            args.include_init_prefixes,
            args.compact_init_prefixes,
            args.drop_negative_init_predicates,
            method_requests_integer_monitor,
            args.include_constant_actions,
        ) = _resolve_multi_method_variant(
            args.method,
            list(args.profile_selector),
            list(args.tuple_profile),
            profiles_only=args.profiles_only,
            profile_set_name=args.profile_set_name,
        )
        args.add_integer_monitor = args.add_integer_monitor or method_requests_integer_monitor
        if args.profiles_only and any(
            canonical_parameter_type(part) == "integer"
            for profile in args.tuple_profile
            for part in profile.split(",")
        ):
            args.add_integer_monitor = True
    if not hasattr(args, "include_constant_actions"):
        args.include_constant_actions = False
    if not hasattr(args, "include_init_prefixes"):
        args.include_init_prefixes = False
    if not hasattr(args, "compact_init_prefixes"):
        args.compact_init_prefixes = False
    if not hasattr(args, "drop_negative_init_predicates"):
        args.drop_negative_init_predicates = False
    requested_profile_features = any(
        (
            args.requested_goals_init_prefixes,
            args.requested_compact_init_prefixes,
            args.requested_drop_negative_init_predicates,
            args.requested_constant_actions,
        )
    )
    if requested_profile_features and not args.profile_set_name:
        raise ValueError(
            "User profile feature flags require --profile-set-name and --profile-config-digest."
        )
    if args.requested_goals_init_prefixes:
        args.include_goal_prefixes = True
        args.include_init_prefixes = True
    args.compact_init_prefixes = (
        args.compact_init_prefixes or args.requested_compact_init_prefixes
    )
    args.drop_negative_init_predicates = (
        args.drop_negative_init_predicates
        or args.requested_drop_negative_init_predicates
    )
    args.include_constant_actions = (
        args.include_constant_actions or args.requested_constant_actions
    )
    if args.profile_set_name:
        if args.include_goal_prefixes != args.include_init_prefixes:
            raise ValueError("User profile sets must enable goals and init together.")
        if (
            args.compact_init_prefixes or args.drop_negative_init_predicates
        ) and not args.include_goal_prefixes:
            raise ValueError(
                "compact/no-neg profile features require goals-init."
            )
        enabled_profile_features = {
            "goals-init": args.include_goal_prefixes and args.include_init_prefixes,
            "compact": args.compact_init_prefixes,
            "no-neg": args.drop_negative_init_predicates,
            "const-actions": args.include_constant_actions,
        }
        args.resolved_profile_features = tuple(
            feature for feature in PROFILE_FEATURE_ORDER if enabled_profile_features[feature]
        )
    else:
        args.resolved_profile_features = tuple()
    if args.profile_config_digest:
        digest_profiles = (
            (SINGLE_ABSTRACT_PROFILE,)
            if args.method == "single_abstract"
            else tuple(
                tuple(part.strip().lower() for part in profile.split(","))
                for profile in args.tuple_profile
            )
        )
        if (
            profile_digest(digest_profiles, args.resolved_profile_features)
            != args.profile_config_digest
        ):
            raise ValueError(
                "--profile-config-digest does not match the supplied tuple profiles and features."
            )
    args.split_ground_actions = False
    args.abstract_ground_actions = False
    args.abstract_other_objects = args.base_method in {"multi", "multi_abstract"}
    if args.base_method in single_method_settings:
        args.split_ground_actions, args.abstract_ground_actions = single_method_settings[args.base_method]
    args.path_to_dataset_traces, args.path_to_domain_file, args.path_to_configuration_file = _resolve_experiment_inputs(
        args.experiment_dir
    )
    if (
        args.base_method == "multi"
        and (args.include_goal_prefixes or args.include_init_prefixes)
        and args.path_to_configuration_file is None
    ):
        raise FileNotFoundError(
            f"Method '{args.method}' requires configuration.json or configurations.json "
            f"in '{args.experiment_dir}' to generate goal/init prefixes."
        )
    args.path_where_save_automaton = args.experiment_dir / "automata" / args.resolved_method
    args.dataset_sampling_stats = None
    if args.negative_traces is not None:
        sampled_dataset_dir = args.experiment_dir / "automata" / "_sampled_inputs"
        sampled_dataset_path = sampled_dataset_dir / f"{args.resolved_method}__neg{args.negative_traces}.csv"
        args.dataset_sampling_stats = _sample_input_dataset_rows(
            args.path_to_dataset_traces,
            sampled_dataset_path,
            negative_limit=args.negative_traces,
        )
        print(
            "sampled input dataset: "
            f"positives kept={args.dataset_sampling_stats['input_positive_row_count']}, "
            f"negatives seen={args.dataset_sampling_stats['input_negative_row_count']}, "
            f"negatives kept={args.dataset_sampling_stats['sampled_negative_row_count']}, "
            f"output={sampled_dataset_path}"
        )
        args.path_to_dataset_traces = sampled_dataset_path
    save_path = _resolve_save_path(args.path_where_save_automaton)
    _, object_type_labels, object_type_by_name, action_parameter_types = read_domain_symbols(
        args.path_to_domain_file
    )
    if args.base_method == "multi" and args.add_integer_monitor and not any(
        any(parameter_type == "integer" for parameter_type in parameter_types)
        or any(parameter_type in {"real", "number", "float", "int"} for parameter_type in parameter_types)
        for parameter_types in action_parameter_types.values()
    ):
        print(
            f"Skipping {args.resolved_method}: no numeric action parameters in domain, "
            "so the integer monitor would duplicate a non-integer run."
        )
        return
    if args.base_method == "multi" and args.include_constant_actions and not has_eligible_constant_actions(
        action_parameter_types,
        include_integer_profiles=args.add_integer_monitor,
    ):
        print(
            f"Skipping {args.resolved_method}: no eligible constant actions in domain "
            f"(parameterless actions, or integer-only actions without integer monitors)."
        )
        return

    if args.base_method == "multi":
        positive_raw, negative_raw, trace_source_stats = _build_preprocessed_trace_sets(args)
        problem_initial_values_by_id = None
        problem_goals_by_id = None
        if args.include_goal_prefixes or args.include_init_prefixes:
            problem_initial_values_by_id, problem_goals_by_id = _load_problem_data_by_experiment_dir(
                args.experiment_dir,
                args.path_to_configuration_file,
            )
        labeled_rows = None
        if args.include_goal_prefixes or args.include_init_prefixes:
            preprocessed_rows = _build_preprocessed_rows(args)[0]
            _validate_problem_data_coverage(
                preprocessed_rows,
                problem_initial_values_by_id=problem_initial_values_by_id,
                problem_goals_by_id=problem_goals_by_id,
                include_init_prefixes=args.include_init_prefixes,
                include_goal_prefixes=args.include_goal_prefixes,
            )
            labeled_rows = _prepare_rows_before_state_augmentation(
                preprocessed_rows,
                include_positive_prefixes=args.include_positive_prefixes,
            )
        selected_profiles = select_profiles(
            object_type_labels=object_type_labels,
            action_parameter_types=action_parameter_types,
            object_type_by_name=object_type_by_name,
            selector_names=list(args.resolved_profile_selectors),
            explicit_profiles=args.tuple_profile,
            include_integer_profiles=args.add_integer_monitor,
        )
        _ensure_repeated_type_selector_adds_non_unary_profiles(
            args.method,
            list(args.resolved_profile_selectors),
            selected_profiles,
        )
        output_root = _resolve_multi_automata_root(args.path_where_save_automaton)
        output_root.mkdir(parents=True, exist_ok=True)
        negative_refinement = (
            "tsbt" if args.refine_negatives_tsbt else "oplen" if args.refine_negatives_oplen else "none"
        )
        worker_payload = {
            "profiles": [tuple(profile) for profile in selected_profiles],
            "positive_raw": positive_raw,
            "negative_raw": negative_raw,
            "rows": labeled_rows,
            "object_type_labels": object_type_labels,
            "action_parameter_types": action_parameter_types,
            "object_type_by_name": object_type_by_name,
            "abstract_other_objects": args.abstract_other_objects,
            "include_positive_prefixes": args.include_positive_prefixes,
            "include_goal_prefixes": args.include_goal_prefixes,
            "include_init_prefixes": args.include_init_prefixes,
            "compact_init_prefixes": args.compact_init_prefixes,
            "drop_negative_init_predicates": args.drop_negative_init_predicates,
            "include_constant_actions": args.include_constant_actions,
            "include_integer_profiles": args.add_integer_monitor,
            "problem_initial_values_by_id": problem_initial_values_by_id,
            "problem_goals_by_id": problem_goals_by_id,
            "flip_acceptance": args.flip_acceptance,
            "rpni_algorithm": args.rpni_algorithm,
            "source_csv": str(args.path_to_dataset_traces),
            "source_domain": str(args.path_to_domain_file),
            "source_config": None if args.path_to_configuration_file is None else str(args.path_to_configuration_file),
            "negative_refinement": negative_refinement,
            "positive_trace_relaxation": args.positive_trace_relaxation,
            "keep_all_positive_traces": args.keep_all_positive_traces,
            "negative_trace_sampling_limit": args.negative_traces,
            "dataset_sampling": args.dataset_sampling_stats,
            **trace_source_stats,
            "output_root": str(output_root),
        }
        max_workers = min(len(selected_profiles), os.cpu_count() or 1)
        results_by_type = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _train_multi_profile_worker,
                    {
                        **worker_payload,
                        "profile": tuple(profile),
                    },
                ): tuple(profile)
                for profile in selected_profiles
            }
            for future in as_completed(futures):
                result = future.result()
                if result is None:
                    continue
                results_by_type[result["focus_type"]] = result

        if not results_by_type:
            raise RuntimeError("No abstract traces could be derived from the sanitized dataset for the selected profiles.")

        first_result = next(iter(sorted(results_by_type.items())))[1]
        placeholders_by_type = dict(first_result["dataset"].get("placeholders_by_type", {}))
        summary = {
            "source_csv": str(args.path_to_dataset_traces),
            "source_domain": str(args.path_to_domain_file),
            "source_config": None if args.path_to_configuration_file is None else str(args.path_to_configuration_file),
            "conversion_target": "multi-automata",
            "drop_wildcards": True,
            "include_positive_prefixes": args.include_positive_prefixes,
            "positive_prefixes_added_after_abstraction": args.include_positive_prefixes,
            "abstract_other_objects": args.abstract_other_objects,
            "goal_prefixes_included": args.include_goal_prefixes,
            "init_prefixes_included": args.include_init_prefixes,
            "compact_init_prefixes": args.compact_init_prefixes,
            "drop_negative_init_predicates": args.drop_negative_init_predicates,
            "profile_selectors": list(args.resolved_profile_selectors),
            "explicit_profiles": list(args.tuple_profile),
            "profile_set": args.profile_set_name,
            "profile_config_digest": args.profile_config_digest,
            "profile_features": list(args.resolved_profile_features),
            "integer_profiles_enabled": args.add_integer_monitor,
            "const_actions_enabled": args.include_constant_actions,
            "selected_profiles": [list(profile) for profile in selected_profiles],
            "rpni_algorithm": args.rpni_algorithm,
            "negative_refinement": negative_refinement,
            "positive_trace_relaxation": args.positive_trace_relaxation,
            "keep_all_positive_traces": args.keep_all_positive_traces,
            "negative_trace_sampling_limit": args.negative_traces,
            "dataset_sampling": args.dataset_sampling_stats,
            **trace_source_stats,
            "signature": {
                "action_parameter_types": action_parameter_types,
                "object_type_by_name": object_type_by_name,
                "placeholders_by_type": placeholders_by_type,
                "profile_selectors": list(args.resolved_profile_selectors),
                "explicit_profiles": list(args.tuple_profile),
                "profile_set": args.profile_set_name,
                "profile_config_digest": args.profile_config_digest,
                "profile_features": list(args.resolved_profile_features),
                "integer_profiles_enabled": args.add_integer_monitor,
                "const_actions_enabled": args.include_constant_actions,
                "selected_profiles": [list(profile) for profile in selected_profiles],
                "drop_wildcards": True,
                "abstract_other_objects": args.abstract_other_objects,
                "include_positive_prefixes": args.include_positive_prefixes,
                "compact_init_prefixes": args.compact_init_prefixes,
                "drop_negative_init_predicates": args.drop_negative_init_predicates,
                "positive_trace_relaxation": args.positive_trace_relaxation,
                "keep_all_positive_traces": args.keep_all_positive_traces,
                "negative_trace_sampling_limit": args.negative_traces,
            },
            "automata": {},
        }
        for object_type in sorted(results_by_type):
            result = results_by_type[object_type]
            metadata = result["metadata"]
            stats = result["stats"]
            dataset = result["dataset"]
            print(f"[{object_type}]")
            _print_flat_trace_stats(metadata)
            if metadata["dropped_negative_trace_count"]:
                print(f"dropped conflicting negative traces: {metadata['dropped_negative_trace_count']}")
            print(f"Automaton metadata saved to {result['metadata_json']}")
            print(f"RPNI DFA learned {stats['state_count']} states.")
            print(f"RPNI DFA learned {stats['transition_count']} transitions.")
            print(f"PTA size before merging: {stats['pta_state_count']} states, {stats['pta_transition_count']} transitions.")
            print(f"RPNI backend: {stats['rpni_algorithm']}")
            print(f"Model saved to {result['dot_path']}")
            summary["automata"][object_type] = {
                "abstract_csv": result["abstract_csv"],
                "metadata_json": result["metadata_json"],
                "dot_path": result["dot_path"],
                "placeholder": dataset["placeholder"],
                "profile_types": list(dataset.get("profile_types", (object_type,))),
                "slot_placeholders": list(dataset.get("slot_placeholders", (dataset["placeholder"],))),
                "positive_count": metadata["positive_count"],
                "negative_count": metadata["negative_count"],
                "distinct_token_count": metadata["distinct_token_count"],
                "pta_state_count": stats["pta_state_count"],
                "pta_transition_count": stats["pta_transition_count"],
                "state_count": stats["state_count"],
                "transition_count": stats["transition_count"],
                "signature": metadata["signature"],
            }

        summary_path = _save_multi_automata_summary(output_root / "summary.json", summary)
        elapsed = time.perf_counter() - start_time
        per_type_state_count = {
            focus_type: int(entry["state_count"])
            for focus_type, entry in summary["automata"].items()
        }
        per_type_transition_count = {
            focus_type: int(entry["transition_count"])
            for focus_type, entry in summary["automata"].items()
        }
        training_stats = {
            "method_kind": "multi_dfa",
            "method": args.resolved_method,
            "base_method": args.base_method,
            "automaton_type": "multi-automata",
            "abstract_other_objects": args.abstract_other_objects,
            "include_positive_prefixes": args.include_positive_prefixes,
            "profile_selectors": list(args.resolved_profile_selectors),
            "explicit_profiles": list(args.tuple_profile),
            "profile_set": args.profile_set_name,
            "profile_config_digest": args.profile_config_digest,
            "profile_features": list(args.resolved_profile_features),
            "integer_profiles_enabled": args.add_integer_monitor,
            "selected_profiles": [list(profile) for profile in selected_profiles],
            "flip_acceptance": args.flip_acceptance,
            "negative_refinement": (
                "tsbt" if args.refine_negatives_tsbt else "oplen" if args.refine_negatives_oplen else "none"
            ),
            "positive_trace_relaxation": args.positive_trace_relaxation,
            "keep_all_positive_traces": args.keep_all_positive_traces,
            "negative_trace_sampling_limit": args.negative_traces,
            "dataset_sampling": args.dataset_sampling_stats,
            **trace_source_stats,
            "rpni_algorithm": args.rpni_algorithm,
            "source_csv": str(args.path_to_dataset_traces),
            "source_domain": str(args.path_to_domain_file),
            "source_config": None if args.path_to_configuration_file is None else str(args.path_to_configuration_file),
            "time_to_learn_seconds": elapsed,
            "training_wall_clock_seconds": elapsed,
            "focus_type_count": len(summary["automata"]),
            "total_state_count": sum(per_type_state_count.values()),
            "total_transition_count": sum(per_type_transition_count.values()),
            "per_type_pta_state_count": {
                focus_type: int(entry["pta_state_count"])
                for focus_type, entry in summary["automata"].items()
            },
            "per_type_pta_transition_count": {
                focus_type: int(entry["pta_transition_count"])
                for focus_type, entry in summary["automata"].items()
            },
            "per_type_state_count": per_type_state_count,
            "per_type_transition_count": per_type_transition_count,
            "summary_path": str(summary_path),
        }
        save_training_stats(output_root / "training_stats.json", training_stats)
        print(f"Summary saved to {summary_path}")
        return

    positive_raw, negative_raw, trace_source_stats = _build_preprocessed_trace_sets(args)
    positive_traces = [
        convert_trace_for_dfa(
            trace,
            split_ground_actions=args.split_ground_actions,
            abstract_ground_actions=args.abstract_ground_actions,
            object_type_by_name=object_type_by_name,
            action_parameter_types=action_parameter_types,
        )
        for trace in positive_raw
    ]
    negative_traces = [
        convert_trace_for_dfa(
            trace,
            split_ground_actions=args.split_ground_actions,
            abstract_ground_actions=args.abstract_ground_actions,
            object_type_by_name=object_type_by_name,
            action_parameter_types=action_parameter_types,
        )
        for trace in negative_raw
    ]
    if args.include_positive_prefixes:
        positive_traces = _add_positive_prefixes(positive_traces)
    positive_traces, negative_traces, conflict_stats = _normalize_conflicting_flat_traces(
        positive_traces,
        negative_traces,
    )
    metadata = {
        "positive_count": len(positive_traces),
        "negative_count": len(negative_traces),
        "distinct_token_count": len({token for trace in positive_traces + negative_traces for token in trace}),
        "split_ground_actions": args.split_ground_actions,
        "abstract_ground_actions": args.abstract_ground_actions,
        "source_csv": str(args.path_to_dataset_traces),
        "source_domain": str(args.path_to_domain_file),
        "source_config": None if args.path_to_configuration_file is None else str(args.path_to_configuration_file),
        "conversion_target": "dfa",
        "method": args.resolved_method,
        "profile_set": args.profile_set_name,
        "profile_config_digest": args.profile_config_digest,
        "profile_features": list(args.resolved_profile_features),
        "goal_prefixes_included": False,
        "include_positive_prefixes": args.include_positive_prefixes,
        "negative_refinement": (
            "tsbt" if args.refine_negatives_tsbt else "oplen" if args.refine_negatives_oplen else "none"
        ),
        "positive_trace_relaxation": args.positive_trace_relaxation,
        "keep_all_positive_traces": args.keep_all_positive_traces,
        "negative_trace_sampling_limit": args.negative_traces,
        "dataset_sampling": args.dataset_sampling_stats,
        **trace_source_stats,
        **conflict_stats,
    }
    if args.flip_acceptance:
        positive_traces, negative_traces, metadata = _flip_samples(positive_traces, negative_traces, metadata)
    _print_flat_trace_stats(metadata)
    if metadata["dropped_negative_trace_count"]:
        print(f"dropped conflicting negative traces: {metadata['dropped_negative_trace_count']}")

    metadata_path = save_automaton_metadata(
        save_path.with_suffix(".metadata.json"),
        metadata=metadata,
    )
    print(f"Automaton metadata saved to {metadata_path}")

    model, stats = train_dfa_rpni_model_from_flat_traces(
        positive_traces=positive_traces,
        negative_traces=negative_traces,
        algorithm=args.rpni_algorithm,
    )
    print(f"RPNI DFA learned {stats['state_count']} states.")
    print(f"RPNI DFA learned {stats['transition_count']} transitions.")
    print(f"PTA size before merging: {stats['pta_state_count']} states, {stats['pta_transition_count']} transitions.")
    print(f"RPNI backend: {stats['rpni_algorithm']}")
    dot_path = save_dfa_rpni_model(model, save_path)
    elapsed = time.perf_counter() - start_time
    training_stats = {
        "method_kind": "single_dfa",
        "method": args.resolved_method,
        "base_method": args.base_method,
        "profile_set": args.profile_set_name,
        "profile_config_digest": args.profile_config_digest,
        "profile_features": list(args.resolved_profile_features),
        "automaton_type": "dfa_rpni",
        "split_ground_actions": args.split_ground_actions,
        "abstract_ground_actions": args.abstract_ground_actions,
        "include_positive_prefixes": args.include_positive_prefixes,
        "flip_acceptance": args.flip_acceptance,
        "negative_refinement": (
            "tsbt" if args.refine_negatives_tsbt else "oplen" if args.refine_negatives_oplen else "none"
        ),
        "positive_trace_relaxation": args.positive_trace_relaxation,
        "keep_all_positive_traces": args.keep_all_positive_traces,
        "negative_trace_sampling_limit": args.negative_traces,
        "dataset_sampling": args.dataset_sampling_stats,
        **trace_source_stats,
        "rpni_algorithm": args.rpni_algorithm,
        "source_csv": str(args.path_to_dataset_traces),
        "source_domain": str(args.path_to_domain_file),
        "source_config": None if args.path_to_configuration_file is None else str(args.path_to_configuration_file),
        "time_to_learn_seconds": elapsed,
        "training_wall_clock_seconds": elapsed,
        "positive_count": metadata["positive_count"],
        "negative_count": metadata["negative_count"],
        "distinct_token_count": metadata["distinct_token_count"],
        "pta_state_count": stats["pta_state_count"],
        "pta_transition_count": stats["pta_transition_count"],
        "state_count": stats["state_count"],
        "transition_count": stats["transition_count"],
        "metadata_path": str(metadata_path),
        "dot_path": str(dot_path),
    }
    save_training_stats(save_path.parent / "training_stats.json", training_stats)
    print(f"Model saved to {dot_path}")
    return



if __name__ == "__main__":
    main()
