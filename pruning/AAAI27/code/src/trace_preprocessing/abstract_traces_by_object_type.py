from __future__ import annotations

import argparse
import csv
import itertools
import pathlib
import re
from collections import Counter, defaultdict

from trace_conversion_utils import (
    _is_numeric_parameter_type,
    canonical_parameter_type,
    normalize_bool,
    read_domain_symbols,
    split_ground_action,
    split_trace,
)
from goal_trace_utils import add_state_trace_markers, goal_tokens_for_profile, init_tokens_for_profile


INSTANCE_DECL_RE = re.compile(r"^\s*instance\s+([A-Za-z_][A-Za-z0-9_]*)\s+(.+?)\s*;\s*$")
LEADING_ALPHA_RE = re.compile(r"^[A-Za-z]+")


def split_csv_like_values(raw_values: str) -> list[str]:
    return [value.strip() for value in raw_values.split(",") if value.strip()]


def read_database_rows(
    input_path: pathlib.Path,
    *,
    max_problem_id: int | None = None,
    dedupe_input: bool = False,
) -> list[dict[str, object]]:
    rows = []
    seen = set()

    with input_path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        for raw_row in reader:
            row = {key.strip(): (value if value is not None else "") for key, value in raw_row.items()}
            if not row.get("trace", "").strip():
                continue

            problem_id = int(row["problem_id"].strip())
            if max_problem_id is not None and problem_id > max_problem_id:
                continue

            parsed_row = {
                "episode": row.get("episode", "").strip(),
                "problem_id": problem_id,
                "solved": normalize_bool(row["solved"]),
                "trace": split_trace(row["trace"]),
            }

            if dedupe_input:
                dedupe_key = (parsed_row["problem_id"], parsed_row["solved"], parsed_row["trace"])
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)

            rows.append(parsed_row)

    return rows


def infer_placeholder(object_type: str, objects: list[str]) -> str:
    if _is_numeric_parameter_type(object_type):
        return "i"
    prefixes = []
    for object_name in objects:
        prefix_match = LEADING_ALPHA_RE.match(object_name)
        if prefix_match:
            prefixes.append(prefix_match.group(0).lower())

    if prefixes:
        return Counter(prefixes).most_common(1)[0][0]

    return object_type.lower()


def collect_used_objects_by_type(
    rows: list[dict[str, object]],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
) -> dict[str, set[str]]:
    used_objects_by_type: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for action_str in row["trace"]:
            _, typed_parameters = split_ground_action(
                action_str,
                action_parameter_types,
                object_type_by_name=object_type_by_name,
            )
            for parameter_type, parameter_name in typed_parameters:
                normalized_type = canonical_parameter_type(parameter_type)
                used_objects_by_type[normalized_type].add(parameter_name)
    return dict(used_objects_by_type)


def collect_trace_objects_by_type(
    trace: tuple[str, ...],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
) -> dict[str, list[str]]:
    objects_by_type: dict[str, list[str]] = defaultdict(list)
    seen_per_type: dict[str, set[str]] = defaultdict(set)

    for action_str in trace:
        _, typed_parameters = split_ground_action(
            action_str,
            action_parameter_types,
            object_type_by_name=object_type_by_name,
        )
        for parameter_type, parameter_name in typed_parameters:
            normalized_type = canonical_parameter_type(parameter_type)
            if parameter_name in seen_per_type[normalized_type]:
                continue
            seen_per_type[normalized_type].add(parameter_name)
            objects_by_type[normalized_type].append(parameter_name)

    return dict(objects_by_type)


def render_action(action_name: str, parameters: list[str]) -> str:
    if not parameters:
        return action_name
    return f"{action_name}({','.join(parameters)})"


def is_constant_action_signature(
    typed_parameters: list[tuple[str, str]],
    *,
    include_constant_actions: bool,
    include_integer_profiles: bool,
) -> bool:
    if not include_constant_actions:
        return False
    if not typed_parameters:
        return True
    return (
        not include_integer_profiles
        and all(_is_numeric_parameter_type(parameter_type) for parameter_type, _ in typed_parameters)
    )


def has_eligible_constant_actions(
    action_parameter_types: dict[str, list[str]],
    *,
    include_integer_profiles: bool,
) -> bool:
    for parameter_types in action_parameter_types.values():
        if not parameter_types:
            return True
        if not include_integer_profiles and parameter_types and all(
            _is_numeric_parameter_type(parameter_type) for parameter_type in parameter_types
        ):
            return True
    return False


def profile_label(profile_types: tuple[str, ...]) -> str:
    return "__".join(profile_types)


def tuple_slot_placeholders(
    profile_types: tuple[str, ...],
    placeholders_by_type: dict[str, str],
) -> tuple[str, ...]:
    occurrences_by_type: dict[str, int] = defaultdict(int)
    slot_placeholders = []
    use_indexed_slots = len(profile_types) > 1
    for object_type in profile_types:
        occurrences_by_type[object_type] += 1
        base_placeholder = placeholders_by_type[object_type]
        if use_indexed_slots:
            slot_placeholders.append(f"{base_placeholder}{occurrences_by_type[object_type]}")
        else:
            slot_placeholders.append(base_placeholder)
    return tuple(slot_placeholders)


def collect_focus_tuples_for_profile(
    trace: tuple[str, ...],
    profile_types: tuple[str, ...],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
) -> list[tuple[str, ...]]:
    trace_objects_by_type = collect_trace_objects_by_type(
        trace,
        action_parameter_types,
        object_type_by_name,
    )
    candidate_domains = [trace_objects_by_type.get(object_type, []) for object_type in profile_types]
    if any(not domain for domain in candidate_domains):
        return []

    focus_tuples = []
    for candidate in itertools.product(*candidate_domains):
        if len(set(candidate)) != len(candidate):
            continue
        focus_tuples.append(tuple(candidate))
    return focus_tuples


def abstract_trace_for_profile(
    trace: tuple[str, ...],
    *,
    profile_types: tuple[str, ...],
    focus_tuple: tuple[str, ...],
    slot_placeholders: tuple[str, ...],
    placeholders_by_type: dict[str, str],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
    drop_wildcards: bool,
    abstract_other_objects: bool,
    include_constant_actions: bool,
    include_integer_profiles: bool,
) -> list[str]:
    focus_parameter_to_slot = {
        focus_object: slot_placeholder
        for focus_object, slot_placeholder in zip(focus_tuple, slot_placeholders)
    }
    focus_types = set(profile_types)
    abstracted = []
    for action_str in trace:
        action_name, typed_parameters = split_ground_action(
            action_str,
            action_parameter_types,
            object_type_by_name=object_type_by_name,
        )
        if is_constant_action_signature(
            typed_parameters,
            include_constant_actions=include_constant_actions,
            include_integer_profiles=include_integer_profiles,
        ):
            abstracted.append(action_name)
            continue

        parameter_names = [parameter_name for _, parameter_name in typed_parameters]
        has_focus_match = any(focus_object in parameter_names for focus_object in focus_tuple)
        if not has_focus_match:
            if not drop_wildcards:
                abstracted.append("*")
            continue

        rendered_parameters = []
        for parameter_type, parameter_name in typed_parameters:
            normalized_type = canonical_parameter_type(parameter_type)
            if parameter_name in focus_parameter_to_slot:
                rendered_parameters.append(f"*{focus_parameter_to_slot[parameter_name]}*")
            elif _is_numeric_parameter_type(parameter_type) and abstract_other_objects and normalized_type in focus_types:
                rendered_parameters.append(f"~{placeholders_by_type[normalized_type]}")
            elif _is_numeric_parameter_type(parameter_type) and abstract_other_objects:
                rendered_parameters.append("INT")
            elif abstract_other_objects and normalized_type in focus_types:
                rendered_parameters.append(f"~{placeholders_by_type[normalized_type]}")
            elif abstract_other_objects:
                rendered_parameters.append(placeholders_by_type[normalized_type])
            else:
                rendered_parameters.append(parameter_name)
        abstracted.append(render_action(action_name, rendered_parameters))

    return abstracted


def build_output_rows_for_profile(
    rows: list[dict[str, object]],
    *,
    profile_types: tuple[str, ...],
    slot_placeholders: tuple[str, ...],
    placeholders_by_type: dict[str, str],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
    drop_wildcards: bool,
    abstract_other_objects: bool,
    problem_initial_values_by_id: dict[int, dict[object, object]] | None = None,
    problem_goals_by_id: dict[int, list[object]] | None = None,
    compact_init_prefixes: bool = False,
    drop_negative_init_predicates: bool = False,
    include_constant_actions: bool = False,
    include_integer_profiles: bool = False,
) -> list[dict[str, object]]:
    output_rows = []
    label = profile_label(profile_types)
    for row in rows:
        trace_focus_tuples = collect_focus_tuples_for_profile(
            row["trace"],
            profile_types,
            action_parameter_types,
            object_type_by_name,
        )
        for focus_tuple in trace_focus_tuples:
            init_tokens = []
            if problem_initial_values_by_id is not None:
                init_tokens = init_tokens_for_profile(
                    problem_initial_values_by_id.get(int(row["problem_id"]), {}),
                    profile_types=profile_types,
                    focus_tuple=focus_tuple,
                    slot_placeholders=slot_placeholders,
                    placeholders_by_type=placeholders_by_type,
                    object_type_by_name=object_type_by_name,
                    abstract_other_objects=abstract_other_objects,
                    include_negative_predicates=not drop_negative_init_predicates,
                    deduplicate_tokens=compact_init_prefixes,
                )
            goal_tokens = []
            if problem_goals_by_id is not None:
                goal_tokens = goal_tokens_for_profile(
                    problem_goals_by_id.get(int(row["problem_id"]), []),
                    profile_types=profile_types,
                    focus_tuple=focus_tuple,
                    slot_placeholders=slot_placeholders,
                    placeholders_by_type=placeholders_by_type,
                    object_type_by_name=object_type_by_name,
                    abstract_other_objects=abstract_other_objects,
                )
            abstracted_trace = abstract_trace_for_profile(
                row["trace"],
                profile_types=profile_types,
                focus_tuple=focus_tuple,
                slot_placeholders=slot_placeholders,
                placeholders_by_type=placeholders_by_type,
                action_parameter_types=action_parameter_types,
                object_type_by_name=object_type_by_name,
                drop_wildcards=drop_wildcards,
                abstract_other_objects=abstract_other_objects,
                include_constant_actions=include_constant_actions,
                include_integer_profiles=include_integer_profiles,
            )
            abstracted_trace = list(add_state_trace_markers(init_tokens, goal_tokens, abstracted_trace))
            output_rows.append(
                {
                    "episode": row["episode"],
                    "problem_id": row["problem_id"],
                    "solved": row["solved"],
                    "source_trace_id": row["source_trace_id"],
                    "focus_type": label,
                    "focus_object": "|".join(focus_tuple),
                    "trace": "|".join(abstracted_trace),
                }
            )
    return output_rows


def build_rows_from_positive_negative_traces(
    positive_traces: list[tuple[str, ...]],
    negative_traces: list[tuple[str, ...]],
) -> list[dict[str, object]]:
    rows = []
    for trace in positive_traces:
        rows.append(
            {
                "episode": "",
                "problem_id": -1,
                "solved": True,
                "source_trace_id": f"positive:{len(rows)}",
                "trace": trace,
            }
        )
    for trace in negative_traces:
        rows.append(
            {
                "episode": "",
                "problem_id": -1,
                "solved": False,
                "source_trace_id": f"negative:{len(rows)}",
                "trace": trace,
            }
        )
    return rows


def build_abstract_trace_sets_by_type(
    positive_traces: list[tuple[str, ...]],
    negative_traces: list[tuple[str, ...]],
    *,
    object_type_labels: list[str],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
    drop_wildcards: bool,
    abstract_other_objects: bool = False,
    include_constant_actions: bool = False,
    include_integer_profiles: bool = False,
) -> dict[str, dict[str, object]]:
    unary_profiles = [(object_type,) for object_type in object_type_labels]
    return build_abstract_trace_sets_by_profile(
        positive_traces,
        negative_traces,
        profiles=unary_profiles,
        object_type_labels=object_type_labels,
        action_parameter_types=action_parameter_types,
        object_type_by_name=object_type_by_name,
        drop_wildcards=drop_wildcards,
        abstract_other_objects=abstract_other_objects,
        include_constant_actions=include_constant_actions,
        include_integer_profiles=include_integer_profiles,
    )


def build_abstract_trace_sets_by_profile(
    positive_traces: list[tuple[str, ...]],
    negative_traces: list[tuple[str, ...]],
    *,
    profiles: list[tuple[str, ...]],
    object_type_labels: list[str],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
    drop_wildcards: bool,
    abstract_other_objects: bool = False,
    include_constant_actions: bool = False,
    include_integer_profiles: bool = False,
) -> dict[str, dict[str, object]]:
    rows = build_rows_from_positive_negative_traces(positive_traces, negative_traces)
    return build_abstract_trace_sets_from_rows_by_profile(
        rows,
        profiles=profiles,
        object_type_labels=object_type_labels,
        action_parameter_types=action_parameter_types,
        object_type_by_name=object_type_by_name,
        drop_wildcards=drop_wildcards,
        abstract_other_objects=abstract_other_objects,
        include_constant_actions=include_constant_actions,
        include_integer_profiles=include_integer_profiles,
    )


def build_abstract_trace_sets_from_rows_by_profile(
    rows: list[dict[str, object]],
    *,
    profiles: list[tuple[str, ...]],
    object_type_labels: list[str],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
    drop_wildcards: bool,
    abstract_other_objects: bool = False,
    problem_initial_values_by_id: dict[int, dict[object, object]] | None = None,
    problem_goals_by_id: dict[int, list[object]] | None = None,
    compact_init_prefixes: bool = False,
    drop_negative_init_predicates: bool = False,
    include_constant_actions: bool = False,
    include_integer_profiles: bool = False,
) -> dict[str, dict[str, object]]:
    used_objects_by_type = collect_used_objects_by_type(rows, action_parameter_types, object_type_by_name)
    placeholders_by_type = {
        object_type: infer_placeholder(object_type, sorted(used_objects_by_type.get(object_type, set())))
        for object_type in object_type_labels
        if used_objects_by_type.get(object_type, set())
    }

    datasets_by_profile = {}
    for current_profile in profiles:
        if any(not used_objects_by_type.get(object_type, set()) for object_type in current_profile):
            continue

        current_profile = tuple(current_profile)
        slot_placeholders = tuple_slot_placeholders(current_profile, placeholders_by_type)
        output_rows = build_output_rows_for_profile(
            rows,
            profile_types=current_profile,
            slot_placeholders=slot_placeholders,
            placeholders_by_type=placeholders_by_type,
            action_parameter_types=action_parameter_types,
            object_type_by_name=object_type_by_name,
            drop_wildcards=drop_wildcards,
            abstract_other_objects=abstract_other_objects,
            problem_initial_values_by_id=problem_initial_values_by_id,
            problem_goals_by_id=problem_goals_by_id,
            compact_init_prefixes=compact_init_prefixes,
            drop_negative_init_predicates=drop_negative_init_predicates,
            include_constant_actions=include_constant_actions,
            include_integer_profiles=include_integer_profiles,
        )
        if not output_rows:
            continue

        datasets_by_profile[profile_label(current_profile)] = {
            "placeholder": slot_placeholders[0],
            "profile_types": current_profile,
            "slot_placeholders": slot_placeholders,
            "placeholders_by_type": dict(placeholders_by_type),
            "rows": output_rows,
        }

    return datasets_by_profile


def write_dataset(output_path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["episode", "problem_id", "solved", "source_trace_id", "focus_type", "focus_object", "trace"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create one abstracted trace dataset per object type. "
            "Each output row focuses on one concrete object and replaces unrelated actions with '*'."
        )
    )
    parser.add_argument("--input", required=True, type=pathlib.Path, help="Path to the raw trace CSV.")
    parser.add_argument("--domain", required=True, type=pathlib.Path, help="Path to the ANML domain file.")
    parser.add_argument("--output-dir", required=True, type=pathlib.Path, help="Directory that will receive one CSV per object type.")
    parser.add_argument(
        "--max-problem-id",
        type=int,
        default=None,
        help="Optional upper bound on problem_id, applied before abstraction.",
    )
    parser.add_argument(
        "--drop-wildcards",
        action="store_true",
        help="Remove unrelated actions completely instead of writing '*' placeholders.",
    )
    parser.add_argument(
        "--dedupe-input",
        action="store_true",
        help="Drop duplicate input rows with the same problem_id, solved flag, and trace before abstraction.",
    )
    args = parser.parse_args()

    rows = read_database_rows(
        args.input,
        max_problem_id=args.max_problem_id,
        dedupe_input=args.dedupe_input,
    )
    _, object_type_labels, object_type_by_name, action_parameter_types = read_domain_symbols(args.domain)
    used_objects_by_type = collect_used_objects_by_type(rows, action_parameter_types, object_type_by_name)

    input_stem = args.input.stem
    for object_type in object_type_labels:
        used_objects = used_objects_by_type.get(object_type, set())
        if not used_objects:
            continue

        placeholder = infer_placeholder(object_type, sorted(used_objects))
        output_rows = build_output_rows_for_profile(
            rows,
            profile_types=(object_type,),
            slot_placeholders=(placeholder,),
            placeholders_by_type={object_type: placeholder},
            action_parameter_types=action_parameter_types,
            object_type_by_name=object_type_by_name,
            drop_wildcards=args.drop_wildcards,
            abstract_other_objects=False,
        )
        output_path = args.output_dir / f"{input_stem}_{object_type}_abstracted.csv"
        write_dataset(output_path, output_rows)
        print(f"Wrote {len(output_rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
