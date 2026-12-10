from __future__ import annotations

import csv
import json
import pathlib
import re


def normalize_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes"}


def canonicalize_identifier(value: str) -> str:
    return str(value).replace("-", "_")


def read_database_trace_rows(
    input_path: pathlib.Path,
    max_problem_id: int | None = None,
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

            solved = normalize_bool(row["solved"])
            trace = split_trace(row["trace"])
            dedupe_key = (problem_id, solved, trace)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            rows.append(
                {
                    "episode": row.get("episode", "").strip(),
                    "problem_id": problem_id,
                    "solved": solved,
                    "trace": trace,
                }
            )

    return rows


def split_positive_negative_traces(
    rows: list[dict[str, object]],
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
    positive = [row["trace"] for row in rows if row["solved"]]
    negative = [row["trace"] for row in rows if not row["solved"]]
    return positive, negative


def normalize_type_name(type_obj) -> str:
    type_name = getattr(type_obj, "name", str(type_obj))
    return str(type_name).lower()


def canonical_parameter_type(parameter_type: str) -> str:
    normalized = normalize_type_name(parameter_type)
    if _is_numeric_parameter_type(normalized):
        return "integer"
    return normalized


IDENTIFIER_PATTERN = r"[A-Za-z_][A-Za-z0-9_-]*"

TYPE_DECL_RE = re.compile(rf"^\s*type\s+({IDENTIFIER_PATTERN})\s*;\s*$")
INSTANCE_DECL_RE = re.compile(rf"^\s*instance\s+({IDENTIFIER_PATTERN})\s+(.+?)\s*;\s*$")
ACTION_DECL_RE = re.compile(
    rf"^\s*action\s+({IDENTIFIER_PATTERN})\s*\((.*?)\)\s*(?:::\(.*\))?\s*\{{\s*$"
)
def split_csv_like_values(raw_values: str) -> list[str]:
    values = []
    current = []
    bracket_depth = 0
    paren_depth = 0

    for char in raw_values:
        if char == "[":
            bracket_depth += 1
        elif char == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif char == "(":
            paren_depth += 1
        elif char == ")" and paren_depth > 0:
            paren_depth -= 1

        if char == "," and bracket_depth == 0 and paren_depth == 0:
            value = "".join(current).strip()
            if value:
                values.append(value)
            current = []
            continue

        current.append(char)

    tail = "".join(current).strip()
    if tail:
        values.append(tail)
    return values


def split_trace(trace_value: str) -> tuple[str, ...]:
    stripped = trace_value.strip()
    if not stripped:
        return tuple()
    if "|" in stripped:
        return tuple(token.strip() for token in stripped.split("|") if token.strip())
    if stripped.startswith("(") and stripped.endswith(")"):
        inner = stripped[1:-1].strip()
        if not inner:
            return tuple()
        return tuple(split_csv_like_values(inner))
    return (stripped,)


CALL_STYLE_ACTION_RE = re.compile(rf"^({IDENTIFIER_PATTERN})\((.*)\)$")


def parse_action_parameter_types(raw_parameters: str) -> list[str]:
    if not raw_parameters.strip():
        return []

    parameter_types = []
    for raw_parameter in split_csv_like_values(raw_parameters):
        parts = raw_parameter.split()
        if len(parts) < 2:
            raise ValueError(f"Could not parse action parameter declaration '{raw_parameter}'.")
        parameter_types.append(canonical_parameter_type(parts[0]))
    return parameter_types


def read_domain_symbols(
    domain_path: pathlib.Path,
) -> tuple[list[str], list[str], dict[str, str], dict[str, list[str]]]:
    domain_text = domain_path.read_text(encoding="utf-8")

    lifted_action_labels = []
    action_parameter_types = {}
    object_type_labels = []
    object_type_by_name = {}
    seen_types = set()

    for raw_line in domain_text.splitlines():
        type_match = TYPE_DECL_RE.match(raw_line)
        if type_match:
            type_name = normalize_type_name(type_match.group(1))
            if type_name not in seen_types:
                seen_types.add(type_name)
                object_type_labels.append(type_name)
            continue

        action_match = ACTION_DECL_RE.match(raw_line)
        if action_match:
            action_name = action_match.group(1)
            lifted_action_labels.append(action_name)
            action_parameter_types[action_name] = parse_action_parameter_types(action_match.group(2))
            continue

        instance_match = INSTANCE_DECL_RE.match(raw_line)
        if instance_match:
            type_name = normalize_type_name(instance_match.group(1))
            if type_name not in seen_types:
                seen_types.add(type_name)
                object_type_labels.append(type_name)
            for object_name in split_csv_like_values(instance_match.group(2)):
                object_type_by_name[object_name] = type_name

    if any(
        any(_is_numeric_parameter_type(parameter_type) for parameter_type in parameter_types)
        for parameter_types in action_parameter_types.values()
    ) and "integer" not in seen_types:
        object_type_labels.append("integer")

    return lifted_action_labels, object_type_labels, object_type_by_name, action_parameter_types


def fallback_type_for_parameter(parameter_name: str) -> str:
    lowered = parameter_name.lower()
    if lowered.startswith("r"):
        return "robot"
    if lowered.startswith("b"):
        return "pallet"
    if lowered.startswith("p") or lowered in {"depot", "unknown"}:
        return "position"
    raise ValueError(f"Could not infer object type for parameter '{parameter_name}'.")


def _is_numeric_parameter_type(parameter_type: str) -> bool:
    normalized = normalize_type_name(parameter_type)
    return normalized in {"integer", "real", "number", "float", "int"}


def _match_typed_parameters_from_suffix(
    raw_suffix: str,
    expected_types: list[str],
    object_type_by_name: dict[str, str] | None,
) -> list[tuple[str, str]] | None:
    if not expected_types:
        return [] if not raw_suffix else None

    if object_type_by_name is None:
        return None

    objects_by_type: dict[str, list[str]] = {}
    for object_name, object_type in object_type_by_name.items():
        objects_by_type.setdefault(normalize_type_name(object_type), []).append(object_name)
    for object_names in objects_by_type.values():
        object_names.sort(key=len, reverse=True)

    def consume(remaining: str, parameter_index: int) -> list[tuple[str, str]] | None:
        if parameter_index == len(expected_types):
            return [] if not remaining else None

        expected_type = normalize_type_name(expected_types[parameter_index])
        remaining_parameter_count = len(expected_types) - parameter_index

        if _is_numeric_parameter_type(expected_type):
            if not remaining:
                return None
            if "_" in remaining:
                value, next_remaining = remaining.split("_", 1)
            else:
                value, next_remaining = remaining, ""
            if not value:
                return None
            tail = consume(next_remaining, parameter_index + 1)
            if tail is None:
                return None
            return [(expected_type, value), *tail]

        candidates = objects_by_type.get(expected_type, [])
        for object_name in candidates:
            normalized_remaining = canonicalize_identifier(remaining)
            normalized_object_name = canonicalize_identifier(object_name)
            if normalized_remaining == normalized_object_name:
                next_remaining = ""
            elif normalized_remaining.startswith(f"{normalized_object_name}_"):
                next_remaining = remaining[len(object_name) + 1 :]
            else:
                continue
            tail = consume(next_remaining, parameter_index + 1)
            if tail is not None:
                return [(expected_type, object_name), *tail]

        if remaining_parameter_count == 1:
            return [(expected_type, remaining)]

        return None

    return consume(raw_suffix, 0)


def split_ground_action(
    action_str: str,
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str] | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    call_style_match = CALL_STYLE_ACTION_RE.match(action_str)
    if call_style_match:
        action_name = call_style_match.group(1)
        normalized_action_name = canonicalize_identifier(action_name)
        matching_action_name = next(
            (candidate for candidate in action_parameter_types if canonicalize_identifier(candidate) == normalized_action_name),
            None,
        )
        if matching_action_name is None:
            raise ValueError(f"Could not match grounded action '{action_str}' to any action schema in the domain.")

        raw_parameter_block = call_style_match.group(2).strip()
        raw_parameters = split_csv_like_values(raw_parameter_block) if raw_parameter_block else []
        expected_types = action_parameter_types[matching_action_name]
        if len(raw_parameters) > len(expected_types):
            raise ValueError(
                f"Grounded action '{action_str}' has {len(raw_parameters)} parameters, "
                f"but schema '{matching_action_name}' only expects {len(expected_types)}."
            )
        return matching_action_name, list(zip(expected_types[: len(raw_parameters)], raw_parameters))

    normalized_action_str = canonicalize_identifier(action_str)
    for action_name in sorted(action_parameter_types.keys(), key=len, reverse=True):
        normalized_action_name = canonicalize_identifier(action_name)
        if normalized_action_str == normalized_action_name:
            raw_parameters = []
        elif normalized_action_str.startswith(f"{normalized_action_name}_"):
            raw_suffix = action_str[len(action_name) + 1 :]
            if "(" in raw_suffix or ")" in raw_suffix or "," in raw_suffix:
                continue
            expected_types = action_parameter_types[action_name]
            if not raw_suffix:
                raw_parameters = []
            else:
                typed_parameters = _match_typed_parameters_from_suffix(
                    raw_suffix,
                    expected_types,
                    object_type_by_name,
                )
                if typed_parameters is not None:
                    return action_name, typed_parameters
                if len(expected_types) == 1:
                    raw_parameters = [raw_suffix]
                else:
                    raw_parameters = raw_suffix.split("_")
        else:
            continue

        expected_types = action_parameter_types[action_name]
        if len(raw_parameters) > len(expected_types):
            continue
        return action_name, list(zip(expected_types[: len(raw_parameters)], raw_parameters))

    raise ValueError(f"Could not match grounded action '{action_str}' to any action schema in the domain.")


def convert_ground_action_to_flat_tokens(
    action_str: str,
    *,
    object_type_by_name: dict[str, str],
    action_parameter_types: dict[str, list[str]],
) -> list[str]:
    action_name, typed_parameters = split_ground_action(
        action_str,
        action_parameter_types,
        object_type_by_name=object_type_by_name,
    )
    flattened = [action_name]
    for expected_type, parameter_name in typed_parameters:
        parameter_type = object_type_by_name.get(parameter_name, expected_type or fallback_type_for_parameter(parameter_name))
        flattened.extend([parameter_type, parameter_name])
    return flattened


def convert_ground_action_to_split_tokens(
    action_str: str,
    *,
    object_type_by_name: dict[str, str],
    action_parameter_types: dict[str, list[str]],
) -> list[str]:
    action_name, typed_parameters = split_ground_action(
        action_str,
        action_parameter_types,
        object_type_by_name=object_type_by_name,
    )
    return [action_name, *[parameter_name for _, parameter_name in typed_parameters]]


def _abstract_parameter_type_label(parameter_type: str) -> str:
    normalized = normalize_type_name(parameter_type)
    if not normalized:
        raise ValueError("Parameter type label cannot be empty.")
    return normalized[0]


def convert_ground_action_to_abstract_token(
    action_str: str,
    *,
    object_type_by_name: dict[str, str],
    action_parameter_types: dict[str, list[str]],
) -> str:
    action_name, _ = split_ground_action(
        action_str,
        action_parameter_types,
        object_type_by_name=object_type_by_name,
    )
    return action_name


def convert_ground_action_to_abstract_split_tokens(
    action_str: str,
    *,
    object_type_by_name: dict[str, str],
    action_parameter_types: dict[str, list[str]],
) -> list[str]:
    action_name, _ = split_ground_action(
        action_str,
        action_parameter_types,
        object_type_by_name=object_type_by_name,
    )
    return [action_name]


def convert_ground_action_to_labeled_action(
    action_str: str,
    *,
    object_type_by_name: dict[str, str],
    action_parameter_types: dict[str, list[str]],
) -> dict[str, object]:
    action_name, typed_parameters = split_ground_action(
        action_str,
        action_parameter_types,
        object_type_by_name=object_type_by_name,
    )
    return {
        "label": action_name,
        "parameters": [parameter_name for _, parameter_name in typed_parameters],
    }


def build_flat_trace_dataset_payload(
    positive: list[list[str]],
    negative: list[list[str]],
    metadata: dict[str, object],
) -> dict[str, object]:
    return {
        "format": "flat_trace_dataset/v1",
        "positive": positive,
        "negative": negative,
        "metadata": metadata,
    }


def build_labeled_trace_dataset_payload(
    positive: list[list[dict[str, object]]],
    negative: list[list[dict[str, object]]],
    metadata: dict[str, object],
) -> dict[str, object]:
    return {
        "format": "labeled_trace_dataset/v1",
        "positive": positive,
        "negative": negative,
        "metadata": metadata,
    }


def save_json_payload(output_path: pathlib.Path, payload: dict[str, object], indent: int | None = 2) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=indent), encoding="utf-8")
