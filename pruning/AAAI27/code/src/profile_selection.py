from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from trace_conversion_utils import (
    _is_numeric_parameter_type,
    canonical_parameter_type,
    read_domain_symbols,
)


Profile = tuple[str, ...]


@dataclass(frozen=True)
class ProfileSelectionContext:
    object_type_labels: tuple[str, ...]
    action_parameter_types: dict[str, list[str]]
    object_type_by_name: dict[str, str]
    include_integer_profiles: bool = False


def normalize_profiles(profiles: Iterable[Sequence[str]]) -> list[Profile]:
    seen = set()
    normalized = []
    for profile in profiles:
        current = tuple(str(part).strip().lower() for part in profile if str(part).strip())
        if not current or current in seen:
            continue
        seen.add(current)
        normalized.append(current)
    return normalized


def select_unary_profiles(context: ProfileSelectionContext) -> list[Profile]:
    return [(object_type,) for object_type in context.object_type_labels]


def select_action_signature_profiles(context: ProfileSelectionContext) -> list[Profile]:
    profiles = []
    for _, parameter_types in context.action_parameter_types.items():
        if context.include_integer_profiles:
            profile = tuple(
                canonical_parameter_type(parameter_type)
                for parameter_type in parameter_types
            )
        else:
            profile = tuple(
                canonical_parameter_type(parameter_type)
                for parameter_type in parameter_types
                if not _is_numeric_parameter_type(parameter_type)
            )
        if profile:
            profiles.append(profile)
    return normalize_profiles(profiles)


def select_repeated_type_cores_with_unary_types(context: ProfileSelectionContext) -> list[Profile]:
    profiles = list(select_unary_profiles(context))
    for action_profile in select_action_signature_profiles(context):
        repeated_types = {
            current_type
            for current_type in action_profile
            if action_profile.count(current_type) > 1
        }
        subprofile = tuple(current_type for current_type in action_profile if current_type in repeated_types)
        if len(subprofile) >= 2:
            profiles.append(subprofile)
    return normalize_profiles(profiles)


PROFILE_SELECTION_METHOD_ALIASES: dict[str, str] = {
    "unary": "unary",
    "unary_types": "unary",
    "action": "action",
    "action_signatures": "action",
    "repeated": "repeated",
    "repeated_type_cores_with_unary_types": "repeated",
}


PROFILE_SELECTION_METHODS: dict[str, Callable[[ProfileSelectionContext], list[Profile]]] = {
    "unary": select_unary_profiles,
    "action": select_action_signature_profiles,
    "repeated": select_repeated_type_cores_with_unary_types,
}


def canonicalize_selector_name(name: str) -> str:
    normalized = str(name).strip().lower()
    canonical = PROFILE_SELECTION_METHOD_ALIASES.get(normalized)
    if canonical is None:
        available = ", ".join(sorted(PROFILE_SELECTION_METHODS))
        raise ValueError(f"Unknown profile selector '{name}'. Available selectors: {available}.")
    return canonical


def parse_explicit_profiles(
    raw_profiles: Iterable[str],
    object_type_labels: Sequence[str],
) -> list[Profile]:
    known_types = {label.lower(): label.lower() for label in object_type_labels}
    parsed_profiles = []
    for raw_profile in raw_profiles:
        profile = tuple(part.strip().lower() for part in raw_profile.split(",") if part.strip())
        if not profile:
            raise ValueError("Empty tuple profile is not allowed.")
        normalized = []
        for object_type in profile:
            canonical = known_types.get(object_type.lower())
            if canonical is None:
                raise ValueError(
                    f"Unknown object type '{object_type}' in tuple profile '{raw_profile}'. "
                    f"Known types: {', '.join(object_type_labels)}"
                )
            normalized.append(canonical)
        parsed_profiles.append(tuple(normalized))
    return normalize_profiles(parsed_profiles)


def build_selection_context(
    *,
    object_type_labels: Sequence[str],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
    include_integer_profiles: bool = False,
) -> ProfileSelectionContext:
    normalized_type_labels = tuple(canonical_parameter_type(label) for label in object_type_labels)
    if not include_integer_profiles:
        normalized_type_labels = tuple(label for label in normalized_type_labels if label != "integer")
    return ProfileSelectionContext(
        object_type_labels=normalized_type_labels,
        action_parameter_types={
            str(action_name): [canonical_parameter_type(parameter_type) for parameter_type in parameter_types]
            for action_name, parameter_types in action_parameter_types.items()
        },
        object_type_by_name={
            str(object_name): str(object_type).lower()
            for object_name, object_type in object_type_by_name.items()
        },
        include_integer_profiles=include_integer_profiles,
    )


def select_profiles(
    *,
    object_type_labels: Sequence[str],
    action_parameter_types: dict[str, list[str]],
    object_type_by_name: dict[str, str],
    selector_names: Sequence[str],
    explicit_profiles: Sequence[str] = (),
    include_integer_profiles: bool = False,
) -> list[Profile]:
    context = build_selection_context(
        object_type_labels=object_type_labels,
        action_parameter_types=action_parameter_types,
        object_type_by_name=object_type_by_name,
        include_integer_profiles=include_integer_profiles,
    )

    selected = []
    for selector_name in selector_names:
        selector = PROFILE_SELECTION_METHODS.get(selector_name)
        if selector is None:
            raise ValueError(
                f"Unknown profile selector '{selector_name}'. "
                f"Available selectors: {', '.join(sorted(PROFILE_SELECTION_METHODS))}"
            )
        selected.extend(selector(context))

    if explicit_profiles:
        selected.extend(parse_explicit_profiles(explicit_profiles, context.object_type_labels))

    normalized = normalize_profiles(selected)
    if not normalized:
        raise ValueError("Profile selection produced no profiles.")
    return normalized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select tuple profiles to track for multi-automata training.",
    )
    parser.add_argument("--domain", type=Path, required=True, help="Path to the ANML domain file.")
    parser.add_argument(
        "--selector",
        action="append",
        default=[],
        help=(
            "Profile-selection method to apply. "
            f"Available: {', '.join(sorted(PROFILE_SELECTION_METHODS))}. "
            "Can be passed multiple times."
        ),
    )
    parser.add_argument(
        "--tuple-profile",
        action="append",
        default=[],
        help="Explicit ordered profile such as 'waypoint,waypoint'. Can be passed multiple times.",
    )
    parser.add_argument(
        "--add-integer-monitor",
        action="store_true",
        help="Include integer pseudo-type profiles when numeric action parameters are present.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    _, object_type_labels, object_type_by_name, action_parameter_types = read_domain_symbols(args.domain)
    selector_names = list(args.selector) or ["unary_types"]
    profiles = select_profiles(
        object_type_labels=object_type_labels,
        action_parameter_types=action_parameter_types,
        object_type_by_name=object_type_by_name,
        selector_names=selector_names,
        explicit_profiles=args.tuple_profile,
        include_integer_profiles=args.add_integer_monitor,
    )
    print(
        json.dumps(
            {
                "domain": str(args.domain),
                "selectors": selector_names,
                "explicit_profiles": list(args.tuple_profile),
                "integer_profiles_enabled": args.add_integer_monitor,
                "profiles": [list(profile) for profile in profiles],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
