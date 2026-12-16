from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from trace_preprocessing.trace_conversion_utils import read_domain_symbols


PROFILE_SET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
TYPE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SINGLE_ABSTRACT_PROFILE = ("",)
PROFILE_FEATURE_ORDER = (
    "goals-init",
    "compact",
    "no-neg",
    "const-actions",
)


@dataclass(frozen=True)
class ProfileSet:
    name: str
    profiles: tuple[tuple[str, ...], ...]
    features: tuple[str, ...]
    kind: str
    resolved_method: str
    digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "profiles": [list(profile) for profile in self.profiles],
            "features": list(self.features),
            "kind": self.kind,
            "resolved_method": self.resolved_method,
            "digest": self.digest,
        }


def profile_digest(
    profiles: tuple[tuple[str, ...], ...],
    features: tuple[str, ...] = (),
) -> str:
    canonical = json.dumps(
        {
            "profiles": [list(profile) for profile in profiles],
            "features": list(features),
        },
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_features(set_name: str, raw_features: object) -> tuple[str, ...]:
    if raw_features is None:
        requested: dict[str, bool] = {}
    elif isinstance(raw_features, list):
        if not all(isinstance(feature, str) for feature in raw_features):
            raise ValueError(
                f"Profile set '{set_name}' has a non-string entry in 'features'."
            )
        normalized = [feature.strip().lower() for feature in raw_features]
        duplicates = sorted(
            feature for feature in set(normalized) if normalized.count(feature) > 1
        )
        if duplicates:
            raise ValueError(
                f"Profile set '{set_name}' contains duplicate feature(s): "
                f"{', '.join(duplicates)}."
            )
        requested = {feature: True for feature in normalized}
    elif isinstance(raw_features, dict):
        requested = {}
        for raw_feature, enabled in raw_features.items():
            feature = str(raw_feature).strip().lower()
            if not isinstance(enabled, bool):
                raise ValueError(
                    f"Feature '{raw_feature}' in profile set '{set_name}' must be true or false."
                )
            requested[feature] = enabled
    else:
        raise ValueError(
            f"Profile set '{set_name}' must define 'features' as a list or object."
        )

    unknown = sorted(set(requested) - set(PROFILE_FEATURE_ORDER))
    if unknown:
        raise ValueError(
            f"Profile set '{set_name}' contains unknown feature(s): {', '.join(unknown)}. "
            f"Available features: {', '.join(PROFILE_FEATURE_ORDER)}."
        )

    goals_init = requested.get("goals-init", False)
    compact = requested.get("compact", goals_init)
    no_neg = requested.get("no-neg", goals_init)
    const_actions = requested.get("const-actions", False)
    if (compact or no_neg) and not goals_init:
        raise ValueError(
            f"Profile set '{set_name}' enables compact/no-neg without goals-init."
        )

    enabled = {
        "goals-init": goals_init,
        "compact": compact,
        "no-neg": no_neg,
        "const-actions": const_actions,
    }
    return tuple(feature for feature in PROFILE_FEATURE_ORDER if enabled[feature])


def _parse_profiles(set_name: str, raw_profiles: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(raw_profiles, list) or not raw_profiles:
        raise ValueError(
            f"Profile set '{set_name}' must define a non-empty 'profiles' list."
        )

    profiles: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for index, raw_profile in enumerate(raw_profiles):
        if not isinstance(raw_profile, list) or not raw_profile:
            raise ValueError(
                f"Profile {index} in set '{set_name}' must be a non-empty list of type names."
            )
        if not all(isinstance(part, str) for part in raw_profile):
            raise ValueError(
                f"Profile {index} in set '{set_name}' contains a non-string type name."
            )

        stripped = tuple(part.strip() for part in raw_profile)
        if stripped == SINGLE_ABSTRACT_PROFILE:
            profile = SINGLE_ABSTRACT_PROFILE
        else:
            if any(not part for part in stripped):
                raise ValueError(
                    f"Profile {index} in set '{set_name}' contains an empty type name. "
                    'Only the standalone profile [""] is allowed.'
                )
            invalid_types = [part for part in stripped if TYPE_NAME_RE.fullmatch(part) is None]
            if invalid_types:
                raise ValueError(
                    f"Profile {index} in set '{set_name}' contains invalid type name(s): "
                    f"{', '.join(invalid_types)}."
                )
            profile = tuple(part.lower() for part in stripped)

        if profile in seen:
            raise ValueError(
                f"Profile set '{set_name}' contains duplicate profile {list(profile)!r}."
            )
        seen.add(profile)
        profiles.append(profile)

    normalized = tuple(profiles)
    if SINGLE_ABSTRACT_PROFILE in normalized and normalized != (SINGLE_ABSTRACT_PROFILE,):
        raise ValueError(
            f"Profile set '{set_name}' mixes the single-abstract profile [\"\"] "
            "with typed profiles. Define them as separate profile sets."
        )
    return normalized


def load_profile_sets(path: Path) -> dict[str, ProfileSet]:
    path = path.resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"Profiles file does not exist: {path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in profiles file {path}: {error}") from error

    if not isinstance(payload, dict):
        raise ValueError(f"Profiles file {path} must contain a JSON object.")
    schema_version = payload.get("schema_version", 1)
    if schema_version != 1:
        raise ValueError(
            f"Unsupported profile-set schema version {schema_version!r} in {path}; expected 1."
        )
    raw_sets = payload.get("profile_sets")
    if not isinstance(raw_sets, dict) or not raw_sets:
        raise ValueError(f"Profiles file {path} must define a non-empty 'profile_sets' object.")

    resolved: dict[str, ProfileSet] = {}
    for raw_name, raw_definition in raw_sets.items():
        name = str(raw_name).strip().lower()
        if PROFILE_SET_NAME_RE.fullmatch(name) is None:
            raise ValueError(
                f"Invalid profile-set name '{raw_name}'. Use lowercase letters, digits, "
                "underscores, and hyphens, starting with a letter or digit."
            )
        if name in resolved:
            raise ValueError(f"Duplicate normalized profile-set name '{name}'.")
        if not isinstance(raw_definition, dict):
            raise ValueError(f"Profile set '{name}' must be a JSON object.")

        profiles = _parse_profiles(name, raw_definition.get("profiles"))
        features = _parse_features(name, raw_definition.get("features"))
        is_single_abstract = profiles == (SINGLE_ABSTRACT_PROFILE,)
        if is_single_abstract and features:
            raise ValueError(
                f"Profile set '{name}' resolves to single_abstract and cannot enable features."
            )
        resolved[name] = ProfileSet(
            name=name,
            profiles=profiles,
            features=features,
            kind="single_dfa" if is_single_abstract else "multi_dfa",
            resolved_method="single_abstract" if is_single_abstract else f"multi-profile-{name}",
            digest=profile_digest(profiles, features),
        )
    return resolved


def select_profile_sets(
    profile_sets: dict[str, ProfileSet],
    selected_names: Iterable[str],
) -> list[ProfileSet]:
    requested = [str(name).strip().lower() for name in selected_names if str(name).strip()]
    if not requested:
        return list(profile_sets.values())

    unknown = [name for name in requested if name not in profile_sets]
    if unknown:
        raise ValueError(
            f"Unknown profile set(s): {', '.join(unknown)}. "
            f"Available sets: {', '.join(profile_sets)}."
        )
    return [profile_sets[name] for name in dict.fromkeys(requested)]


def validate_profile_types(profile_sets: Iterable[ProfileSet], domain_path: Path) -> None:
    _, object_type_labels, _, _ = read_domain_symbols(domain_path)
    known_types = {object_type.lower() for object_type in object_type_labels}
    for profile_set in profile_sets:
        unknown_types = sorted(
            {
                object_type
                for profile in profile_set.profiles
                for object_type in profile
                if object_type and object_type not in known_types
            }
        )
        if unknown_types:
            raise ValueError(
                f"Profile set '{profile_set.name}' contains type(s) not declared by "
                f"{domain_path}: {', '.join(unknown_types)}. "
                f"Known types: {', '.join(sorted(known_types))}."
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and resolve named profile sets.")
    parser.add_argument("--profiles-file", type=Path, required=True)
    parser.add_argument(
        "--domain",
        type=Path,
        default=None,
        help="Optional ANML domain used to validate every selected type name.",
    )
    parser.add_argument(
        "--profile-sets",
        default="",
        help="Comma-separated profile-set names. By default, resolve every set.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "tsv"),
        default="json",
        help="Output format used by training orchestration.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        available = load_profile_sets(args.profiles_file)
        selected = select_profile_sets(available, args.profile_sets.split(","))
        if args.domain is not None:
            validate_profile_types(selected, args.domain)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    if args.format == "json":
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "source": str(args.profiles_file),
                    "profile_sets": [profile_set.to_dict() for profile_set in selected],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    for profile_set in selected:
        encoded_profiles = ";".join(",".join(profile) for profile in profile_set.profiles) or "-"
        encoded_features = ",".join(profile_set.features) or "-"
        print(
            "\t".join(
                (
                    profile_set.name,
                    profile_set.kind,
                    profile_set.resolved_method,
                    profile_set.digest,
                    encoded_features,
                    encoded_profiles,
                )
            )
        )


if __name__ == "__main__":
    main()
