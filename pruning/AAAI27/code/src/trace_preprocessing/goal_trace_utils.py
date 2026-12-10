from __future__ import annotations

from typing import Iterable

from trace_conversion_utils import normalize_type_name

INIT_START_TOKEN = "<INIT>"
GOAL_START_TOKEN = "<GOAL>"
TRACE_START_TOKEN = "<TRACE>"


def _render_symbol(name: str, parameters: list[str]) -> str:
    if not parameters:
        return name
    return f"{name}({','.join(parameters)})"


def _extract_goal_literal(goal) -> tuple[bool, object, object | None] | None:
    if getattr(goal, "is_not", lambda: False)():
        if len(goal.args) != 1:
            raise ValueError(f"Unsupported goal expression: malformed negation '{goal}'.")
        extracted = _extract_goal_literal(goal.args[0])
        if extracted is None:
            raise ValueError(
                "Unsupported goal expression: negation is only supported over fluent atoms "
                f"or fluent equalities. Received '{goal}'."
            )
        is_negated, atom, value = extracted
        return (not is_negated), atom, value
    if getattr(goal, "is_fluent_exp", lambda: False)():
        return False, goal, None
    if getattr(goal, "is_equals", lambda: False)():
        if len(goal.args) != 2:
            raise ValueError(f"Unsupported goal expression: malformed equality '{goal}'.")
        lhs, rhs = goal.args
        if getattr(lhs, "is_fluent_exp", lambda: False)():
            return False, lhs, rhs
        if getattr(rhs, "is_fluent_exp", lambda: False)():
            return False, rhs, lhs
        raise ValueError(
            "Unsupported goal expression: equality goals must compare a fluent expression "
            f"against a constant or object term. Received '{goal}'."
        )
    return None


def _iter_goal_literals(goal) -> Iterable[tuple[bool, object, object | None]]:
    if getattr(goal, "is_and", lambda: False)():
        for child in goal.args:
            yield from _iter_goal_literals(child)
        return

    extracted = _extract_goal_literal(goal)
    if extracted is not None:
        yield extracted
        return

    raise ValueError(
        "Unsupported goal expression. Supported fragment is a conjunction of fluent literals "
        f"and fluent equalities. Received '{goal}'."
    )


def _render_profile_term(
    term,
    *,
    focus_parameter_to_slot: dict[str, str],
    focus_types: set[str],
    placeholders_by_type: dict[str, str],
    object_type_by_name: dict[str, str],
    abstract_other_objects: bool,
) -> str:
    term_name = str(term)
    normalized_type = normalize_type_name(object_type_by_name.get(term_name, ""))
    if term_name in focus_parameter_to_slot:
        return f"*{focus_parameter_to_slot[term_name]}*"
    if abstract_other_objects and normalized_type in focus_types and normalized_type:
        return f"~{placeholders_by_type.get(normalized_type, normalized_type)}"
    if abstract_other_objects and normalized_type:
        return placeholders_by_type.get(normalized_type, normalized_type)
    if getattr(term, "is_bool_constant", lambda: False)():
        return "true" if bool(getattr(term, "bool_constant_value")()) else "false"
    if getattr(term, "is_int_constant", lambda: False)():
        integer_placeholder = placeholders_by_type.get("integer", "i")
        if abstract_other_objects and "integer" in focus_types:
            return f"~{integer_placeholder}"
        if abstract_other_objects:
            return "INT"
        return str(getattr(term, "int_constant_value")())
    if getattr(term, "is_real_constant", lambda: False)():
        return "REAL" if abstract_other_objects else str(term)
    if getattr(term, "is_object_exp", lambda: False)():
        object_name = str(term.object())
        normalized_type = normalize_type_name(object_type_by_name.get(object_name, ""))
        if object_name in focus_parameter_to_slot:
            return f"*{focus_parameter_to_slot[object_name]}*"
        if abstract_other_objects and normalized_type in focus_types and normalized_type:
            return f"~{placeholders_by_type.get(normalized_type, normalized_type)}"
        if abstract_other_objects and normalized_type:
            return placeholders_by_type.get(normalized_type, normalized_type)
        return object_name
    return term_name


def goal_tokens_for_single_abstract(goals: Iterable[object]) -> list[str]:
    tokens = []
    for goal in goals:
        for is_negated, atom, value in _iter_goal_literals(goal):
            token = atom.fluent().name
            if value is not None:
                token = f"{token}={value}"
            if is_negated:
                token = f"not_{token}"
            tokens.append(token)
    return sorted(tokens)


def add_state_trace_markers(
    init_tokens: Iterable[str],
    goal_tokens: Iterable[str],
    trace_tokens: Iterable[str],
) -> tuple[str, ...]:
    init_prefix = tuple(init_tokens)
    goal_prefix = tuple(goal_tokens)
    trace = tuple(trace_tokens)
    parts = []
    if init_prefix:
        parts.extend((INIT_START_TOKEN, *init_prefix))
    if not goal_prefix:
        if not parts:
            return trace
        return (*parts, TRACE_START_TOKEN, *trace)
    parts.extend((GOAL_START_TOKEN, *goal_prefix, TRACE_START_TOKEN))
    return (*parts, *trace)


def add_goal_trace_markers(goal_tokens: Iterable[str], trace_tokens: Iterable[str]) -> tuple[str, ...]:
    return add_state_trace_markers((), goal_tokens, trace_tokens)


def goal_tokens_for_profile(
    goals: Iterable[object],
    *,
    profile_types: tuple[str, ...],
    focus_tuple: tuple[str, ...],
    slot_placeholders: tuple[str, ...],
    placeholders_by_type: dict[str, str],
    object_type_by_name: dict[str, str],
    abstract_other_objects: bool,
) -> list[str]:
    focus_parameter_to_slot = {
        focus_object: slot_placeholder
        for focus_object, slot_placeholder in zip(focus_tuple, slot_placeholders)
    }
    focus_types = set(profile_types)
    tokens = []

    for goal in goals:
        for is_negated, atom, value in _iter_goal_literals(goal):
            parameter_terms = list(atom.args)
            parameter_names = [str(argument) for argument in parameter_terms]
            if parameter_names and not any(parameter_name in focus_parameter_to_slot for parameter_name in parameter_names):
                continue

            rendered_parameters = [
                _render_profile_term(
                    parameter_term,
                    focus_parameter_to_slot=focus_parameter_to_slot,
                    focus_types=focus_types,
                    placeholders_by_type=placeholders_by_type,
                    object_type_by_name=object_type_by_name,
                    abstract_other_objects=abstract_other_objects,
                )
                for parameter_term in parameter_terms
            ]

            token = _render_symbol(atom.fluent().name, rendered_parameters)
            if value is not None:
                rendered_value = _render_profile_term(
                    value,
                    focus_parameter_to_slot=focus_parameter_to_slot,
                    focus_types=focus_types,
                    placeholders_by_type=placeholders_by_type,
                    object_type_by_name=object_type_by_name,
                    abstract_other_objects=abstract_other_objects,
                )
                token = f"{token}={rendered_value}"
            if is_negated:
                token = f"not_{token}"
            tokens.append(token)

    return sorted(tokens)


def init_tokens_for_profile(
    initial_values: dict[object, object],
    *,
    profile_types: tuple[str, ...],
    focus_tuple: tuple[str, ...],
    slot_placeholders: tuple[str, ...],
    placeholders_by_type: dict[str, str],
    object_type_by_name: dict[str, str],
    abstract_other_objects: bool,
    include_negative_predicates: bool = True,
    deduplicate_tokens: bool = False,
) -> list[str]:
    focus_parameter_to_slot = {
        focus_object: slot_placeholder
        for focus_object, slot_placeholder in zip(focus_tuple, slot_placeholders)
    }
    focus_types = set(profile_types)
    tokens = []

    for atom, value in initial_values.items():
        if not getattr(atom, "is_fluent_exp", lambda: False)():
            continue

        parameter_terms = list(atom.args)
        parameter_names = [str(argument) for argument in parameter_terms]
        value_name = str(getattr(value, "object", lambda: value)()) if getattr(value, "is_object_exp", lambda: False)() else str(value)
        if not any(
            parameter_name in focus_parameter_to_slot for parameter_name in parameter_names
        ) and value_name not in focus_parameter_to_slot:
            continue

        rendered_parameters = [
            _render_profile_term(
                parameter_term,
                focus_parameter_to_slot=focus_parameter_to_slot,
                focus_types=focus_types,
                placeholders_by_type=placeholders_by_type,
                object_type_by_name=object_type_by_name,
                abstract_other_objects=abstract_other_objects,
            )
            for parameter_term in parameter_terms
        ]
        token = _render_symbol(atom.fluent().name, rendered_parameters)
        if getattr(value, "is_bool_constant", lambda: False)():
            if not bool(getattr(value, "bool_constant_value")()):
                if not include_negative_predicates:
                    continue
                token = f"not_{token}"
        else:
            rendered_value = _render_profile_term(
                value,
                focus_parameter_to_slot=focus_parameter_to_slot,
                focus_types=focus_types,
                placeholders_by_type=placeholders_by_type,
                object_type_by_name=object_type_by_name,
                abstract_other_objects=abstract_other_objects,
            )
            token = f"{token}={rendered_value}"
        tokens.append(token)

    if deduplicate_tokens:
        tokens = sorted(set(tokens))
        return tokens
    return sorted(tokens)
