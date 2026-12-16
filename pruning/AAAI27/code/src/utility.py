from collections.abc import Iterable
import json


def find_different_actions_trace(trace: tuple[str, ...]):
    founded_actions_pre_pick = set()
    founded_actions_after_pick = set()
    is_pick_encountered = False
    for action in trace:
        if action == "pick_robot":
            is_pick_encountered = True
            continue
        if is_pick_encountered:
            founded_actions_after_pick.add(action)
        else:
            founded_actions_pre_pick.add(action)
    return founded_actions_pre_pick, founded_actions_after_pick


def get_opposite_action(action: str):
    if action == "moveRight_robot":
        return "moveLeft_robot"
    if action == "moveLeft_robot":
        return "moveRight_robot"
    if action == "moveUp_robot":
        return "moveDown_robot"
    if action == "moveDown_robot":
        return "moveUp_robot"


def shortest_bad_traces_generator(all_optimal_traces_plus_prefixes: set[tuple[str, ...]]):
    for trace in all_optimal_traces_plus_prefixes:
        founded_actions_pre_pick, founded_actions_after_pick = find_different_actions_trace(trace)
        if trace[-1] == "pick_robot":
            continue
        if len(founded_actions_after_pick) == 0:
            founded_actions = founded_actions_pre_pick
        else:
            founded_actions = founded_actions_after_pick

        for action in founded_actions:
            bad_trace = trace + (get_opposite_action(action),)
            if bad_trace not in all_optimal_traces_plus_prefixes:
                yield bad_trace


def prefixes_trace_generator(trace: tuple[str, ...]):
    yield tuple()
    for prefix_length in range(1, len(trace)):
        yield (trace[:prefix_length])


def prefixes_good_traces_generator(all_optimal_traces: Iterable[tuple[str, ...]]):
    for trace in all_optimal_traces:
        yield from prefixes_trace_generator(trace)


def is_prefix_of(prefix: tuple[str, ...], trace: tuple[str, ...]):
    return trace[:len(prefix)] == prefix


def fetch_config(config_path):
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not Found: {config_path}")
    with open(config_path, 'r') as f:
        return json.load(f)
