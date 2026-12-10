import importlib
import os
from pathlib import Path
from examples import ProblemGenerator
from positive_traces_strategy import WithoutPrefixes, JustPrefixes
from utility import fetch_config, is_prefix_of
from typing import Any
from collections.abc import Iterable

os.environ.setdefault("DISABLE_RUSTAMER", "1")

from tamerlite.encoder import Encoder
from tamerlite.core.search_space import State, SearchSpaceABC, Action
from tamerlite.engine import HeuristicParams, TamerLite
from unified_planning.shortcuts import Problem
from functools import cache
from trace_sanitizer import *


def _generate_problem(domain, initial_values, objects, goals) -> Problem:
    problem = domain.clone()
    problem.all_objects.clear()
    problem.explicit_initial_values.clear()
    for o in objects:
        problem.add_object(o)
    for k, v in initial_values.items():
        problem.set_initial_value(k, v)
    for g in goals:
        problem.add_goal(g)
    return problem


def _get_training_set_generator(problems_config: dict[str, Any]) -> ProblemGenerator:
    module = importlib.import_module(problems_config["problem_package"])
    problem_params = [tuple(p) if type(p) == list else p for p in problems_config["problem_params"]]
    problems_generator = getattr(module, problems_config["problem_class"])(*problem_params)
    return problems_generator


def _build_problems_training_set(problems_generator: ProblemGenerator,
                                 problems_id_training_set: Iterable) -> dict[int, Problem]:
    problems_training_set: dict[int, Problem] = {}
    problems_id_set = set(problems_id_training_set)
    domain = problems_generator.domain()

    for i, (initial_values, objects, goals) in enumerate(problems_generator.get_problems()):
        if i in problems_id_set:
            problem = _generate_problem(domain, initial_values, objects, goals)
            problems_training_set[i] = problem

    return problems_training_set


def _build_encoder(training_problem: Problem):
    with training_problem.environment.factory.Compiler(
            compilation_kind="GROUNDING", problem_kind=training_problem.kind) as compiler:
        compilation_res = compiler.compile(training_problem)
        grounded_problem = compilation_res.problem

    encoder = Encoder(
        problem=grounded_problem,
        lifted_problem=training_problem,
        map_back_action_instance=compilation_res.map_back_action_instance,
        symmetry_breaking=False,
    )
    return encoder


def _get_problems_generator(config_path: Path) -> ProblemGenerator:
    config = fetch_config(config_path)
    problems_config = config["problems_config"]
    return _get_training_set_generator(problems_config)


@cache
def _build_planning_state_from_trace(closest_state: State, action: Action,
                                     search_space: SearchSpaceABC):
    return search_space.get_successor_state(closest_state, action)


def _get_trace_from_state(mapping_action_name_to_planning_action: dict[str, Action],
                          state: State) -> tuple[str, ...]:
    reverse_mapping: dict[int, str] = {
        action.idx: action_name
        for action_name, action in mapping_action_name_to_planning_action.items()
    }
    trace: tuple[str, ...] = ()
    for action in _extract_actions_from_state_path(state):
        action_name = reverse_mapping.get(action.idx)
        assert action_name is not None, f"Action with idx={action.idx} not found."
        trace = trace + (action_name,)

    return trace


def _extract_actions_from_state_path(state: State) -> list[Action]:
    actions = []
    for action_tuple in state.path:
        actions.append(action_tuple[0])
    return actions


def negative_traces_refined_wrt_tsbt_generator(
    config_path: Path,
    trace_sanitizer_factory: TraceSanitizerFactory,
):
    yield from (
        trace
        for _, trace in negative_traces_refined_wrt_tsbt_by_problem_generator(
            config_path,
            trace_sanitizer_factory,
        )
    )


def negative_traces_refined_wrt_tsbt_by_problem_generator(
    config_path: Path,
    trace_sanitizer_factory: TraceSanitizerFactory,
):
    negative_traces_from_rl_to_refine = {
        problem_id: set(traces)
        for problem_id, traces in trace_sanitizer_factory.with_strategy(
            WithoutPrefixes()
        ).negative_traces_by_problem.items()
    }
    conter_negative_traces_before_refinement = sum(
        len(traces) for traces in negative_traces_from_rl_to_refine.values()
    )
    counter = 0
    for problem_id, true_bad_trace in true_shortest_bad_traces_by_problem_generator(
        config_path,
        trace_sanitizer_factory,
    ):
        negative_traces_to_remove = {
            trace for trace in negative_traces_from_rl_to_refine.get(problem_id, set())
            if is_prefix_of(true_bad_trace, trace)
        }
        negative_traces_from_rl_to_refine.setdefault(problem_id, set()).difference_update(
            negative_traces_to_remove
        )
        counter += 1
        yield problem_id, true_bad_trace

    print(
        f"the negative traces dataSet before refinement contains {conter_negative_traces_before_refinement} traces"
    )
    print(f"there are {counter} True bad traces")
    for problem_id, traces in negative_traces_from_rl_to_refine.items():
        for trace in traces:
            yield problem_id, trace


def true_shortest_bad_traces_generator(
    config_path: Path,
    trace_sanitizer_factory: TraceSanitizerFactory,
):
    yield from (
        trace
        for _, trace in true_shortest_bad_traces_by_problem_generator(
            config_path,
            trace_sanitizer_factory,
        )
    )


def true_shortest_bad_traces_by_problem_generator(
    config_path: Path,
    trace_sanitizer_factory: TraceSanitizerFactory,
):
    trace_sanitizer_no_prefixes = trace_sanitizer_factory.with_strategy(WithoutPrefixes())
    raw_traces = trace_sanitizer_no_prefixes.traces
    if pd is not None and not isinstance(raw_traces, list):
        training_problem_ids = raw_traces["problem_id"].unique()
    else:
        training_problem_ids = sorted({row.problem_id for row in raw_traces})

    problems_generator: ProblemGenerator = _get_problems_generator(config_path)
    problems_training_set: dict[int, Problem] = _build_problems_training_set(
        problems_generator, training_problem_ids)

    tamerlite = TamerLite()

    prefixes_positive_traces: set[tuple[str, ...]] = trace_sanitizer_factory.with_strategy(
        JustPrefixes()).all_positive_traces

    positive_traces: dict[int, set] = trace_sanitizer_no_prefixes.positive_traces_by_problem

    for id, traces in positive_traces.items():

        encoder = _build_encoder(problems_training_set[id])
        search_space = encoder._search_space
        mapping_action_name_to_planning_action: dict[str, Action] = encoder._action_by_name
        #print(mapping_action_name_to_planning_action)

        #print(f" initial values={problems_training_set[id].initial_values}")
        initial_state_problem: State = search_space.initial_state(None)

        admissible_heuristic, _ = tamerlite._get_heuristic(params=HeuristicParams(heuristic="hmax"),
                                                           heuristic=None,
                                                           encoder=encoder)
        for trace in traces:
            current_state = initial_state_problem
            #print(current_state)
            assert current_state is not None
            length_trace = len(trace)

            for index, action_name in enumerate(trace):

                planning_action = mapping_action_name_to_planning_action[action_name]

                planning_state_from_next_prefix = _build_planning_state_from_trace(
                    current_state,
                    planning_action,
                    search_space,
                )
                if planning_state_from_next_prefix is None:
                    print(
                        "[WARN] Skipping an unreplayable positive trace: "
                        f"problem_id={id}, action {action_name!r} at index {index}",
                        flush=True,
                    )
                    break
                #print(planning_state_from_next_prefix)

                distance_to_goal = length_trace - index

                for bad_candidate_successor_state in search_space.get_successor_states(
                        current_state):
                    if bad_candidate_successor_state == planning_state_from_next_prefix:
                        continue

                    bad_candidate_trace = _get_trace_from_state(
                        mapping_action_name_to_planning_action, bad_candidate_successor_state)
                    if bad_candidate_trace in prefixes_positive_traces:
                        print("skipped: in positive traces")
                        print(f"bad candidate trace: {bad_candidate_trace}")
                        continue

                    h_bad_candidate_successor_state = admissible_heuristic.eval(
                        bad_candidate_successor_state, search_space)

                    if h_bad_candidate_successor_state is None:
                        continue

                    print(f"h={h_bad_candidate_successor_state}, distance={distance_to_goal}")

                    if h_bad_candidate_successor_state > distance_to_goal:
                        yield id, bad_candidate_trace

                current_state = planning_state_from_next_prefix

    print(f"there are {len(prefixes_positive_traces)} good prefixes of subpotimal traces")
    print(f"there are {len(trace_sanitizer_no_prefixes.all_positive_traces)} subpotimal traces")
    print(f"the training set consists of {problems_generator.size()} planning problems")
