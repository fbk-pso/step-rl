import heapq
import time
from itertools import count
from typing import AbstractSet
from examples import ProblemGenerator
from .abstract_trace_sanitizer import AbstractTraceSanitizer
from collections.abc import Iterable, Iterator, Mapping
from tamerlite.encoder import Encoder
from tamerlite.core.search_space import State, SearchSpaceABC, Action
from tamerlite.core.search import PrioritizedItem, state_representation
from tamerlite.core.heuristics import Heuristic
from tamerlite.engine import HeuristicParams, TamerLite, dataclass
from unified_planning.shortcuts import Problem
from functools import cache
from utils import deprecated
from tqdm import tqdm
from .types import TraceType


@dataclass
class PrioritizedItemCustom(PrioritizedItem):

    def __lt__(self, other):
        if self.heuristic < other.heuristic:
            return False
        if self.heuristic > other.heuristic:
            return True
        return len(self.state.todo) < len(other.state.todo)


def generate_traces_via_wastar(
    problems_generator: ProblemGenerator,
    tamerlite: TamerLite,
    trace_sanitizer: AbstractTraceSanitizer,
    proper_prefixes_positive_traces: AbstractSet[TraceType],
    pbars: dict | None,
    timeout: int,
    problem_id: int | None = None,
):
    positive_traces: dict[int, set] = trace_sanitizer.positive_traces_by_problem
    problem_ids_training_set = trace_sanitizer.traces["problem_id"]

    if problem_id is not None:
        traces = positive_traces.get(problem_id, None)
        assert traces is not None
        positive_traces = {problem_id: traces}
        problem_ids_training_set = problem_ids_training_set[problem_ids_training_set == problem_id]

    problems_training_set: dict[int, Problem] = _build_problems_training_set(
        problems_generator,
        problem_ids_training_set,
    )

    if pbars is None:
        pbars = {}

    pbars.update({
        "expanded_states": tqdm(
            desc="Expanded states",
            position=0,
            unit="",
        ),
        "candidate_negative_less": tqdm(
            desc="Bad traces less found",
            position=1,
            unit="",
        ),
        "candidate_negative_same": tqdm(
            desc="Bad traces same found",
            position=2,
            unit="",
        ),
        "positive_same": tqdm(
            desc="Same-length good traces",
            position=3,
            unit="",
        ),
        "positive_less": tqdm(
            desc="Shorter good traces",
            position=4,
            unit="",
        ),
        "min_length_bad_traces_v": tqdm(
            desc="min length bad traces value",
            position=5,
            unit="",
        ),
        "min_length_positive_traces_found_v": tqdm(
            desc="length optimal traces value",
            position=6,
            unit="",
        )
    })

    try:
        for id, traces in positive_traces.items():

            for pbar in pbars.values():
                pbar.reset()

            #to rewrite in order to scan traces just one time
            length_optimal_traces = len(max(traces, key=len))
            optimal_traces = {trace for trace in traces if len(trace) == length_optimal_traces}

            encoder = _build_encoder(problems_training_set[id])
            mapping_action_name_to_planning_action: dict[str, Action] = encoder._action_by_name
            planning_action_to_name: dict[int, str] = {
                action.idx: action_name
                for action_name, action in mapping_action_name_to_planning_action.items()
            }
            admissible_heuristic, _ = tamerlite._get_heuristic(
                params=HeuristicParams(heuristic="hmax"),
                heuristic=None,
                encoder=encoder,
            )

            candidate_bad_states_generator = _find_initial_deviations(
                encoder=encoder,
                positive_traces=optimal_traces,
                proper_prefixes_positive_traces=proper_prefixes_positive_traces,
            )

            pbars["min_length_bad_traces_v"].n = length_optimal_traces
            pbars["min_length_bad_traces_v"].refresh()
            pbars["min_length_positive_traces_found_v"].n = length_optimal_traces
            pbars["min_length_positive_traces_found_v"].refresh()

            try:
                for found_state, label in _custom_wastar_search(
                        encoder=encoder,
                        heuristic=admissible_heuristic,
                        max_depth=length_optimal_traces,
                        starting_frontier=candidate_bad_states_generator,
                        proper_prefixes_traces=proper_prefixes_positive_traces,
                        timeout=timeout,
                        pbars=pbars,
                ):
                    found_trace = _get_trace_from_state(
                        planning_action_to_name=planning_action_to_name,
                        state=found_state,
                    )
                    yield found_trace, label, id

            except TimeoutError:
                pass
    finally:
        for pbar in pbars.values():
            pbar.close()


def _custom_wastar_search(
    encoder: Encoder,
    heuristic: Heuristic,
    max_depth: int,
    proper_prefixes_traces: AbstractSet[TraceType],
    starting_frontier: Iterable[tuple[State, TraceType]],
    timeout: float | None = None,
    weak_equality: bool = False,
    pbars: dict | None = None,
):
    search_space = encoder._search_space
    action_name_to_planning_action: dict[str, Action] = encoder._action_by_name
    planning_action_to_name: dict[int, str] = {
        action.idx: action_name for action_name, action in action_name_to_planning_action.items()
    }

    if not search_space.is_temporal or weak_equality:
        visited_states = set()

    starting_states_frontier = set()
    seen_candidate_traces = set()

    for state, trace in starting_frontier:
        starting_states_frontier.add(state)
        seen_candidate_traces.add(trace)
        if not search_space.is_temporal or weak_equality:
            visited_states.add((state_representation(state, weak_equality), trace))

    st = time.time()
    open: list[PrioritizedItemCustom] = []
    insertion_indices = count()

    _prioritize_and_push_states(
        open_list=open,
        states=starting_states_frontier,
        heuristic=heuristic,
        search_space=search_space,
        insertion_indices=insertion_indices,
    )

    own_pbars = pbars is None
    if own_pbars:
        pbars = {
            "expanded_states": tqdm(
                desc="Expanded states",
                position=0,
                unit="",
            ),
            "candidate_negative_less": tqdm(
                desc="Bad traces less found",
                position=1,
                unit="",
            ),
            "candidate_negative_same": tqdm(
                desc="Bad traces same found",
                position=2,
                unit="",
            ),
            "positive_same": tqdm(
                desc="Same-length good traces",
                position=3,
                unit="",
            ),
            "positive_less": tqdm(
                desc="Shorter good traces",
                position=4,
                unit="",
            ),
            "min_length_bad_traces_v": tqdm(
                desc="min length bad traces value",
                position=5,
                unit="",
                initial=max_depth,
            ),
            "min_length_positive_traces_found_v": tqdm(
                desc="length optimal traces value",
                position=6,
                unit="",
                initial=max_depth,
            )
        }

    try:
        while open:
            if timeout is not None and time.time() - st > timeout:
                raise TimeoutError
            item = heapq.heappop(open)
            state = item.state
            depth_state = state.g
            f_state = item.heuristic
            assert f_state is not None
            pbars["expanded_states"].update(1)

            if depth_state > max_depth:
                continue

            if search_space.goal_reached(state):
                corresponding_good_trace = _get_trace_from_state(
                    planning_action_to_name=planning_action_to_name,
                    state=state,
                )
                if depth_state < max_depth:
                    max_depth = depth_state
                    pbars["positive_less"].update(1)
                    pbars["min_length_positive_traces_found_v"].n = depth_state
                    pbars["min_length_positive_traces_found_v"].refresh()
                else:
                    pbars["positive_same"].update(1)

                candidate_bad_states = _find_initial_deviations(
                    encoder=encoder,
                    positive_traces={corresponding_good_trace},
                    proper_prefixes_positive_traces=proper_prefixes_traces,
                )

                unseen_candidate_states = []
                for candidate_bad_state, candidate_trace in candidate_bad_states:
                    if candidate_trace in seen_candidate_traces:
                        continue

                    if not search_space.is_temporal or weak_equality:
                        state_repr = state_representation(candidate_bad_state, weak_equality)
                        state_trace_key = (state_repr, candidate_trace)

                        if state_trace_key in visited_states:
                            continue
                        visited_states.add(state_trace_key)

                    seen_candidate_traces.add(candidate_trace)
                    unseen_candidate_states.append(candidate_bad_state)

                _prioritize_and_push_states(
                    open_list=open,
                    states=unseen_candidate_states,
                    heuristic=heuristic,
                    search_space=search_space,
                    insertion_indices=insertion_indices,
                )

                yield state, True
                continue

            if f_state > max_depth or depth_state == max_depth:
                pbar_key = "candidate_negative_same" if depth_state == max_depth else "candidate_negative_less"
                pbars[pbar_key].update(1)
                min_bad_traces_v = pbars["min_length_bad_traces_v"].n
                if depth_state < min_bad_traces_v:
                    pbars["min_length_bad_traces_v"].n = depth_state
                    pbars["min_length_bad_traces_v"].refresh()
                yield state, False
                continue

            candidate_states = []
            for succ_state in search_space.get_successor_states(state):
                if succ_state.g > max_depth:
                    continue

                trace_repr = _get_trace_from_state(
                    planning_action_to_name=planning_action_to_name,
                    state=succ_state,
                )

                #if trace_repr in seen_candidate_traces:
                #    continue

                if not search_space.is_temporal or weak_equality:
                    state_repr = state_representation(succ_state, weak_equality)
                    state_trace_key = (state_repr, trace_repr)

                    if state_trace_key in visited_states:
                        continue
                    visited_states.add(state_trace_key)

                seen_candidate_traces.add(trace_repr)
                candidate_states.append(succ_state)

            _prioritize_and_push_states(
                open_list=open,
                states=candidate_states,
                heuristic=heuristic,
                search_space=search_space,
                insertion_indices=insertion_indices,
            )
    finally:
        if own_pbars:
            for pbar in pbars.values():
                pbar.close()


@deprecated(generate_traces_via_wastar)
def generate_bad_traces_via_admissible_h(
    problems_generator: ProblemGenerator,
    tamerlite: TamerLite,
    trace_sanitizer: AbstractTraceSanitizer,
    prefixes_positive_traces: AbstractSet[TraceType],
):

    problems_training_set: dict[int, Problem] = _build_problems_training_set(
        problems_generator, trace_sanitizer.traces["problem_id"].unique())

    positive_traces: dict[int, set] = trace_sanitizer.positive_traces_by_problem

    for id, traces in positive_traces.items():

        length_optimal_traces = len(max(traces, key=len))
        encoder = _build_encoder(problems_training_set[id])
        search_space = encoder._search_space
        admissible_heuristic, _ = tamerlite._get_heuristic(
            params=HeuristicParams(heuristic="hmax"),
            heuristic=None,
            encoder=encoder,
        )

        for bad_candidate_state, bad_candidate_trace in _find_initial_deviations(
                encoder=encoder,
                positive_traces=traces,
                proper_prefixes_positive_traces=prefixes_positive_traces,
        ):
            distance_to_goal = length_optimal_traces - len(bad_candidate_trace) + 1

            h_bad_candidate_state = admissible_heuristic.eval(bad_candidate_state, search_space)

            if h_bad_candidate_state is None:
                continue

            print(f"h={h_bad_candidate_state}, distance={distance_to_goal}")

            if h_bad_candidate_state > distance_to_goal:
                print(f"true bad trace = {bad_candidate_trace}")
                yield bad_candidate_trace

    print(f"there are {len(prefixes_positive_traces)} good prefixes of subpotimal traces")
    print(f"there are {len(trace_sanitizer.all_positive_traces)} subpotimal traces")
    print(f"the training set consists of {problems_generator.size()} planning problems")


def _find_initial_deviations(
    encoder: Encoder,
    positive_traces: AbstractSet[TraceType],
    proper_prefixes_positive_traces: AbstractSet[TraceType],
):
    search_space = encoder._search_space
    action_name_to_planning_action: dict[str, Action] = encoder._action_by_name
    planning_action_to_name: dict[int, str] = {
        action.idx: action_name for action_name, action in action_name_to_planning_action.items()
    }
    initial_state_problem: State = search_space.initial_state()
    explored_prefixes = set()

    for trace in positive_traces:
        current_state = initial_state_problem
        current_prefix: list[str] = []
        assert current_state is not None

        for action_name in trace[:-1]:
            prefix_trace = tuple(current_prefix)
            planning_action = action_name_to_planning_action[action_name]
            planning_state_from_next_prefix = _next_state(
                current_state,
                planning_action,
                search_space,
            )
            if planning_state_from_next_prefix is None:
                print(
                    "[WARN] Skipping an unreplayable positive trace: "
                    f"action {action_name!r} is invalid after prefix "
                    f"{tuple(current_prefix)!r}",
                    flush=True,
                )
                break

            if prefix_trace not in explored_prefixes:

                explored_prefixes.add(prefix_trace)
                for bad_candidate_successor_state, bad_candidate_trace in _get_deviating_successors(
                        state=current_state,
                        search_space=search_space,
                        prefix=prefix_trace,
                        traces=positive_traces,
                        proper_prefixes_traces=proper_prefixes_positive_traces,
                        planning_action_to_name=planning_action_to_name,
                ):
                    if bad_candidate_successor_state == planning_state_from_next_prefix:
                        continue

                    yield bad_candidate_successor_state, bad_candidate_trace

            current_prefix.append(action_name)
            current_state = planning_state_from_next_prefix


def _get_deviating_successors(
    search_space: SearchSpaceABC,
    state: State,
    prefix: TraceType,
    traces: AbstractSet[TraceType],
    proper_prefixes_traces: AbstractSet[TraceType],
    planning_action_to_name: Mapping[int, str],
):
    """Generate valid one-step transitions that deviate from all optimal plans.
    
    An action is considered a valid deviation only if the resulting trace 
    is not a prefix of ANY positive trace, nor a complete positive trace itself.
    """
    for action in search_space._actions:
        action_name = planning_action_to_name.get(action.idx)
        candidate_bad_trace = prefix + (action_name,)
        if candidate_bad_trace in proper_prefixes_traces or candidate_bad_trace in traces:
            continue
        new_state = search_space.get_successor_state(state, action)
        if new_state is None:
            continue
        yield new_state, candidate_bad_trace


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


@cache
def _next_state(closest_state: State, action: Action, search_space: SearchSpaceABC):
    return search_space.get_successor_state(closest_state, action)


def _get_trace_from_state(
    planning_action_to_name: Mapping[int, str],
    state: State,
) -> TraceType:
    trace: list[str] = []
    for action, _, _ in state.path:
        action_name = planning_action_to_name.get(action.idx)
        assert action_name is not None, f"Action with idx={action.idx} not found."
        trace.append(action_name)

    return tuple(trace)


def _prioritize_and_push_states(
    open_list: list[PrioritizedItemCustom],
    states: Iterable[State],
    heuristic: Heuristic,
    search_space: SearchSpaceABC,
    insertion_indices: Iterator[int],
    # weight: float = 0.5,
) -> None:
    for state in states:
        h = heuristic.eval(state, search_space)
        if h is not None:
            # f = (1 - weight) * state.g + weight * h
            f = state.g + h
            heapq.heappush(
                open_list,
                PrioritizedItemCustom(f, state, next(insertion_indices)),
            )
