"""Gymnasium environment wrapping TamerLite4RL for RL training.

A single ``TamerliteGymEnvironment`` serves different encodings;
the per-encoding behaviour is resolved at
construction time from ``config.encoding`` via an ``EncodingSpec``:
  * ``obs_handler.build_obs_space``  — gymnasium observation_space dict
  * ``obs_handler.state_to_payload`` — state -> per-encoding obs dict
  * ``state_encoder_factory``        — per-instance state encoder build
"""

from __future__ import annotations

import importlib
import random
import typing
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple, cast, Union

import numpy as np
from gymnasium import Env
from gymnasium.spaces import Box, Discrete
import gymnasium.spaces
from jsonargparse import Namespace
from unified_planning.model import FNode, InstantaneousAction, Object, Problem
from unified_planning.model.fluent import get_all_fluent_exp
from unified_planning.model.walkers import Simplifier
from ConfigSpace import ConfigurationSpace

from rltool.encoding import get_spec
from tamerlite4rl.state_encoder_factories import StateEncoderCtx
from rltool.utils import get_lower_hard
from tamerlite4rl import (  # type: ignore
    Effect,
    Event,
    HAdd,
    HFF,
    HMax,
    HMaxExplicit,
    simplify,
)
from tamerlite4rl.encoder import Encoder, get_encoders


from upbm import DomainFactory
from upbm.generator import Generator
from upbm.utils import get_reduced_instance_space, hyperparam_range

try:
    from scramblers import SCRAMBLER_OPTIONS
except ModuleNotFoundError:
    # Scramblers are optional and are not needed for ordinary benchmark
    # generation or learning.  Keep the base RL workflow importable when the
    # separately maintained scrambler extension is unavailable.
    SCRAMBLER_OPTIONS = {}

State = Any
Timing = Any
SearchSpaceNode = Any
DRHeuristic = Any
EncodedAction = Any

NAMES_IN_ORDER = [
    "fluents",
    "actions",
    "constants",
    "goals",
    "tn",
    "action_mask",
]

AVAILABLE_HEURISTICS = [
    "hadd",
    "hff",
    "hmax",
    "hff_no_numbers",
    "hadd_no_numbers",
    "hmax_no_numbers",
    "hmax_explicit",
]


@dataclass
class ProblemInstance:
    goal: Tuple[SearchSpaceNode]
    enc_init_state: State
    state_encoder: Any
    sat_goals: Set[Tuple[str, ...]]
    actions: List[str]
    heuristic: DRHeuristic
    problem: Optional[Problem] = None


class TamerliteGymEnvironment(Env):
    def __init__(self, config: Namespace, instance_bias: Optional[bool] = True):
        super().__init__()
        self.problems_instance_dict: typing.Dict[int, ProblemInstance] = {}
        self.instance_bias = instance_bias

        pfilter = None
        if config.problem_filter:
            with open(config.problem_filter) as f:
                pfilter = [int(l.strip()) for l in f.readlines()]

        self.current_instance: Optional[ProblemInstance] = None
        self.current_state = None
        self.current_sat_goals: Optional[Set[Tuple[str, ...]]] = set()
        self.current_state_h: Optional[float] = 1
        self.action_mask: Optional[np.ndarray] = None

        self._reward_signal = config.reward_signal
        self._max_step = config.max_step
        self._reward_crumb = config.reward_crumb
        self.learning_heuristic = config.learning_heuristic
        if self.learning_heuristic not in AVAILABLE_HEURISTICS:
            raise ValueError(f"invalid heuristic: {self.learning_heuristic}")
        self._deltah_cnt = config.deltah_cnt

        self._encoding = "floatvec"
        self._spec = get_spec(self._encoding)

        self._init_obs_cache: Dict[int, Dict[str, Any]] = {}

        legacy_generator = getattr(config, "problem_package", None) is not None
        self.domain_name = (
            config.problem_package if legacy_generator else config.domain_name
        )

        self.generator = _setup_generator(config=config)
        if legacy_generator:
            self.instance_space = None
            self.full_problem = self.generator.domain().clone()
            temp_all_o_iv_g = [
                (objects, initial_values, goals)
                for initial_values, objects, goals in self.generator.get_problems()
            ]
        else:
            self.instance_space = _get_instance_space(
                generator=self.generator, config=config
            )
            self.full_problem = self.generator.domain.clone()
            object_universe = self.generator.object_universe(self.instance_space)
            for obj in object_universe:
                if not self.full_problem.has_object(
                    obj.name
                ):  # some default objects are already present
                    self.full_problem.add_object(obj)

            temp_all_o_iv_g = _get_problems_init(
                generator=self.generator,
                instance_space=self.instance_space,
                config=config,
                object_universe=object_universe,
            )
        self.problems_init_data = iter(temp_all_o_iv_g)

        if pfilter is None:
            self.n_problems = len(temp_all_o_iv_g)
            pfilter = list(range(self.n_problems))
        else:
            self.n_problems = len(pfilter)

        assert pfilter is not None
        self.problems_ids = pfilter
        self.encoder, self.general_state_encoder, self.map_back_ai = get_encoders(
            self.full_problem, self._encoding
        )
        self.static_fluents = []
        for sf in self.encoder.problem.get_static_fluents():
            self.static_fluents.extend(
                [str(f) for f in get_all_fluent_exp(self.encoder.problem, sf)]
            )

        self.full_initial_values = dict(self.full_problem.initial_values)
        self.state_geometry = self.general_state_encoder.state_geometry
        self.action_space: Discrete = Discrete(len(self.encoder.actions))

        sd = self._spec.obs_handler.build_obs_space(
            self.state_geometry, int(self.action_space.n)
        )
        sd["action_mask"] = Box(
            low=0, high=1, shape=(int(self.action_space.n),), dtype=np.int8
        )

        self.observation_space = gymnasium.spaces.Dict(spaces=sd)  # type: ignore

        self._transitions: Optional[Dict[str, Tuple[Any, ...]]] = None
        # Instance-bias bookkeeping

        self.unsolved_instances = set(self.problems_ids)
        self.solved_instances = {i: 0 for i in self.unsolved_instances}
        self.total_solved = 0

    # ------------------------------------------------------------------
    # Observation packaging
    # ------------------------------------------------------------------
    def _encode_state(self, state) -> Optional[Dict[str, Any]]:
        assert self.current_instance is not None
        if state is None:
            return None
        payload = self._spec.obs_handler.state_to_payload(
            self.current_instance.state_encoder, state
        )
        return payload

    def _split_vector(
        self, payload: Optional[Dict[str, Any]], action_mask: Optional[np.ndarray]
    ) -> Optional[Dict[str, np.ndarray]]:
        """Attach the action_mask to an obs payload.

        ``payload`` is the per-encoding obs dict (no action_mask yet), or
        ``None`` if the state has no encoding — terminal/truncated, or
        wlplan with no attached feature generator. When no mask is
        supplied an all-zero mask of the right shape is used."""
        if payload is None:
            return None
        res = dict(payload)
        res["action_mask"] = (
            action_mask
            if action_mask is not None
            else np.zeros(int(cast(Discrete, self.action_space).n), dtype=np.int8)
        )
        return res

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(
        self, seed=None, options: Optional[Dict[str, int]] = None
    ) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
        if seed is not None:
            raise NotImplementedError("seed not supported, please set it to None")
        if options is not None and "use_id" in options:
            self.current_problem_id = options["use_id"]
        elif self.n_problems == 1:
            self.current_problem_id = self.problems_ids[0]
        elif self.instance_bias and self.total_solved > 0:
            self.current_problem_id = get_lower_hard(self.solved_instances)
        else:
            self.current_problem_id = random.choice(self.problems_ids)

        self.current_instance = self._get_instance(self.current_problem_id)
        assert self.current_instance is not None
        self.current_state = self.search_space.initial_state(
            self.current_instance.enc_init_state
        )
        self.current_state_h = self.get_heuristic_value(state=self.current_state)
        self.current_sat_goals = self.current_instance.sat_goals.copy()

        self._transitions, et = self._get_transitions(
            state=self.current_state, h=self.current_state_h
        )
        self.action_mask = self._get_action_mask()

        payload: Optional[Dict[str, Any]]
        if self.current_problem_id in self._init_obs_cache:
            payload = self._init_obs_cache[self.current_problem_id]
        else:
            payload = self._encode_state(self.current_state)
            # Skip caching when the encoding isn't producible yet
            if payload is not None:
                self._init_obs_cache[self.current_problem_id] = payload
        return self._split_vector(payload, self.action_mask), {
            "problem": self.current_problem_id,
            "h": self.current_state_h,
            "transitions": et,
        }

    def step(
        self, action: Union[str, np.integer, int]
    ) -> Tuple[Optional[Dict[str, np.ndarray]], float, bool, bool, Dict[str, Any]]:
        if isinstance(action, np.integer) or isinstance(action, int):
            temp_action = self.encoder.actions[int(action)]
            action = self.encoder.get_action_name(temp_action)

        assert isinstance(action, str)
        assert self.encoder.get_action(action) in self.encoder.actions
        assert self._transitions is not None

        succ = self._transitions.get(action, None)
        extras_dict: Dict[str, Any] = {}
        extras_dict["problem"] = self.current_problem_id
        if succ is None:
            warnings.warn(
                f"Action {action} is not applicable in the current state. Returning a dummy step"
            )
            extras_dict["h"] = 0
            extras_dict["new_sat_goals"] = []
            extras_dict["goal_reached"] = False
            extras_dict["transitions"] = {}
            dummy_svstate = self._split_vector(
                self._encode_state(self.current_state), self.action_mask
            )
            return (dummy_svstate, -1, True, False, extras_dict)

        (
            next_state,
            reward,
            terminated,
            truncated,
            h,
            new_sat_goals,
            next_vstate,
        ) = succ
        self.current_state = next_state
        self.current_sat_goals = new_sat_goals
        gr = False
        if (
            (terminated or truncated)
            and self.current_state is not None
            and self.is_goal_state(self.current_state)
        ):
            self.total_solved += 1
            self.solved_instances[self.current_problem_id] += 1
            self.unsolved_instances.discard(self.current_problem_id)
            gr = True
        self.current_state_h = h
        self._transitions, et = self._get_transitions(
            state=self.current_state, h=self.current_state_h
        )
        self.action_mask = self._get_action_mask()

        if next_vstate is not None and self.action_mask is not None:
            next_vstate["action_mask"] = self.action_mask
        extras_dict["h"] = self.current_state_h
        extras_dict["new_sat_goals"] = new_sat_goals
        extras_dict["goal_reached"] = gr
        extras_dict["transitions"] = et
        return (next_vstate, reward, terminated, truncated, extras_dict)

    def render(self, mode="human"):
        raise NotImplementedError

    def close(self):
        pass

    # ------------------------------------------------------------------
    # Convenience getters
    # ------------------------------------------------------------------

    @property
    def search_space(self):
        return self.encoder.search_space

    def is_goal_state(self, state: State) -> bool:
        assert self.current_instance is not None
        return self.search_space.goal_reached(state, self.current_instance.goal)

    def get_heuristic_value(self, state: State):
        assert self.current_instance is not None
        return self.current_instance.heuristic.eval(state, self.search_space)

    def action_masks(self) -> Optional[np.ndarray]:
        """SB3 Maskable PPO interface."""
        return self.action_mask

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_instance(self, id: int) -> ProblemInstance:

        if id in self.problems_instance_dict:
            return self.problems_instance_dict[id]

        for i in range(len(self.problems_instance_dict), id + 1):
            temp_o, temp_iv, temp_g = next(self.problems_init_data)
            temp_problem = self.full_problem.clone()
            encoded_goal = self.encoder.goals(temp_g)
            temp_state = self.full_initial_values.copy()
            for k, v in temp_iv.items():
                temp_state[k] = v
            temp_state = _fix_initial_state(
                encoder=self.encoder,
                initial_values=temp_state,
                objects=temp_o,
                problem=temp_problem,
            )
            enc_init_state = self.encoder.initial_state(temp_state)
            self.current_state = self.search_space.initial_state(enc_init_state)
            sat_goals = set(
                tuple(str(i) for i in s)
                for s in self.search_space.subgoals_sat(
                    self.current_state, encoded_goal
                )
            )
            temp_actions = _get_applicable_actions(
                all_objects=self.full_problem.all_objects,
                map_back_ai=self.map_back_ai,
                active_objects=temp_o,
                encoder_domain=self.encoder.problem,
                problem=temp_problem,
            )
            tsubs = {
                k: v
                for k, v in enumerate(enc_init_state)
                if self.encoder.fluents[k] in self.static_fluents
            }
            events = {
                a: _simplify_static_fluents(a, e, tsubs)
                for a, e in self.encoder.events.items()
                if self.encoder.get_action_name(a) in temp_actions
            }
            temp_heuristic = _build_heuristic(
                self.learning_heuristic, self.encoder, events, encoded_goal
            )

            state_encoder = self._spec.state_encoder_factory(
                StateEncoderCtx(
                    domain=self.full_problem,
                    general_state_encoder=self.general_state_encoder,
                    encoder=self.encoder,
                    map_back_ai=self.map_back_ai,
                    initial_values=temp_state,
                    goals=temp_g,
                )
            )
            # Rebuild temp_problem to reflect this specific instance
            # (active objects + initial values + goals). It is read back
            # via ``instance.problem`` by the planning-side rl_heuristics
            # at save/load time; populated for all encodings.
            temp_problem.all_objects.clear()
            for o in temp_o:
                temp_problem.add_object(o)
            for k, v in temp_iv.items():
                temp_problem.set_initial_value(k, v)
            for g in temp_g:
                temp_problem.add_goal(g)

            ith_instance = ProblemInstance(
                goal=encoded_goal,
                enc_init_state=enc_init_state,
                state_encoder=state_encoder,
                sat_goals=sat_goals,
                actions=temp_actions,
                heuristic=temp_heuristic,
                problem=temp_problem,
            )

            self.problems_instance_dict[i] = ith_instance

        assert id in self.problems_instance_dict

        assert self.problems_instance_dict[id] is not None
        return self.problems_instance_dict[id]

    def _get_action_mask(self) -> Optional[np.ndarray]:
        assert self._transitions is not None
        return np.fromiter(
            (
                self.encoder.get_action_name(encoded_action) in self._transitions
                for encoded_action in self.encoder.actions
            ),
            dtype=np.int8,
        )

    def get_state_as_vector(self, state) -> np.ndarray:
        assert self.current_instance is not None
        return np.array(self.current_instance.state_encoder.get_state_as_vector(state))

    def _get_transitions(
        self, state: State, h: Optional[float]
    ) -> Tuple[
        Dict[
            str,
            Tuple[
                Optional[State],
                float,
                bool,
                bool,
                Optional[float],
                Optional[set],
                Optional[Dict],
            ],
        ],
        Dict[str, Tuple[Optional[Dict], float, bool, bool, Optional[float]]],
    ]:
        """
        Takes in input a state and its heuristic value.
        Returns two dictionaries, one with the values used by the internal structure, one with the values for external code that uses this environment.
        For both dictionaries the keys are the actions applicable in the starting state (N.B. the action which brings from a dead end to the terminal state is represented
        by an arbitrary action among all actions of the problem), and the values are tuples for the corresponding transitions.
        The first dictionary is for internal use. The value tuple is: (next_state, reward, terminated, truncated, h, new_sat_goals)
        The second dictionary is used for the outputs of step and reset functions. The value tuple is: (next_vstate, reward, terminated, truncated, h)
        The tuple contents are:
        - next_state is the next state (None if dead end)
        - next vstate is the encoded next state (None if dead end)
        - reward -- in the binary reward schema, reward is -1 if state is a dead end or state has h_sym=None, +1 if next state is a goal,
                    otherwise 0 plus 0.00001 times the number of satisfied subgoals in next state achieved for the first time in the episode;
                    in the counter reward schema, reward is -2delta_h if state is a dead end or state has h_sym=None,
                    otherwise -1 plus 0.00001 times the number of satisfied subgoals in next state achieved for the first time in the episode
        - terminated is True if next state is a terminal state i.e. either next state is a goal, or state is a dead end (has no outgoing transitions)
          or the symbolic heuristic h_sym in state is None
        - truncated is True if the max number of steps for an episode was reached
        - h is the heuristic in next state
        - new_sat_goals is the set of subgoals that were satisfied at least once from the beginning of the episode in the states visited including next_state
        """
        res: Dict[
            str,
            Tuple[
                Optional[State],
                float,
                bool,
                bool,
                Optional[float],
                Optional[set],
                Optional[Dict],
            ],
        ] = {}
        ext_res: Dict[
            str, Tuple[Optional[Dict], float, bool, bool, Optional[float]]
        ] = {}
        assert self.current_instance is not None
        if h is not None:
            for a in self.current_instance.actions:
                tr = self.get_successor(state, a)
                if tr is None:
                    continue
                new_payload = self._encode_state(tr[0]) if tr[0] is not None else None
                new_v0 = self._split_vector(new_payload, self.action_mask)
                new_v = (new_v0, tr[1], tr[2], tr[3], tr[4])
                res[a] = (tr[0], tr[1], tr[2], tr[3], tr[4], tr[5], new_v0)
                ext_res[a] = new_v

        # if res is empty i.e. there are no applicable actions i.e. state is a dead end
        if h is None or not res:
            dummy_action = self.current_instance.actions[0]  # just a placeholder
            if self._reward_signal == "bin":
                dead_end_reward = -1.0
            elif self._reward_signal == "cnt":
                dead_end_reward = -2 * float(self._deltah_cnt)
            else:
                raise NotImplementedError(
                    f"Requested reward signal {self._reward_signal} is not currently supported"
                )
            # create a dummy transition which brings to the terminal state and gives reward -1
            res[dummy_action] = (None, dead_end_reward, True, False, None, None, None)
            ext_res[dummy_action] = (None, dead_end_reward, True, False, None)
        return res, ext_res

    def get_successor(
        self, state: State, action: str
    ) -> Optional[Tuple[State, float, bool, bool, float, set]]:
        """
        Returns the successor of a state obtained by applying an action.

        :param state: state where to apply action
        :param action: action to apply
        :returns: None if action is not applicable in state, otherwise a tuple of 6 items (next_state, reward, terminated, truncated, h, new_sat_goals) where:
                  - next_state is the next state
                  - terminated is True if next state is a goal
                  - truncated is True if the max number of episodes was reached
                  - with the binary reward signal, reward is +1 if next state is a goal, otherwise 0 plus 0.00001 times the
                    number of satisfied subgoals in next state achieved for the first time in the episode;
                    with the counting reward signal, reward is always -1 plus 0.00001 times the number of satisfied subgoals
                  - h is the heuristic in next state
                  - new_sat_goals is the set of subgoals that were satisfied at least once from the beginning of the episode in the states visited including next_state
        """
        assert self.current_instance is not None
        next_state = self.search_space.get_successor_state(
            state, self.encoder.get_action(action)
        )
        if next_state is None:  # action is not applicable in state
            return None
        h = self.get_heuristic_value(next_state)
        goal_reached = self.is_goal_state(next_state)
        assert self.current_sat_goals is not None
        new_sat_goals = self.current_sat_goals | set(
            tuple(str(i) for i in s)
            for s in self.search_space.subgoals_sat(
                next_state, self.current_instance.goal
            )
        )
        subgoals_reward = len(new_sat_goals) - len(self.current_sat_goals)
        terminated = goal_reached
        truncated = state.g >= self._max_step
        if self._reward_signal == "bin":
            reward = 1.0 if goal_reached else 0
        else:
            reward = -1.0
        if not goal_reached:
            reward += subgoals_reward * self._reward_crumb
        return next_state, reward, terminated, truncated, h, new_sat_goals


# ---------------------------------------------------------------------------
# Module-level helpers: encoding-agnostic problem/heuristic setup.
# ---------------------------------------------------------------------------


def _get_problems_init(
    generator: Generator,
    instance_space: ConfigurationSpace,
    config: Namespace,
    object_universe: List[Object],
) -> List[Tuple[List[Object], Dict[FNode, FNode], List[FNode]]]:

    problems_configs_iter = generator.get_all_instances_configurations(instance_space)
    temp_all_o_iv_g = []
    if not hasattr(config, "scrambler") or config.scrambler is None:
        default_objs = []
        temp_domain = generator.domain.clone()

        for obj in object_universe:
            if temp_domain.has_object(obj.name):
                default_objs.append(obj)
        for problem_config in problems_configs_iter:
            temp_iv = generator.get_initial_state(problem_config)
            temp_o = generator.get_objects(problem_config)
            for do in default_objs:
                temp_o.append(do)
            temp_g = generator.get_goal(problem_config)
            temp_all_o_iv_g.append((temp_o, temp_iv, temp_g))
    else:
        if config.scrambler not in SCRAMBLER_OPTIONS:
            raise RuntimeError(
                f"scrambler {config.scrambler!r} was requested, but the optional "
                "scramblers extension is not installed"
            )
        for problem_config in problems_configs_iter:
            scrambler = SCRAMBLER_OPTIONS[config.scrambler](
                generator=generator,
                config=problem_config,
                objects_universe=object_universe,
            )
            assert hasattr(scrambler, "scramble_all")  # necessary for mypy
            for problemtuple in scrambler.scramble_all(config.scrambler_args):
                temp_all_o_iv_g.append(problemtuple)
    return temp_all_o_iv_g


def _setup_generator(config: Namespace) -> Generator:
    if getattr(config, "problem_package", None) is not None:
        module = importlib.import_module(config.problem_package)
        generator_class = getattr(module, config.problem_class)
        params = [
            tuple(value) if isinstance(value, list) else value
            for value in config.problem_params
        ]
        return generator_class(*params)
    domain_name = config.domain_name
    upbm_factory = DomainFactory()
    generator_class = upbm_factory[domain_name]
    dom_space = generator_class.get_domain_parameter_space()
    domain_params = upbm_factory.parse_configuration(config.domain_params, dom_space)
    generator = generator_class(domain_params)
    return generator


def _get_instance_space(generator: Generator, config: Namespace) -> ConfigurationSpace:
    incomplete_instance_space = {}
    for key in generator.instance_parameter_space.keys():
        if key in config.instance_params_space:
            incomplete_instance_space[key] = (
                config.instance_params_space[key][0],
                config.instance_params_space[key][1],
            )

    instance_space = get_reduced_instance_space(
        generator.instance_parameter_space,
        incomplete_instance_space,
    )
    return instance_space


def _build_heuristic(learning_heuristic: str, encoder, events, encoded_goal):
    if learning_heuristic == "hmax_explicit":
        return HMaxExplicit(
            encoder.actions,
            encoder.fluent_types,
            encoder.objects,
            events,
            encoded_goal,
            False,
            False,
        )
    numbers_toggle = learning_heuristic.endswith("no_numbers")
    if learning_heuristic.startswith("hadd"):
        cls = HAdd
    elif learning_heuristic.startswith("hff"):
        cls = HFF
    elif learning_heuristic.startswith("hmax"):
        cls = HMax
    else:
        raise NotImplementedError(learning_heuristic)
    return cls(
        encoder.actions,
        encoder.fluent_types,
        encoder.objects,
        events,
        encoded_goal,
        False,
        False,
        numbers_toggle,
    )


def _fix_initial_state(
    encoder: Encoder,
    initial_values: Dict[FNode, FNode],
    objects: List,
    problem: Problem,
) -> Dict[FNode, FNode]:
    for f, v in initial_values.items():
        problem.set_initial_value(f, v)

    em = problem.environment.expression_manager
    for ut in problem.user_types:
        fname = f"_is_active_{ut.name}"
        f = encoder.problem.fluent(fname)
        problem.add_fluent(f, default_initial_value=False)
        for obj in problem.all_objects:
            if obj.type.is_subtype(ut):
                if obj in objects:
                    problem.set_initial_value(f(obj), em.TRUE())
                    initial_values[f(obj)] = em.TRUE()
                else:
                    initial_values[f(obj)] = em.FALSE()
    return initial_values


def _simplify_static_fluents(
    action: str,
    events: List[Tuple[Timing, Event]],  # type: ignore
    subs: Dict[int, bool],
) -> List[Tuple[Timing, Event]]:  # type: ignore
    new_events: List[Tuple[Timing, Event]] = []  # type: ignore
    for i, (t, event) in enumerate(events):
        new_c = simplify(event.conditions, subs)
        new_e = []
        for eff in event.effects:
            new_e.append(Effect(eff.fluent, simplify(eff.value, subs)))
        new_event = Event(action, i, new_c, tuple(), tuple(), tuple(new_e))
        new_events.append((t, new_event))
    return new_events


def _get_applicable_actions(
    all_objects: List[Object],
    map_back_ai,
    encoder_domain: Problem,
    active_objects: List[Object],
    problem: Problem,
) -> List[str]:
    em = problem.environment.expression_manager
    inactive_objects = [obj for obj in all_objects if obj not in active_objects]
    # Compute the potentially applicable actions
    actions = []
    simplifier = Simplifier(problem.environment, problem)
    for action in encoder_domain.actions:
        ai = map_back_ai(action())
        applicable = True
        for obj in ai.actual_parameters:
            if obj.is_object_exp() and obj.object() in inactive_objects:
                applicable = False
                break
        if applicable:
            if isinstance(action, InstantaneousAction):
                conditions = action.preconditions
            else:
                conditions = action.conditions.values()
            for lc in conditions:
                nc = simplifier.simplify(em.And(lc))
                if nc.is_false():
                    applicable = False
                    break
        if applicable:
            actions.append(action.name)

    return actions
