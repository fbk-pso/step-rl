from dataclasses import dataclass
import unified_planning as up
from typing import IO, Any, Callable, Optional, Union, List
from types import SimpleNamespace

import tamerlite
from tamerlite.core import multiqueue_search
from tamerlite4rl.core import RLHeuristic, RLRank
from tamerlite4rl.encoder import get_encoders
from tamerlite4rl.planning_registry import get_spec

import zipfile
import tempfile
import os
import importlib
import sys
import torch


credits = up.engines.Credits(
    "TamerLite4RL",
    "",
    "",
    "",
    "",
    "",
    "",
)


@dataclass(frozen=True)
class HeuristicParams(tamerlite.engine.HeuristicParams):

    model: Optional[str] = None
    deltah_bin: Optional[int] = None

    def get_model(self):
        return self.model

    def contains_rl(self) -> bool:
        return self.model is not None


@dataclass(frozen=True)
class SearchParams(HeuristicParams):

    search: Optional[str] = None
    internal_heuristic_cache: bool = True
    early_termination: bool = False
    weak_equality: bool = False
    symmetry_breaking: bool = False
    compression_safe_actions: bool = False


@dataclass(frozen=True)
class MultiqueueParams:

    queues: List[HeuristicParams]
    internal_heuristic_cache: bool = True
    early_termination: bool = False
    weak_equality: bool = False
    symmetry_breaking: bool = False
    compression_safe_actions: bool = False

    def contains_rl(self) -> bool:
        return any(q.contains_rl() for q in self.queues)

    def get_model(self):
        m = None
        for q in self.queues:
            if q.contains_rl():
                assert m is None or m == q.get_model()
                m = q.get_model()
        return m


def is_start_timing(timing):
    return timing.is_from_start() and timing.delay == 0


class TamerLite4RL(tamerlite.engine.TamerLite):

    def __init__(self, search: Union[SearchParams, MultiqueueParams] = SearchParams()):
        super().__init__(search)

    @property
    def name(self) -> str:
        return "TamerLite4RL"

    @staticmethod
    def get_credits(**kwargs) -> Optional[up.engines.Credits]:
        return credits

    def _get_heuristic(self, params, heuristic, encoder, internal_heuristic_cache, cache_heuristic_in_state = False, state_encoder=None, extras = None, model = None):
        default_heuristic = "hff"
        if params is None:
            h = "custom" if heuristic else default_heuristic
        else:
            h = (
                "custom"
                if heuristic and params.heuristic is None
                else params.heuristic if params.heuristic else default_heuristic
            )

        if h in ["rl_heuristic", "rl_rank"]:
            assert (
                params.contains_rl()
                and state_encoder is not None
                and model is not None
            )


            if params.deltah_bin is not None:
                model.deltah_bin = params.deltah_bin

            if extras.residual:
                hsym_params = HeuristicParams(extras.heuristic)
                heuristic_for_residual, _ = self._get_heuristic(
                    hsym_params, None, encoder, internal_heuristic_cache, cache_heuristic_in_state, state_encoder
                )
            else:
                heuristic_for_residual = None

            if h == "rl_heuristic":
                h = RLHeuristic(
                    state_encoder,
                    model,
                    extras.residual,
                    heuristic_for_residual,
                    cache_heuristic_in_state,
                )
                w = 0.8 if params is None or params.weight is None else params.weight
            else:
                h = RLRank(
                    state_encoder,
                    model,
                    extras.residual,
                    heuristic_for_residual,
                    cache_heuristic_in_state,
                )
                w = 1 if params is None or params.weight is None else params.weight
        else:
            h, w = super()._get_heuristic(params, heuristic, encoder, internal_heuristic_cache, cache_heuristic_in_state)

        return h, w


    def _solve(
        self,
        problem: "up.model.AbstractProblem",
        heuristic: Optional[Callable[["up.model.state.State"], Optional[float]]] = None,
        timeout: Optional[float] = None,
        output_stream: Optional[IO[str]] = None,
    ) -> "up.engines.results.PlanGenerationResult":
        assert isinstance(problem, up.model.Problem)

        if self._params is None or not self._params.contains_rl():
            return super()._solve(problem, heuristic, timeout, output_stream)


        with tempfile.TemporaryDirectory() as tmp_dir:
            with zipfile.ZipFile(self._params.get_model(), "r") as zf:
                zf.extractall(tmp_dir)
            spec = importlib.util.spec_from_file_location(
                "modelcreator", os.path.join(tmp_dir, "modelcreator.py")
            )
            assert spec is not None
            module = importlib.util.module_from_spec(spec)
            assert module is not None
            sys.modules["modelcreator"] = module
            assert spec.loader is not None
            spec.loader.exec_module(module)

            net_instance, domain, extras = module.get_model(env = problem.environment)

        if net_instance is None or domain is None or extras is None:
            raise ValueError ("Bad model zip reading")


        encoding = getattr(extras, "encoding", None) or "floatvec"
        pspec = get_spec(encoding)


        try:
            encoder, state_encoder, map_back_action_instance = get_encoders(
                domain = domain, problem = problem, symmetry_breaking = self._params.symmetry_breaking, compression_safe_actions = self._params.compression_safe_actions
            )

            if pspec.post_load_hook is not None:
                pspec.post_load_hook(state_encoder, tmp_dir, module)

            early_termination = bool(
                getattr(self._params, "early_termination", False)
            )


            if isinstance(self._params, MultiqueueParams):

                heuristics = []
                already_found_heuristics = set()
                duplicate_heuristics = set()

                for p in self._params.queues:

                    temp_h = None
                    if p.contains_rl() is not None and extras.residual and extras.heuristic is not None:
                        temp_h = extras.heuristic
                    elif p.heuristic:
                        temp_h = p.heuristic

                    if temp_h is not None and temp_h in already_found_heuristics:
                        duplicate_heuristics.add(temp_h)
                    else:
                        already_found_heuristics.add(temp_h)

                for p in self._params.queues:
                    cache_heuristic = False
                    if p.contains_rl() is not None and extras.residual and extras.heuristic is not None:
                        if extras.residual and extras.heuristic in duplicate_heuristics:
                            cache_heuristic = True
                    elif p.heuristic:
                        if p.heuristic in duplicate_heuristics:
                            cache_heuristic = True

                    h, w = self._get_heuristic(p, heuristic, encoder, self._params.internal_heuristic_cache, cache_heuristic, state_encoder, extras, model = net_instance)
                    heuristics.append((h, w))
                plan, metrics = multiqueue_search(
                    encoder.search_space,
                    heuristics,
                    timeout,
                    early_termination=early_termination,
                )
            else:
                h, w = self._get_heuristic(
                    self._params, heuristic, encoder, self._params.internal_heuristic_cache, False, state_encoder, extras, model = net_instance
                )
                _, search = self._get_search(self._params.search, h, w)
                plan, metrics = search(
                    encoder.search_space,
                    timeout=timeout,
                    early_termination=early_termination,
                )

            if plan:
                plan = encoder.build_plan(plan)
                plan = plan.replace_action_instances(map_back_action_instance)
                status = up.engines.PlanGenerationResultStatus.SOLVED_SATISFICING
            else:
                status = (
                    up.engines.PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY
                )
            return up.engines.PlanGenerationResult(status, plan, self.name, metrics)

        except TimeoutError:
            status = up.engines.PlanGenerationResultStatus.TIMEOUT
            return up.engines.PlanGenerationResult(status, None, self.name)
