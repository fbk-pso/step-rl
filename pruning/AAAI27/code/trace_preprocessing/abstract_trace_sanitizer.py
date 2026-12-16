from collections import defaultdict
from collections.abc import Iterable
from functools import cached_property
from itertools import chain
from typing import AbstractSet, Mapping
import pandas as pd
from .positive_traces_strategy import PositiveTracesStrategy
from abc import ABC, abstractmethod
from .traces_loader import TracesLoader
from .types import TraceType


class AbstractTraceSanitizer(ABC):

    def __init__(self):
        self._stats = {}

    def set_stats(self):
        pass

    @property
    @abstractmethod
    def traces(self) -> pd.DataFrame:
        pass

    @property
    @abstractmethod
    def optimal_length_by_problem(self) -> Mapping[int, int]:
        pass

    @property
    @abstractmethod
    def positive_traces_by_problem(self) -> Mapping[int, AbstractSet[TraceType]]:
        pass

    @property
    @abstractmethod
    def all_positive_traces(self) -> AbstractSet[TraceType]:
        pass

    @property
    @abstractmethod
    def negative_traces(self) -> AbstractSet[TraceType]:
        pass


class RawRLTraceSanitizerView(AbstractTraceSanitizer):

    def __init__(
        self,
        positive_traces_strategy: PositiveTracesStrategy,
        traces_loader: TracesLoader,
        which_problem_id: int | None = None,
    ):
        super().__init__()
        self._positive_traces_by_problem: dict[int, frozenset[TraceType]] = None
        self._optimal_length_by_problem: dict[int, int] = None
        self._negative_traces: frozenset[TraceType] = None
        self._all_positives_cache: frozenset[TraceType] = None
        self._positive_traces_strategy = positive_traces_strategy
        self._traces_loader = traces_loader

        if which_problem_id is not None and not (self._traces_loader.traces["problem_id"]
                                                 == which_problem_id).any():
            raise ValueError(f"training instance {which_problem_id} not found")

        self._which_problem_id = which_problem_id
        self._min_len_traces_by_id = {}
        self._n_goal_traces_by_id_RL = {}
        self._n_no_goal_traces_by_id_RL = {}

    @property
    def traces(self):
        return self._traces_loader.traces

    @property
    def optimal_length_by_problem(self) -> Mapping[int, int]:
        self.positive_traces_by_problem
        return self._optimal_length_by_problem

    @property
    def positive_traces_by_problem(self) -> Mapping[int, AbstractSet[TraceType]]:
        if self._positive_traces_by_problem is None:
            self._positive_traces_by_problem = {}
            self._optimal_length_by_problem = {}

            mask = self.traces["solved"]
            if self._which_problem_id is not None:
                mask = mask & (self.traces["problem_id"] == self._which_problem_id)

            df_traces_reached_goal = self.traces[mask].copy()
            df_traces_reached_goal["trace_len"] = df_traces_reached_goal["trace"].str.len()

            df_traces_no_reached_goal = self.traces[~mask]
            no_goal_counts_by_id = df_traces_no_reached_goal.groupby("problem_id").size().to_dict()

            for prob_id, traces_grouped in df_traces_reached_goal.groupby("problem_id"):

                minimal_length_trace_value = traces_grouped["trace_len"].min()
                assert minimal_length_trace_value > 0
                self._min_len_traces_by_id[prob_id] = int(minimal_length_trace_value)
                self._n_goal_traces_by_id_RL[prob_id] = len(traces_grouped.index)
                self._n_no_goal_traces_by_id_RL[prob_id] = no_goal_counts_by_id.get(prob_id, 0)

                minimal_length_traces = set(traces_grouped[traces_grouped["trace_len"] ==
                                                           minimal_length_trace_value]["trace"])

                assert self._positive_traces_strategy is not None
                self._positive_traces_by_problem[prob_id] = frozenset(
                    self._positive_traces_strategy.apply(minimal_length_traces))
                self._optimal_length_by_problem[prob_id] = minimal_length_trace_value

        return self._positive_traces_by_problem

    @property
    def all_positive_traces(self) -> AbstractSet[TraceType]:
        if self._all_positives_cache is None:
            self._all_positives_cache = frozenset(
                chain.from_iterable(self.positive_traces_by_problem.values()))

        return self._all_positives_cache

    @property
    def negative_traces(self) -> AbstractSet[TraceType]:
        if self._negative_traces is None:
            traces_series = self.traces["trace"]
            if self._which_problem_id is not None:
                traces_series = self.traces.loc[self.traces["problem_id"] == self._which_problem_id,
                                                "trace"]

            all_unique_traces = set(traces_series.unique())
            all_unique_traces -= self.all_positive_traces

            self._negative_traces = frozenset(all_unique_traces)
        return self._negative_traces

    def set_stats(self):
        _ = self.positive_traces_by_problem
        pid = self._which_problem_id

        if pid is not None:
            self._stats["problem_id"] = pid
            self._stats["min_length_positive_traces_RL_v"] = self._min_len_traces_by_id[pid]
            self._stats["starting_reached_goal_RL"] = self._n_goal_traces_by_id_RL[pid]
            self._stats["starting_no_reached_goal_RL"] = self._n_no_goal_traces_by_id_RL[pid]
        else:
            self._stats["starting_reached_goal_RL"] = sum(self._n_goal_traces_by_id_RL.values())
            self._stats["starting_no_reached_goal_RL"] = sum(
                self._n_no_goal_traces_by_id_RL.values())

        self._stats["starting_negative_augmented_wrt_len"] = len(self.negative_traces)
        self._stats["starting_positive_minLen_filter"] = len(self.all_positive_traces)


class InMemoryTraceSanitizer(AbstractTraceSanitizer):

    def __init__(
        self,
        dataset: Iterable[tuple[int, TraceType, bool]],
    ):
        super().__init__()
        self._dataset = dataset

        positives = set()
        negatives = set()
        by_problem_accumulator = defaultdict(set)

        for problem_id, trace, label in dataset:
            if label:
                positives.add(trace)
                by_problem_accumulator[problem_id].add(trace)
            else:
                negatives.add(trace)

        self._all_positive_traces = frozenset(positives)
        self._negative_traces = frozenset(negatives)

        self._positive_traces_by_problem = {
            pid: frozenset(traces) for pid, traces in by_problem_accumulator.items()
        }

    @cached_property
    def traces(self) -> pd.DataFrame:
        # If other modules require DataFrame Pandas, we generate it on-the-fly
        return pd.DataFrame([{
            "problem_id": id,
            "trace": t,
            "solved": l
        } for id, t, l in self._dataset])

    @property
    def positive_traces_by_problem(self) -> Mapping[int, AbstractSet[TraceType]]:
        return self._positive_traces_by_problem

    @property
    def all_positive_traces(self) -> AbstractSet[TraceType]:
        return self._all_positive_traces

    @property
    def negative_traces(self) -> AbstractSet[TraceType]:
        return self._negative_traces
