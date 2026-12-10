from abc import ABC, abstractmethod
from collections import defaultdict
from itertools import chain
import csv
import math
from typing import Tuple, Union
import json
import os
from pathlib import Path
from types import SimpleNamespace
from trace_conversion_utils import split_trace
#from optimal_trace_generator import optimal_traces_generator

try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None


class AbstractTraceSanitizer(ABC):

    @property
    @abstractmethod
    def traces(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def positive_traces_by_problem(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def all_positive_traces(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def negative_traces_by_problem(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def negative_traces(self):
        raise NotImplementedError


class TraceSanitizer(AbstractTraceSanitizer):

    def __init__(
        self,
        csv_path: str,
        config_path: str | None,
        positive_trace_relaxation: float = 0.0,
        keep_all_positive_traces: bool = False,
        planner_traces_path: str | Path | None = None,
    ):
        self._csv_path = Path(csv_path)
        self._json_path = Path(config_path) if config_path is not None else None
        self._planner_traces_path = Path(planner_traces_path) if planner_traces_path is not None else None
        if positive_trace_relaxation < 0:
            raise ValueError("positive_trace_relaxation must be non-negative.")
        self._positive_trace_relaxation = float(positive_trace_relaxation)
        self._keep_all_positive_traces = bool(keep_all_positive_traces)
        self._config = self._fetch_config()
        self._raw_traces = None
        self._positive_traces = None
        self._negative_traces = None
        self._negative_traces_by_problem = None
        self._all_positives_cache = None
        self._optimal_trace_length_by_problem = None
        self._positive_trace_length_by_problem = None
        self._planner_positive_traces_by_problem = None
        self._planner_positive_trace_row_count = None
        self._rl_positive_traces_by_problem = None
        self._rl_positive_trace_row_count = None
        self._trace_source_stats = None
    def _fetch_config(self):
        if self._json_path is None:
            return None
        if not os.path.exists(self._json_path):
            raise FileNotFoundError(f"Configuration file not Found: {self._json_path}")
        with open(self._json_path, 'r') as f:
            return json.load(f)

    def _load_planner_positive_traces_by_problem(self):
        planner_traces_each_problem = defaultdict(set)
        row_count = 0
        if self._planner_traces_path is None or not self._planner_traces_path.exists():
            self._planner_positive_trace_row_count = 0
            return planner_traces_each_problem
        with self._planner_traces_path.open(newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file)
            for raw_row in reader:
                row = {key.strip(): (value if value is not None else "") for key, value in raw_row.items()}
                trace_value = row.get("trace", "").strip()
                if not trace_value:
                    continue
                row_count += 1
                problem_id = int(row["problem_id"].strip())
                planner_traces_each_problem[problem_id].add(split_trace(trace_value))
        self._planner_positive_trace_row_count = row_count
        return planner_traces_each_problem

    def _load_rl_positive_traces_by_problem(self):
        rl_traces_each_problem = defaultdict(set)
        row_count = 0
        with self._csv_path.open(newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file)
            for raw_row in reader:
                row = {key.strip(): (value if value is not None else "") for key, value in raw_row.items()}
                trace_value = row.get("trace", "").strip()
                if not trace_value:
                    continue
                if row["solved"].strip().lower() != "true":
                    continue
                row_count += 1
                problem_id = int(row["problem_id"].strip())
                rl_traces_each_problem[problem_id].add(split_trace(trace_value))
        self._rl_positive_trace_row_count = row_count
        return rl_traces_each_problem

    @property
    def planner_positive_traces_by_problem(self):
        if self._planner_positive_traces_by_problem is None:
            self._planner_positive_traces_by_problem = self._load_planner_positive_traces_by_problem()
        return self._planner_positive_traces_by_problem

    @property
    def rl_positive_traces_by_problem(self):
        if self._rl_positive_traces_by_problem is None:
            self._rl_positive_traces_by_problem = self._load_rl_positive_traces_by_problem()
        return self._rl_positive_traces_by_problem

    @property
    def traces(self):
        if self._raw_traces is None:
            if pd is not None:
                df = pd.read_csv(self._csv_path)
                df.columns = df.columns.str.strip()
                df["solved"] = df["solved"].astype(str).str.strip().str.lower() == "true"
                df = df[["problem_id", "solved", "trace"]].astype({
                    "problem_id": "int64",
                    "solved": "bool"
                })
                print(df.dtypes)
                print(type(df["solved"].dtype))

                df["trace"] = df["trace"].astype(str).apply(split_trace)
                planner_rows = []
                for problem_id, traces in self.planner_positive_traces_by_problem.items():
                    for trace in traces:
                        planner_rows.append(
                            {
                                "problem_id": int(problem_id),
                                "solved": True,
                                "trace": trace,
                            }
                        )
                if planner_rows:
                    planner_df = pd.DataFrame(planner_rows)
                    df = pd.concat([df, planner_df], ignore_index=True)
                self._raw_traces = df[["problem_id", "solved", "trace"]]
                print(self._raw_traces)
            else:
                rows = []
                with self._csv_path.open(newline="", encoding="utf-8") as input_file:
                    reader = csv.DictReader(input_file)
                    for raw_row in reader:
                        row = {key.strip(): (value if value is not None else "") for key, value in raw_row.items()}
                        trace_value = row.get("trace", "").strip()
                        if not trace_value:
                            continue
                        rows.append(
                            SimpleNamespace(
                                problem_id=int(row["problem_id"].strip()),
                                solved=row["solved"].strip().lower() == "true",
                                trace=split_trace(trace_value),
                            )
                        )
                for problem_id, traces in self.planner_positive_traces_by_problem.items():
                    for trace in traces:
                        rows.append(
                            SimpleNamespace(
                                problem_id=int(problem_id),
                                solved=True,
                                trace=trace,
                            )
                        )
                self._raw_traces = rows

        return self._raw_traces

    @property
    def positive_traces(self):

        if self._positive_traces is None:

            positive_traces_each_id = defaultdict(set)
            if pd is not None:
                traces_reached_goal = self.traces[self.traces["solved"]]
                for row in traces_reached_goal.itertuples():
                    positive_traces_each_id[row.problem_id].add(row.trace)
            else:
                for row in self.traces:
                    if row.solved:
                        positive_traces_each_id[row.problem_id].add(row.trace)

            self._positive_traces = defaultdict(set)
            for id, traces in positive_traces_each_id.items():
                if self._keep_all_positive_traces:
                    self._positive_traces[id].update(traces)
                    continue
                length_seed_value = self._base_positive_length_for_problem(int(id), traces)
                assert length_seed_value > 0
                maximum_positive_length = math.ceil(
                    (1.0 + self._positive_trace_relaxation) * length_seed_value
                )
                self._positive_traces[id].update(
                    trace for trace in traces if len(trace) <= maximum_positive_length
                )

        return self._positive_traces

    @property
    def optimal_trace_length_by_problem(self):
        if self._optimal_trace_length_by_problem is None:
            positive_traces_each_id = defaultdict(set)
            if pd is not None:
                traces_reached_goal = self.traces[self.traces["solved"]]
                for row in traces_reached_goal.itertuples():
                    positive_traces_each_id[row.problem_id].add(row.trace)
            else:
                for row in self.traces:
                    if row.solved:
                        positive_traces_each_id[row.problem_id].add(row.trace)
            self._optimal_trace_length_by_problem = {
                int(problem_id): self._base_positive_length_for_problem(int(problem_id), traces)
                for problem_id, traces in positive_traces_each_id.items()
                if traces
            }
        return self._optimal_trace_length_by_problem

    def _base_positive_length_for_problem(self, problem_id: int, solved_traces):
        rl_traces = self.rl_positive_traces_by_problem.get(int(problem_id), set())
        if rl_traces:
            rl_optimal_length = min(len(trace) for trace in rl_traces)
        else:
            rl_optimal_length = min(len(trace) for trace in solved_traces)
        planner_traces = self.planner_positive_traces_by_problem.get(int(problem_id), set())
        if not planner_traces:
            return rl_optimal_length
        planner_length = max(len(trace) for trace in planner_traces)
        return max(rl_optimal_length, planner_length)

    @property
    def trace_source_stats(self):
        if self._trace_source_stats is None:
            used_positive_traces = self.positive_traces
            rl_unique_raw = set(chain.from_iterable(self.rl_positive_traces_by_problem.values()))
            planner_unique_raw = set(chain.from_iterable(self.planner_positive_traces_by_problem.values()))
            used_unique = set(chain.from_iterable(used_positive_traces.values()))
            rl_used = used_unique & rl_unique_raw
            planner_used = used_unique & planner_unique_raw
            rl_dropped = rl_unique_raw - rl_used
            planner_dropped = planner_unique_raw - planner_used
            self._trace_source_stats = {
                "rl_positive_row_count_raw": int(self._rl_positive_trace_row_count or 0),
                "rl_positive_unique_count_raw": len(rl_unique_raw),
                "rl_positive_unique_count_used": len(rl_used),
                "rl_positive_unique_count_dropped_due_to_length": len(rl_dropped),
                "rl_positive_problem_count": len(self.rl_positive_traces_by_problem),
                "planner_trace_row_count_raw": int(self._planner_positive_trace_row_count or 0),
                "planner_trace_unique_count_raw": len(planner_unique_raw),
                "planner_trace_unique_count_used": len(planner_used),
                "planner_trace_unique_count_dropped_due_to_length": len(planner_dropped),
                "planner_trace_problem_count": len(self.planner_positive_traces_by_problem),
                "combined_positive_unique_count_used_before_prefixes": len(used_unique),
                "problems_with_planner_trace_override": sum(
                    1
                    for problem_id, planner_traces in self.planner_positive_traces_by_problem.items()
                    if planner_traces and self._base_positive_length_for_problem(problem_id, used_positive_traces.get(problem_id, planner_traces))
                    > min(len(trace) for trace in self.rl_positive_traces_by_problem.get(problem_id, planner_traces))
                ),
            }
        return self._trace_source_stats

    @property
    def positive_trace_length_by_problem(self):
        if self._positive_trace_length_by_problem is None:
            self._positive_trace_length_by_problem = {
                int(problem_id): max(len(trace) for trace in traces)
                for problem_id, traces in self.positive_traces.items()
                if traces
            }
        return self._positive_trace_length_by_problem

    @property
    def positive_traces_by_problem(self):
        return self.positive_traces

    @property
    def all_positives_set(self):
        if self._all_positives_cache is None:
            self._all_positives_cache = set(chain.from_iterable(self.positive_traces.values()))
        return self._all_positives_cache

    @property
    def all_positive_traces(self):
        return self.all_positives_set

    @property
    def negative_traces_by_problem(self):
        if self._negative_traces_by_problem is None:
            negative_traces_each_problem = defaultdict(set)
            all_positive_traces = self.all_positives_set
            if pd is not None:
                for row in self.traces.itertuples():
                    if row.trace in all_positive_traces:
                        continue
                    clipped_trace = self._clip_negative_trace(int(row.problem_id), row.trace)
                    if clipped_trace is None or clipped_trace in all_positive_traces:
                        continue
                    negative_traces_each_problem[int(row.problem_id)].add(clipped_trace)
            else:
                for row in self.traces:
                    if row.trace in all_positive_traces:
                        continue
                    clipped_trace = self._clip_negative_trace(int(row.problem_id), row.trace)
                    if clipped_trace is None or clipped_trace in all_positive_traces:
                        continue
                    negative_traces_each_problem[int(row.problem_id)].add(clipped_trace)
            self._negative_traces_by_problem = negative_traces_each_problem
        return self._negative_traces_by_problem

    """Build the dataset by combining positive and negative traces.

       Returns:
       an throwaway iterator. If you call build_dataset() two times you get an empty result at the second call
    """

    def build_dataset(self):

        pos_set = self.all_positives_set
        neg_set = self.negative_traces

        gen_positive_traces = ((t, False) for t in pos_set)
        gen_negative_traces = ((t, True) for t in neg_set)

        return chain(gen_positive_traces, gen_negative_traces)

    @property
    def negative_traces(self):

        if self._negative_traces is None:
            flattened_negative_traces = set()
            for traces in self.negative_traces_by_problem.values():
                flattened_negative_traces.update(traces)
            self._negative_traces = flattened_negative_traces

        return self._negative_traces

    def _clip_negative_trace(self, problem_id: int, trace: tuple[str, ...]):
        positive_length = self.positive_trace_length_by_problem.get(int(problem_id))
        if positive_length is None:
            return None
        clipped_trace = tuple(trace[:positive_length])
        if not clipped_trace:
            return None
        return clipped_trace

    def _prefixes_good_traces_generator(self, all_optimal_traces):
        for trace in all_optimal_traces:
            yield tuple()
            for prefix_length in range(1, len(trace)):
                yield (trace[:prefix_length])


class _StrategyTraceSanitizer(AbstractTraceSanitizer):

    def __init__(self, wrapped: TraceSanitizer, positive_trace_strategy):
        self._wrapped = wrapped
        self._positive_trace_strategy = positive_trace_strategy
        self._positive_traces_by_problem = None
        self._all_positive_traces = None
        self._negative_traces_by_problem = None
        self._negative_traces = None

    @property
    def traces(self):
        return self._wrapped.traces

    @property
    def positive_traces_by_problem(self):
        if self._positive_traces_by_problem is None:
            self._positive_traces_by_problem = defaultdict(set)
            for problem_id, traces in self._wrapped.positive_traces_by_problem.items():
                self._positive_traces_by_problem[problem_id].update(
                    self._positive_trace_strategy.apply(set(traces))
                )
        return self._positive_traces_by_problem

    @property
    def all_positive_traces(self):
        if self._all_positive_traces is None:
            self._all_positive_traces = set(chain.from_iterable(self.positive_traces_by_problem.values()))
        return self._all_positive_traces

    @property
    def negative_traces_by_problem(self):
        if self._negative_traces_by_problem is None:
            negative_traces_each_problem = defaultdict(set)
            all_positive_traces = self.all_positive_traces
            if pd is not None and not isinstance(self.traces, list):
                for row in self.traces.itertuples():
                    if row.trace in all_positive_traces:
                        continue
                    clipped_trace = self._wrapped._clip_negative_trace(int(row.problem_id), row.trace)
                    if clipped_trace is None or clipped_trace in all_positive_traces:
                        continue
                    negative_traces_each_problem[int(row.problem_id)].add(clipped_trace)
            else:
                for row in self.traces:
                    if row.trace in all_positive_traces:
                        continue
                    clipped_trace = self._wrapped._clip_negative_trace(int(row.problem_id), row.trace)
                    if clipped_trace is None or clipped_trace in all_positive_traces:
                        continue
                    negative_traces_each_problem[int(row.problem_id)].add(clipped_trace)
            self._negative_traces_by_problem = negative_traces_each_problem
        return self._negative_traces_by_problem

    @property
    def negative_traces(self):
        if self._negative_traces is None:
            flattened_negative_traces = set()
            for traces in self.negative_traces_by_problem.values():
                flattened_negative_traces.update(traces)
            self._negative_traces = flattened_negative_traces
        return self._negative_traces


class TraceSanitizerFactory:

    def __init__(
        self,
        csv_path: str | Path,
        config_path: str | Path | None,
        positive_trace_relaxation: float = 0.0,
        keep_all_positive_traces: bool = False,
        planner_traces_path: str | Path | None = None,
    ):
        self._wrapped = TraceSanitizer(
            str(csv_path),
            None if config_path is None else str(config_path),
            positive_trace_relaxation=positive_trace_relaxation,
            keep_all_positive_traces=keep_all_positive_traces,
            planner_traces_path=planner_traces_path,
        )

    def with_strategy(self, positive_trace_strategy) -> AbstractTraceSanitizer:
        return _StrategyTraceSanitizer(self._wrapped, positive_trace_strategy)
