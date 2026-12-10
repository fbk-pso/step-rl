from positive_traces_strategy import WithoutPrefixes
from trace_sanitizer import *


class TraceSanitizerRefinedNegatives(AbstractTraceSanitizer):

    def __init__(self, wrapped_trace_sanitizer_factory: TraceSanitizerFactory):
        self._wrapped_factory = wrapped_trace_sanitizer_factory

    @property
    def traces(self):
        return self._wrapped_factory.with_strategy(WithoutPrefixes()).traces

    @property
    def positive_traces_by_problem(self):
        return self._wrapped_factory.with_strategy(WithoutPrefixes()).positive_traces_by_problem

    @property
    def all_positive_traces(self):
        return self._wrapped_factory.with_strategy(WithoutPrefixes()).all_positive_traces

    @property
    def negative_traces_by_problem(self):
        return self._wrapped_factory.with_strategy(WithoutPrefixes()).negative_traces_by_problem

    @property
    def negative_traces(self):
        return self._wrapped_factory.with_strategy(WithoutPrefixes()).negative_traces

    @property
    def positive_trace_length_by_problem(self):
        return self._wrapped_factory._wrapped.positive_trace_length_by_problem

    def _clip_negative_trace(self, problem_id: int, trace: tuple[str, ...]):
        return self._wrapped_factory._wrapped._clip_negative_trace(problem_id, trace)


class TraceSanitizerRefinedNegativesWrtTSBT(TraceSanitizerRefinedNegatives):

    def __init__(self, wrapped_trace_sanitizer_factory: TraceSanitizerFactory, config_path: Path):
        super().__init__(wrapped_trace_sanitizer_factory)
        self._config_path = config_path
        self._refined_negative_traces: frozenset[tuple[str, ...]] = None
        self._refined_negative_traces_by_problem: dict[int, set[tuple[str, ...]]] | None = None

    @property
    def negative_traces_by_problem(self):
        if self._refined_negative_traces_by_problem is None:
            from true_shortest_bad_traces import negative_traces_refined_wrt_tsbt_by_problem_generator

            negative_by_problem = defaultdict(set)
            for problem_id, trace in negative_traces_refined_wrt_tsbt_by_problem_generator(
                self._config_path,
                self._wrapped_factory,
            ):
                clipped_trace = self._clip_negative_trace(int(problem_id), trace)
                if clipped_trace is None or clipped_trace in self.all_positive_traces:
                    continue
                negative_by_problem[int(problem_id)].add(clipped_trace)
            self._refined_negative_traces_by_problem = negative_by_problem
        return self._refined_negative_traces_by_problem

    @property
    def negative_traces(self):
        if self._refined_negative_traces is None:
            flattened = set()
            for traces in self.negative_traces_by_problem.values():
                flattened.update(traces)
            self._refined_negative_traces = frozenset(flattened)
        return self._refined_negative_traces


class TraceSanitizerRefinedNegativesWrtOpLen(TraceSanitizerRefinedNegatives):

    def __init__(self, wrapped_trace_sanitizer_factory: TraceSanitizerFactory):
        super().__init__(wrapped_trace_sanitizer_factory)
        self._refined_negative_traces: frozenset[tuple[str, ...]] = None
        self._refined_negative_traces_by_problem: dict[int, set[tuple[str, ...]]] | None = None

    def _cut_negative_traces_wrt_op_len(self):
        cut_traces = set()
        cut_traces_by_problem = defaultdict(set)
        raw_traces = self.traces
        for negative_trace in super().negative_traces:
            if pd is not None and not isinstance(raw_traces, list):
                matches = raw_traces[raw_traces["trace"] == negative_trace]
                if matches.empty:
                    continue
                problem_id_negative_trace = matches["problem_id"].iloc[0]
            else:
                problem_id_negative_trace = next(
                    (row.problem_id for row in raw_traces if row.trace == negative_trace),
                    None,
                )
                if problem_id_negative_trace is None:
                    continue

            candidate_cut_negative_trace = self._clip_negative_trace(int(problem_id_negative_trace), negative_trace)
            if candidate_cut_negative_trace is None:
                continue

            if candidate_cut_negative_trace in self.all_positive_traces:
                continue

            cut_traces.add(candidate_cut_negative_trace)
            cut_traces_by_problem[int(problem_id_negative_trace)].add(candidate_cut_negative_trace)
        self._refined_negative_traces = frozenset(cut_traces)
        self._refined_negative_traces_by_problem = cut_traces_by_problem

    @property
    def negative_traces_by_problem(self):
        if self._refined_negative_traces_by_problem is None:
            self._cut_negative_traces_wrt_op_len()
        return self._refined_negative_traces_by_problem

    @property
    def negative_traces(self):
        if self._refined_negative_traces is None:
            self._cut_negative_traces_wrt_op_len()
        return self._refined_negative_traces
