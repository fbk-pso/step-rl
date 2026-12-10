from utils import is_prefix_of
from .abstract_trace_sanitizer import *
from examples import ProblemGenerator
from .true_shortest_bad_traces import generate_traces_via_wastar
from tamerlite.engine import TamerLite
from .types import TraceType


class TraceSanitizerRefinedNegatives(AbstractTraceSanitizer):

    def __init__(self, wrapped_trace_sanitizer: AbstractTraceSanitizer):
        super().__init__()
        self._wrapped_ts = wrapped_trace_sanitizer

    def set_stats(self):
        self._wrapped_ts.set_stats()
        self._stats = self._wrapped_ts._stats

    @property
    def traces(self):
        return self._wrapped_ts.traces

    @property
    def optimal_length_by_problem(self):
        return self._wrapped_ts.optimal_length_by_problem

    @property
    def positive_traces_by_problem(self):
        return self._wrapped_ts.positive_traces_by_problem

    @property
    def all_positive_traces(self):
        return self._wrapped_ts.all_positive_traces

    @property
    def negative_traces(self):
        return self._wrapped_ts.negative_traces


class TraceSanitizerRefinedNegativesWrtTSBT(TraceSanitizerRefinedNegatives):

    def __init__(
        self,
        tamerlite: TamerLite,
        problems_generator: ProblemGenerator,
        wrapped_trace_sanitizer: AbstractTraceSanitizer,
        prefixes_positive_traces: AbstractSet[TraceType],
        positive_traces_strategy: PositiveTracesStrategy,
        timeout: int,
        which_problem_id: int | None = None,
    ):
        super().__init__(wrapped_trace_sanitizer)
        self._tamerlite = tamerlite
        self._problems_generator = problems_generator
        self._proper_prefixes_positive_traces = prefixes_positive_traces
        self._refined_negative_traces: frozenset[TraceType] = None
        self._augmented_positive_traces: frozenset[TraceType] = None
        self._refined_optimal_length_by_problem: dict[int, int] = None
        self._positive_traces_strategy = positive_traces_strategy
        self._which_problem_id = which_problem_id
        self._counter_bad_traces_found = 0
        self._timeout = timeout

    def set_stats(self):
        super().set_stats()
        self._compute_refined_traces()
        if self._which_problem_id is None:
            self._stats["true_negative_found"] = self._counter_bad_traces_found
        self._stats["positive_size_after_augmentation"] = len(self.all_positive_traces)

    @property
    def optimal_length_by_problem(self):
        if self._refined_optimal_length_by_problem is None:
            self._compute_refined_traces()
        return self._refined_optimal_length_by_problem

    @property
    def all_positive_traces(self):
        if self._augmented_positive_traces is None:
            self._compute_refined_traces()
        return self._augmented_positive_traces

    @property
    def negative_traces(self):
        if self._refined_negative_traces is None:
            self._compute_refined_traces()
        return self._refined_negative_traces

    def _traces_via_wastar(self):
        pbars = {}
        try:
            yield from generate_traces_via_wastar(
                problems_generator=self._problems_generator,
                tamerlite=self._tamerlite,
                trace_sanitizer=self._wrapped_ts,
                proper_prefixes_positive_traces=self._proper_prefixes_positive_traces,
                problem_id=self._which_problem_id,
                pbars=pbars,
                timeout=self._timeout,
            )
        finally:
            self._stats.update({name: pbar.n for name, pbar in pbars.items()})

    def _compute_refined_traces(self):

        if self._refined_negative_traces is not None:
            return

        all_positive_traces: set[TraceType] = super().all_positive_traces
        negative_traces_from_rl_refined: set[TraceType] = super().negative_traces.copy()
        self._refined_optimal_length_by_problem = super().optimal_length_by_problem.copy()
        refined_list = []
        positive_traces_found = []
        counter = 0

        for trace_found, label, id in self._traces_via_wastar():
            if label is True:
                trace_found_len = len(trace_found)
                if trace_found_len < super().optimal_length_by_problem[id]:
                    self._refined_optimal_length_by_problem[id] = trace_found_len

                positive_traces_found.append(trace_found)
                continue

            if trace_found in all_positive_traces:
                continue
            # bottleneck: in future we could consider to use a prefix tree/trie
            negative_traces_to_remove = {
                trace for trace in negative_traces_from_rl_refined
                if is_prefix_of(trace_found, trace)
            }
            negative_traces_from_rl_refined -= negative_traces_to_remove
            counter += 1
            refined_list.append(trace_found)

        self._counter_bad_traces_found = counter
        print(f"true shortest bad traces: {counter}")
        self._refined_negative_traces = frozenset(
            chain(refined_list, negative_traces_from_rl_refined))

        # unique_found = set(positive_traces_found)
        # print(f"positive_traces_found (raw list): {len(positive_traces_found)}")
        # print(f"positive_traces_found (unique): {len(unique_found)}")
        # print(f"overlap with existing positives: {len(unique_found & all_positive_traces)}")

        # strategy_applied = frozenset(self._positive_traces_strategy.apply(positive_traces_found))
        # print(f"after WithPrefixes strategy: {len(strategy_applied)}")
        # print(
        #     f"overlap strategy_applied vs existing: {len(strategy_applied & all_positive_traces)}")

        self._augmented_positive_traces = frozenset(
            chain(
                self._positive_traces_strategy.apply(positive_traces_found),
                all_positive_traces,
            ))


class TraceSanitizerRefinedNegativesWrtOpLen(TraceSanitizerRefinedNegatives):

    def __init__(self, wrapped_trace_sanitizer: AbstractTraceSanitizer):
        super().__init__(wrapped_trace_sanitizer)
        self._refined_negative_traces: frozenset[TraceType] = None

    def _cut_negative_traces_wrt_op_len(self):
        cut_traces = set()
        all_positive_traces = self.all_positive_traces
        trace_to_problem = self.traces.set_index("trace")["problem_id"].to_dict()

        for negative_trace in super().negative_traces:
            problem_id = trace_to_problem.get(negative_trace)
            if problem_id is None:
                cut_traces.add(negative_trace)
                continue
            max_len = super().optimal_length_by_problem.get(problem_id)
            candidate_cut_negative_trace = negative_trace[:max_len]

            if candidate_cut_negative_trace in all_positive_traces:
                continue

            cut_traces.add(candidate_cut_negative_trace)
        self._refined_negative_traces = frozenset(cut_traces)

    @property
    def negative_traces(self):
        if self._refined_negative_traces is None:
            self._cut_negative_traces_wrt_op_len()
        return self._refined_negative_traces


class TraceSanitizerConflictResolution(TraceSanitizerRefinedNegatives):

    def __init__(self, wrapped_trace_sanitizer: AbstractTraceSanitizer):
        super().__init__(wrapped_trace_sanitizer)
        self._negative_traces_conflict_resolved: frozenset[TraceType] = None

    @property
    def negative_traces(self):
        if self._negative_traces_conflict_resolved is None:
            all_positive_traces = self.all_positive_traces
            self._negative_traces_conflict_resolved = frozenset(
                neg_trace for neg_trace in super().negative_traces
                if neg_trace not in all_positive_traces)

        return self._negative_traces_conflict_resolved
