from collections.abc import Iterable
import importlib
from pathlib import Path
from .abstract_trace_sanitizer import AbstractTraceSanitizer, RawRLTraceSanitizerView
from examples import ProblemGenerator
from . import positive_traces_strategy
from .positive_traces_strategy import JustPrefixes, PositiveTracesStrategy, WithPrefixes
from .trace_sanitizer_decorator import TraceSanitizerConflictResolution, TraceSanitizerRefinedNegativesWrtOpLen, TraceSanitizerRefinedNegativesWrtTSBT
from .traces_loader import TracesLoader
from utils import fetch_config, validate_and_get_subclass
from tamerlite.engine import TamerLite


class TraceSanitizerFactory:

    def __init__(self, traces_loader: TracesLoader):
        self._traces_loader = traces_loader
        self._cache_views: dict[PositiveTracesStrategy, RawRLTraceSanitizerView] = {}

    def with_strategy(
        self,
        positive_strategy: PositiveTracesStrategy,
        which_problem_id: int | None = None,
    ) -> AbstractTraceSanitizer:
        if positive_strategy not in self._cache_views:
            self._cache_views[positive_strategy] = RawRLTraceSanitizerView(
                positive_traces_strategy=positive_strategy,
                traces_loader=self._traces_loader,
                which_problem_id=which_problem_id,
            )
        return self._cache_views[positive_strategy]

    def build_sanitizer_from_pipeline(
        self,
        refinement_pipeline: Iterable[str],
        *,
        base_strategy: str,
        config_path: Path | None = None,
        problem_id_tsb: int | None = None,
        timeout: int = 180,
    ):

        valid_class_strategy = validate_and_get_subclass(
            cls=PositiveTracesStrategy,
            module_name=positive_traces_strategy,
            sub_class_name=base_strategy,
        )

        trace_sanitizer = self.with_strategy(
            positive_strategy=valid_class_strategy(),
            which_problem_id=problem_id_tsb,
        )

        for ref in refinement_pipeline:
            match ref:
                case "tsb":
                    if not config_path:
                        raise ValueError(f"{ref} refinement step requires a path")

                    trace_sanitizer = self.with_refined_negatives_wrt_tsbt(
                        config_path=config_path,
                        trace_sanitizer=trace_sanitizer,
                        positive_strategy=WithPrefixes(),
                        problem_id_tsb=problem_id_tsb,
                        timeout=timeout,
                    )
                case "opt_len":
                    trace_sanitizer = TraceSanitizerRefinedNegativesWrtOpLen(trace_sanitizer)
                case _:
                    raise ValueError(f"'{ref}' is not a valid refinement step. "
                                     f"Valid options are: 'opt_len', 'tsb'.")

        trace_sanitizer = TraceSanitizerConflictResolution(trace_sanitizer)
        trace_sanitizer.set_stats()
        #trace_sanitizer._stats["final_positive_size"] = len(trace_sanitizer.all_positive_traces)
        trace_sanitizer._stats["final_negative_size"] = len(trace_sanitizer.negative_traces)

        return trace_sanitizer

    def with_refined_negatives_wrt_tsbt(
        self,
        trace_sanitizer: AbstractTraceSanitizer,
        config_path: Path,
        positive_strategy: PositiveTracesStrategy,
        problem_id_tsb: int | None,
        timeout: int,
    ) -> AbstractTraceSanitizer:
        trace_sanitizer_just_prefixes = self.with_strategy(JustPrefixes())
        prefixes_positive_traces = trace_sanitizer_just_prefixes.all_positive_traces

        problems_generator: ProblemGenerator = TraceSanitizerFactory._get_problems_generator(
            config_path)
        tamerlite = TamerLite()

        return TraceSanitizerRefinedNegativesWrtTSBT(
            tamerlite=tamerlite,
            problems_generator=problems_generator,
            wrapped_trace_sanitizer=trace_sanitizer,
            prefixes_positive_traces=prefixes_positive_traces,
            positive_traces_strategy=positive_strategy,
            which_problem_id=problem_id_tsb,
            timeout=timeout,
        )

    @staticmethod
    def _get_problems_generator(config_path: Path) -> ProblemGenerator:
        config = fetch_config(config_path)
        problems_config = config["problems_config"]
        module = importlib.import_module(problems_config["problem_package"])
        problem_params = [
            tuple(p) if isinstance(p, list) else p for p in problems_config["problem_params"]
        ]
        problems_generator = getattr(module, problems_config["problem_class"])(*problem_params)
        return problems_generator
