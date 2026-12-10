from abc import ABC, abstractmethod
from collections.abc import Iterable
from utils import get_prefixes_traces
from .types import TraceType


class PositiveTracesStrategy(ABC):

    @abstractmethod
    def apply(self, traces: Iterable[TraceType]):
        pass

    def __hash__(self):
        return hash(type(self))

    def __eq__(self, other):
        return type(self) == type(other)


class WithPrefixes(PositiveTracesStrategy):

    def apply(self, traces: Iterable[TraceType]):
        yield from traces
        yield from get_prefixes_traces(traces)


class JustPrefixes(PositiveTracesStrategy):

    def apply(self, traces: Iterable[TraceType]):
        yield from get_prefixes_traces(traces)


class WithoutPrefixes(PositiveTracesStrategy):

    def apply(self, traces: Iterable[TraceType]):
        yield from traces
