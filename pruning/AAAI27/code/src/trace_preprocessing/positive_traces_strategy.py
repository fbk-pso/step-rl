from abc import ABC, abstractmethod
from utility import prefixes_good_traces_generator


class PositiveTracesStrategy(ABC):

    @abstractmethod
    def apply(self, traces: set):
        pass

    def __hash__(self):
        return hash(type(self))

    def __eq__(self, other):
        return type(self) == type(other)


class WithPrefixes(PositiveTracesStrategy):

    def apply(self, traces: set):
        yield from traces
        yield from prefixes_good_traces_generator(traces)


class JustPrefixes(PositiveTracesStrategy):

    def apply(self, traces: set):
        yield from prefixes_good_traces_generator(traces)


class WithoutPrefixes(PositiveTracesStrategy):

    def apply(self, traces: set):
        yield from traces
