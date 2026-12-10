from abc import ABC, abstractmethod
from typing import Any, NamedTuple, Union

from tamerlite4rl.encoding.ir import FloatVecIR

Encoding = Union[FloatVecIR]


class Encoder(ABC):
    """Stateless-from-the-outside encoder: given a planning state, return
    an IR object that downstream code can convert to tensors.

    Implementations may carry instance-level static structure (object/action
    skeletons, slot maps, color lookups) built once at construction.

    ``state_geometry`` is an arbitrary descriptor that the matching network
    reads to size its embeddings / input layers. Its shape is encoder-
    specific; the gym/learner/policy treat it as opaque.
    """

    @abstractmethod
    def encode(self, state: Any) -> Encoding:
        """Encode a single planning state."""

    @property
    @abstractmethod
    def state_geometry(self) -> NamedTuple:
        """Encoder-specific descriptor consumed by the matching network."""
