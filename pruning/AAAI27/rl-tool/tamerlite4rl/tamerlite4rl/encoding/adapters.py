from abc import ABC, abstractmethod
from typing import Any, List

import numpy as np
import torch

from tamerlite4rl.encoding.ir import FloatVecIR


class Adapter(ABC):
    """Converts numpy IRs (produced by an Encoder) into the tensor form a
    network expects. The adapter is the only place that imports torch on
    behalf of an encoding."""

    @abstractmethod
    def to_tensor(self, ir: Any) -> Any:
        """Single-IR conversion (used at inference time / planner side)."""

    @abstractmethod
    def to_batch(self, irs: List[Any]) -> Any:
        """Batched conversion (used at train time)."""


class FloatVecAdapter(Adapter):
    """FloatVecIR -> torch.Tensor (and list-of-IR -> stacked tensor)."""

    def to_tensor(self, ir: FloatVecIR) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(ir.values, dtype=np.float32))

    def to_batch(self, irs: List[FloatVecIR]) -> torch.Tensor:
        if not irs:
            raise ValueError("to_batch called with empty IR list")
        # The Rust core bypasses Encoder.encode() and calls back into
        # eval_state_vecs with a plain list of float lists; accept that
        # shape too in addition to FloatVecIR.
        if isinstance(irs[0], FloatVecIR):
            stacked = np.stack([ir.values for ir in irs], axis=0)
        else:
            stacked = np.asarray(irs, dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(stacked, dtype=np.float32))
