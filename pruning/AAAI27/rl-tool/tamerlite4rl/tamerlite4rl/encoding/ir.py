from dataclasses import dataclass, field
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class FloatVecIR:
    """Fixed-size float vector encoding for the MLP path.

    ``values`` is the concatenation of per-head sub-vectors (fluents,
    actions, constants, goals, tn). ``split_geometry`` records the per-head
    sizes in order so the consumer can split back into heads. This is the
    same layout produced by ``StateEncoder.encode()``.
    """

    values: np.ndarray
    split_geometry: Tuple[int, ...]
