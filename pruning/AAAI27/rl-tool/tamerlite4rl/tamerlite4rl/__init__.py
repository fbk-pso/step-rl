import os

os.environ["RUSTAMER_LIB"] = "rustamer4rl"

from tamerlite.core import HAdd, HFF, HMax, HMaxExplicit, Effect, Event, simplify
from tamerlite4rl.engine import SearchParams, MultiqueueParams

import tamerlite4rl.planning_builtin  # noqa: F401  (side-effect: register built-in encodings)
