"""Built-in planning-side encoding registrations.

Importing this module registers the encodings that ship with tamerlite4rl
(``default``, future:  ``wlplan``, ``gnn``). New encodings (e.g. ``leapnp``) plug
in by importing :mod:`tamerlite4rl.planning_registry` and calling
``register`` from their own module — no edits to this file required.

This module is imported by :mod:`tamerlite4rl.__init__` so the
registrations happen at package import time.
"""

from __future__ import annotations

import os
import tempfile

from tamerlite4rl.planning_registry import EncodingSpec, known_encodings, register
from tamerlite4rl.state_encoder import (
    GeneralStateEncoder,
)
from tamerlite4rl.state_encoder_factories import (
    floatvec_state_encoder_factory,
)


def _register_builtins() -> None:
    if known_encodings():
        return

    register(
        EncodingSpec(
            name="floatvec",
            state_encoder_factory=floatvec_state_encoder_factory,
            general_state_encoder_cls=GeneralStateEncoder,
            net_attr="Net",
        )
    )


_register_builtins()
