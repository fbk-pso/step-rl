"""Built-in encoding registrations.

Importing this module registers the encodings that ship with rl-tool. The
gym/policy layers look up the (adapter, network, obs_handler) bundle by
name via ``registry.get_spec``; the encoder factories themselves are
still built inside ``tamerlite4rl.encoder.get_encoders`` because they
need per-problem inputs (events, map_back_ai, ...) that
the registry has no business knowing about.

Importing this module is idempotent: ``register`` raises on duplicates,
so we guard the calls with a module-level sentinel.
"""

from __future__ import annotations

from rltool.encoding.adapters import (
    FloatVecAdapter,
)
from rltool.encoding.obs_handlers import (
    FloatVecObsHandler,
)
from rltool.encoding.registry import EncodingSpec, known_encodings, register
from tamerlite4rl.state_encoder_factories import (
    floatvec_state_encoder_factory,
)


def _register_builtins() -> None:
    if known_encodings():
        return

    # Inline import so that re-importing this module after registration
    # (the ``known_encodings()`` early-return above) does not pay the
    # cost of pulling in torch / torch_geometric a second time.
    from rltool.learner.net import Net

    register(
        EncodingSpec(
            name="floatvec",
            adapter=FloatVecAdapter(),
            network_cls=Net,
            obs_handler=FloatVecObsHandler(),
            state_encoder_factory=floatvec_state_encoder_factory,
        )
    )


_register_builtins()
