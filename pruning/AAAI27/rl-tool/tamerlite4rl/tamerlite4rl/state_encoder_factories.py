"""Per-encoding per-instance state-encoder factories.

The gym builds one state-encoder per problem instance. Each encoding
has a different state-encoder class with different constructor arity;
moving the dispatch here is what lets the unified gym stay agnostic of
the encoding it was configured for. The planner-side ``EncodingSpec``
in :mod:`tamerlite4rl.planning_registry` references the same factories,
so both train-time and plan-time go through one source of truth.

Each factory accepts a :class:`StateEncoderCtx` carrying everything any
encoding might need; the factory picks what it uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List

import unified_planning as up
from unified_planning.model.walkers import Simplifier

from tamerlite4rl import Effect, Event, simplify
from tamerlite4rl.state_encoder import (
    StateEncoder,
)


@dataclass
class StateEncoderCtx:
    """All inputs any per-instance state-encoder factory might need."""

    domain: Any
    general_state_encoder: Any
    encoder: Any
    map_back_ai: Callable
    initial_values: Dict[Any, Any]
    goals: Any


def _empty_subs_simplify(events_by_action: Dict[Any, List[Any]]) -> Dict[Any, List[Any]]:
    """Re-wrap events through ``simplify`` with an empty substitution.

    The substitution itself is a no-op (no fluents are replaced) but
    the round-trip through ``simplify`` materialises fresh ``Event``
    objects detached from the encoder's shared event map. The wlplan
    and gnn encoders rely on this independence when they mutate the
    per-instance event list.
    """
    out: Dict[Any, List[Any]] = {}
    empty_subs: Dict[int, Any] = {}
    for a, evs in events_by_action.items():
        new_evs = []
        for i, (t, ev) in enumerate(evs):
            new_c = simplify(ev.conditions, empty_subs)
            new_e = [
                Effect(eff.fluent, simplify(eff.value, empty_subs))
                for eff in ev.effects
            ]
            new_evs.append((t, Event(a, i, new_c, tuple(), tuple(), tuple(new_e))))
        out[a] = new_evs
    return out




def floatvec_state_encoder_factory(ctx: StateEncoderCtx):
    return StateEncoder(
        ctx.domain.environment,
        ctx.general_state_encoder,
        ctx.initial_values,
        ctx.goals,
    )
