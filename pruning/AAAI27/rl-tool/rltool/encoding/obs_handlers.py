"""Per-encoding ObsHandler implementations.

The handler bridges the gymnasium observation dict (the public contract
returned by ``gym.step`` / ``gym.reset``) and the encoding's IR (the
adapter input). Three responsibilities:

  * ``state_to_payload``: from a planning state, produce the per-encoding
    keys of the obs dict (the gym then adds ``action_mask``).
  * ``obs_to_ir``: reverse direction used by the policy when it pulls
    items off the replay buffer.
  * ``build_obs_space``: per-encoding ``observation_space`` dict.

Kept in its own module (rather than ``builtin.py``) so the registry
side-effect import is just registration, not implementation.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from gymnasium.spaces import Box

from tamerlite4rl.encoding.ir import FloatVecIR
from abc import ABC, abstractmethod

_DEFAULT_HEAD_NAMES = ("fluents", "actions", "constants", "goals", "tn")


class ObsHandler(ABC):
    """Per-encoding bridge between the gymnasium observation dict and the
    encoding's IR. Lives next to the Adapter — together they let the
    unified policy and gym stay encoding-agnostic.
    """

    @abstractmethod
    def state_to_payload(self, state_encoder, state) -> Optional[Dict[str, Any]]:
        """Return the obs-dict fields contributed by the encoding for one
        state. Excludes ``action_mask`` — the gym layers that on.
        Returns ``None`` if encoding-specific preconditions aren't met
        (e.g. wlplan feature generator not attached yet)."""

    @abstractmethod
    def obs_to_ir(self, obs: Dict[str, Any]):
        """Reverse direction: extract an IR from one gymnasium-style obs
        dict (as produced by ``state_to_payload`` then merged with
        ``action_mask``)."""

    @abstractmethod
    def build_obs_space(self, state_geometry, num_actions: int) -> Dict[str, Any]:
        """Gymnasium ``observation_space`` dict for this encoding
        (excluding ``action_mask`` — that key is added by the gym)."""


class FloatVecObsHandler(ObsHandler):
    """Head-split observation for the MLP path.

    The obs dict carries one entry per non-zero head from
    ``_DEFAULT_HEAD_NAMES`` (``fluents``, ``actions``, ``constants``,
    ``goals``, ``tn``). This is also the layout the JSON test fixtures
    expect.
    """

    def state_to_payload(self, state_encoder, state) -> Dict[str, Any]:
        ir = state_encoder.encode(state)
        return self._split(ir.values, ir.split_geometry)

    def obs_to_ir(self, obs: Dict[str, Any]) -> FloatVecIR:
        parts = []
        sizes = []
        for name in _DEFAULT_HEAD_NAMES:
            if name in obs:
                arr = np.asarray(obs[name])
                parts.append(arr)
                sizes.append(int(arr.shape[0]))
        values = (
            np.concatenate(parts).astype(np.float64, copy=False)
            if parts
            else np.zeros(0, dtype=np.float64)
        )
        return FloatVecIR(values=values, split_geometry=tuple(sizes))

    def build_obs_space(self, state_geometry, num_actions: int) -> Dict[str, Any]:
        sg = state_geometry
        sd: Dict[str, Any] = {}
        if sg.num_fluents > 0:
            sd["fluents"] = Box(
                low=0, high=1.0, shape=(sg.num_fluents,), dtype=np.float64
            )
        if sg.num_actions > 0:
            sd["actions"] = Box(
                low=0, high=np.inf, shape=(sg.num_actions,), dtype=np.float64
            )
        if sg.num_constants > 0:
            sd["constants"] = Box(
                low=0, high=1.0, shape=(sg.num_constants,), dtype=np.float64
            )
        if sg.num_goals > 0:
            sd["goals"] = Box(
                low=-1.0, high=1.0, shape=(sg.num_goals,), dtype=np.float64
            )
        if sg.tn_size > 0:
            sd["tn"] = Box(
                low=0, high=float("inf"), shape=(sg.tn_size,), dtype=np.float64
            )
        return sd

    @staticmethod
    def _split(values, split_geometry) -> Dict[str, Any]:
        # split_geometry lists non-zero head sizes in the same order as
        # _DEFAULT_HEAD_NAMES filtered to non-zero heads. Reconstruct the
        # mapping by walking both side-by-side.
        res: Dict[str, Any] = {}
        idx = 0
        geo_iter = iter(split_geometry)
        for name in _DEFAULT_HEAD_NAMES:
            try:
                size = next(geo_iter)
            except StopIteration:
                break
            res[name] = np.asarray(values[idx : idx + size])
            idx += size
        return res
