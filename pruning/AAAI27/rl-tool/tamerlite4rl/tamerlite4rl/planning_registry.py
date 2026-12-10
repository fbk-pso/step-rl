"""Planning-side encoding registry.

The training-side registry in :mod:`rltool.encoding.registry` knows
about ``network_cls`` and ``obs_handler`` — fields used only at train
time. The planner needs a parallel registry that carries only what's
relevant when solving with a trained model:

  * ``state_encoder_factory`` — per-instance state encoder construction
  * ``general_state_encoder_cls`` — per-domain state encoder class
  * ``net_attr`` — symbol name on the in-zip ``net.py`` module
  * ``post_load_hook`` — optional callback after model.zip is extracted
  * ``bundle_artifacts`` — optional, returns extra files to embed in
    ``model.zip`` at training save time

Both registries use the same string keys (``"floatvec"``, future ``"wlplan"``,
``"gnn"``, ``"leapnp"``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Type, Union


@dataclass(frozen=True)
class EncodingSpec:
    name: str
    state_encoder_factory: Callable[[Any], Any]
    general_state_encoder_cls: Type
    net_attr: str = "Net"
    post_load_hook: Optional[Callable[[Any, str, Any], None]] = None
    bundle_artifacts: Optional[Callable[[Any], Dict[str, Union[str, bytes]]]] = None


_REGISTRY: Dict[str, EncodingSpec] = {}


def register(spec: EncodingSpec) -> None:
    if spec.name in _REGISTRY:
        raise ValueError(f"planning encoding {spec.name!r} already registered")
    _REGISTRY[spec.name] = spec


def get_spec(name: str) -> EncodingSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown planning encoding {name!r}; registered: {sorted(_REGISTRY)}"
        ) from None


def known_encodings() -> tuple:
    return tuple(sorted(_REGISTRY))
