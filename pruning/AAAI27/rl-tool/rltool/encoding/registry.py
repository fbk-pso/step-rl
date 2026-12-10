from dataclasses import dataclass
from typing import Any, Callable, Dict, Type

from rltool.encoding.adapters import Adapter


from rltool.encoding.obs_handlers import ObsHandler


@dataclass(frozen=True)
class EncodingSpec:
    """Bundle of plumbing keyed by encoding name.

    The encoder-building factory (``tamerlite4rl.encoder.get_encoders``)
    stays separate — it has per-problem inputs the registry doesn't own.
    The registry owns the parts the unified policy and gym look up
    symmetrically:

      * ``adapter`` — IR -> tensor conversion (train + inference)
      * ``network_cls`` — model class instantiated against ``state_geometry``
      * ``obs_handler`` — gym obs dict ↔ IR + ``observation_space`` shape
    """

    name: str
    adapter: Adapter
    network_cls: Type
    obs_handler: ObsHandler
    state_encoder_factory: Callable[[Any], Any]


_REGISTRY: Dict[str, EncodingSpec] = {}


def register(spec: EncodingSpec) -> None:
    if spec.name in _REGISTRY:
        raise ValueError(f"encoding {spec.name!r} already registered")
    _REGISTRY[spec.name] = spec


def get_spec(name: str) -> EncodingSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown encoding {name!r}; registered: {sorted(_REGISTRY)}"
        ) from None


def known_encodings() -> tuple:
    return tuple(sorted(_REGISTRY))
