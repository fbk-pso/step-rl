from rltool.encoding.registry import (
    Adapter,
    EncodingSpec,
    get_spec,
    known_encodings,
    register,
)

# Importing this module has the side effect of registering the built-in
# encodings ("floatvec") via EncodingSpec. Anything that
# resolves an encoding by name should import this package first.
from rltool.encoding import builtin  # noqa: F401

__all__ = [
    "Adapter",
    "EncodingSpec",
    "get_spec",
    "known_encodings",
    "register",
]
