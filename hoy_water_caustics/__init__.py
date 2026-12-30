"""Pure-Python water wave PDE solver and HDR caustics generator."""

from __future__ import annotations

from . import caustics as _caustics
from . import config as _config
from . import emitters as _emitters
from . import foam as _foam
from . import presets as _presets
from . import solver as _solver

__version__ = "0.2.0"

_SUBMODULES = (_config, _presets, _emitters, _foam, _solver, _caustics)
__all__: list[str] = ["__version__"]
for _mod in _SUBMODULES:
    for _name in _mod.__all__:
        globals()[_name] = getattr(_mod, _name)
        __all__.append(_name)
del _mod, _name, _SUBMODULES
