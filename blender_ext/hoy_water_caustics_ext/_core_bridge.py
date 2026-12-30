"""Strict vendored core import bridge without sys.path or os.environ mutation."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

_EXT_DIR = Path(__file__).resolve().parent
_VENDOR_DIR = _EXT_DIR / "vendor"
_VENDOR_INIT = _VENDOR_DIR / "hoy_water_caustics" / "__init__.py"


def _resolve_core_package_name() -> tuple[str, str | None]:
    """Return (module_name, relative_package_anchor) for hoy_water_caustics."""
    if _VENDOR_INIT.is_file():
        return ".vendor.hoy_water_caustics", __package__
    if _VENDOR_DIR.exists():
        raise ImportError(
            "Incomplete vendored core package: missing "
            f"{_VENDOR_INIT}"
        )
    return "hoy_water_caustics", None


def load_core_module() -> ModuleType:
    """Import the core hoy_water_caustics package."""
    name, package = _resolve_core_package_name()
    return importlib.import_module(name, package=package)


def load_core_submodule(submodule: str) -> ModuleType:
    """Import a submodule from the core hoy_water_caustics package."""
    name, package = _resolve_core_package_name()
    return importlib.import_module(f"{name}.{submodule}", package=package)


def load_config_module() -> ModuleType:
    return load_core_submodule("config")


def load_exr_io_module() -> ModuleType:
    return load_core_submodule("exr_io")


def load_output_tx_module() -> ModuleType:
    return load_core_submodule("output_tx")


def load_presets_module() -> ModuleType:
    return load_core_submodule("presets")


def load_impact_spots_module() -> ModuleType:
    return load_core_submodule("impact_spots")
