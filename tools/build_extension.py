"""Temp-staged packager and validator for the Blender 5.2.2 LTS extension zip."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Sequence

sys.dont_write_bytecode = True

DEFAULT_BLENDER_EXE = Path(
    r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
)


def _resolve_default_blender_exe() -> Path:
    env_exe = os.environ.get("BLENDER_EXE", "").strip()
    if env_exe:
        return Path(env_exe)
    found = shutil.which("blender")
    if found:
        return Path(found)
    if os.name == "nt":
        return DEFAULT_BLENDER_EXE
    if sys.platform == "darwin":
        return Path("/Applications/Blender.app/Contents/MacOS/Blender")
    return Path("/usr/bin/blender")


_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_SRC_DIR = _REPO_ROOT / "blender_ext" / "hoy_water_caustics_ext"
_CORE_SRC_DIR = _REPO_ROOT / "hoy_water_caustics"
_LICENSE_PATH = _REPO_ROOT / "LICENSE"


def _ignore_junk(_dir: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name == "__pycache__" or name.endswith((".pyc", ".pyo")) or name == ".DS_Store":
            ignored.add(name)
    return ignored


def _isolated_env(temp_root: Path) -> dict[str, str]:
    cfg_dir = temp_root / "blender_config"
    ext_dir = temp_root / "blender_extensions"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)

    existing_pycache = os.environ.get("PYTHONPYCACHEPREFIX", "").strip()
    if existing_pycache:
        pycache_dir = Path(existing_pycache)
    else:
        pycache_dir = temp_root / "pycache"
    pycache_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["BLENDER_USER_CONFIG"] = str(cfg_dir)
    env["BLENDER_USER_EXTENSIONS"] = str(ext_dir)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONPYCACHEPREFIX"] = str(pycache_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_blender_ext(blender_exe: Path, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    cmd = [str(blender_exe), "--factory-startup", "--command", "extension", *args]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or "") + "\n" + (proc.stdout or "")
        raise RuntimeError(
            f"Blender extension command failed (exit {proc.returncode}): {' '.join(cmd)}\n{detail.strip()}"
        )
    return proc


def _verify_zip_contents(zip_path: Path, expected_core_py: list[str]) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]

    name_set = set(names)
    for forbidden in names:
        lower = forbidden.lower()
        if lower.endswith((".pyc", ".pyo")) or "/__pycache__/" in f"/{lower}/":
            raise RuntimeError(f"Extension zip contains forbidden bytecode entry: {forbidden}")

    required = ["blender_manifest.toml", "LICENSE", "vendor/__init__.py"]
    for req in required:
        if req not in name_set:
            raise RuntimeError(f"Extension zip missing required entry {req!r}")

    for py_name in expected_core_py:
        entry = f"vendor/hoy_water_caustics/{py_name}"
        if entry not in name_set:
            raise RuntimeError(f"Extension zip missing vendored module {entry!r}")


def build_extension_zip(
    output_dir: str | Path,
    blender_exe: str | Path | None = None,
) -> Path:
    """Stage, validate, build, and verify the Blender 5.2 extension zip."""
    blender = Path(blender_exe) if blender_exe is not None else _resolve_default_blender_exe()
    if not blender.is_file():
        raise FileNotFoundError(f"Blender executable not found: {blender}")
    if not _EXT_SRC_DIR.is_dir():
        raise FileNotFoundError(f"Extension source directory not found: {_EXT_SRC_DIR}")
    if not _CORE_SRC_DIR.is_dir():
        raise FileNotFoundError(f"Core package directory not found: {_CORE_SRC_DIR}")
    if not _LICENSE_PATH.is_file():
        raise FileNotFoundError(f"Repository LICENSE file not found: {_LICENSE_PATH}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    core_py_files = sorted(
        p.name
        for p in _CORE_SRC_DIR.iterdir()
        if p.is_file() and p.suffix == ".py" and not p.name.endswith((".pyc", ".pyo"))
    )
    if "__init__.py" not in core_py_files:
        raise RuntimeError(f"Core package missing __init__.py: {_CORE_SRC_DIR}")

    with tempfile.TemporaryDirectory(prefix="hoy_wc_build_") as tmp:
        temp_root = Path(tmp)
        stage_dir = temp_root / "stage" / "hoy_water_caustics_ext"
        stage_dir.parent.mkdir(parents=True, exist_ok=True)

        # Copy extension source excluding bytecode/cache
        shutil.copytree(_EXT_SRC_DIR, stage_dir, ignore=_ignore_junk)

        # Copy repository LICENSE
        shutil.copy2(_LICENSE_PATH, stage_dir / "LICENSE")

        # Create empty vendor/__init__.py (UTF-8, LF) and copy ALL hoy_water_caustics/*.py
        vendor_pkg_dir = stage_dir / "vendor" / "hoy_water_caustics"
        vendor_pkg_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "vendor" / "__init__.py").write_bytes(b"")
        for py_name in core_py_files:
            shutil.copy2(_CORE_SRC_DIR / py_name, vendor_pkg_dir / py_name)

        env = _isolated_env(temp_root)

        # Validate staged source directory
        _run_blender_ext(blender, ["validate", str(stage_dir)], env)

        # Build zip into temp dir first, then move exact zip to output_dir
        build_out_dir = temp_root / "dist"
        build_out_dir.mkdir(parents=True, exist_ok=True)
        _run_blender_ext(
            blender,
            ["build", "--source-dir", str(stage_dir), "--output-dir", str(build_out_dir)],
            env,
        )

        zips = sorted(build_out_dir.glob("*.zip"))
        if len(zips) != 1:
            raise RuntimeError(
                f"Expected exactly 1 built extension zip in {build_out_dir}, found {[p.name for p in zips]}"
            )
        built_zip = zips[0]

        # Validate built zip before publishing
        _run_blender_ext(blender, ["validate", str(built_zip)], env)
        _verify_zip_contents(built_zip, core_py_files)

        final_zip = out_dir / built_zip.name
        shutil.copy2(built_zip, final_zip)

    return final_zip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and validate the hoy_water_caustics_ext Blender 5.2 zip."
    )
    parser.add_argument("--output-dir", required=True, help="Directory for output .zip.")
    parser.add_argument("--blender-exe", default=None, help="Path to blender.exe.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_zip = build_extension_zip(args.output_dir, blender_exe=args.blender_exe)
    print(str(out_zip))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
