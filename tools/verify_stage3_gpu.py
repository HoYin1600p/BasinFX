"""Canonical GPU-lease supervised runner for Stage 3 RTX 5080 verification."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess  # nosec B404
import tempfile
from typing import Sequence
import uuid

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gpu_lease  # noqa: E402
import stage3_analyze  # noqa: E402
import win_job_runner  # noqa: E402

DEFAULT_BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
DEFAULT_LUXCORE_PROFILE = Path(r"H:\Blender\luxcore-profile")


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


def _get_parent_image_name(ppid: int | None = None) -> str | None:
    target_pid = os.getppid() if ppid is None else int(ppid)
    if os.name == "nt":
        try:
            proc = subprocess.run(  # nosec B603, B607
                ["tasklist", "/FI", f"PID eq {target_pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for row in csv.reader(io.StringIO(proc.stdout.strip())):
                    if len(row) >= 2 and row[1].strip().isdigit() and int(row[1].strip()) == target_pid:
                        return row[0].strip().lower()
        except (OSError, subprocess.SubprocessError):
            return None
        return None
    return "non-windows"


def _redact_private_paths(text: str) -> str:
    """Fail-closed single-pass standalone-token redaction of user profile paths and usernames."""
    home_path = Path.home()
    home_str = str(home_path).rstrip("\\/")
    home_alts: list[str] = []
    if home_str:
        for variant in sorted(
            {
                home_str,
                home_str.replace("\\", "/"),
                home_str.replace("\\", "\\\\"),
            },
            key=len,
            reverse=True,
        ):
            home_alts.append(rf"{re.escape(variant)}(?![^\W_])")
    tok_alts: list[str] = []
    for tok in sorted(
        {
            t
            for t in (
                os.environ.get("USERNAME", "").strip(),
                os.environ.get("USER", "").strip(),
                home_path.name.strip(),
            )
            if t and len(t) >= 2
        },
        key=len,
        reverse=True,
    ):
        tok_alts.append(rf"(?<![^\W_]){re.escape(tok)}(?![^\W_])")

    parts: list[str] = []
    if home_alts:
        parts.append(f"(?P<home>{'|'.join(home_alts)})")
    if tok_alts:
        parts.append(f"(?P<user>{'|'.join(tok_alts)})")
    if not parts:
        return text
    pattern = re.compile("|".join(parts), flags=re.IGNORECASE)
    return pattern.sub(
        lambda m: "<USER_HOME>" if m.group("home") is not None else "<USER>",
        text,
    )


def _redact_structured(obj: object) -> object:
    """Recursively redact strings in JSON-like dicts/lists/tuples."""
    if isinstance(obj, str):
        return _redact_private_paths(obj)
    if isinstance(obj, dict):
        return {k: _redact_structured(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_structured(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_redact_structured(v) for v in obj)
    return obj


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    encoded = json.dumps(payload, indent=2)
    try:
        tmp_path.write_text(encoded, encoding="utf-8", newline="\n")
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _print_log_tail(label: str, log_path: Path, text: str, max_lines: int = 30) -> None:
    lines = _redact_private_paths(text).splitlines()
    tail = "\n".join(lines[-max_lines:]) if lines else "(empty log)"
    safe_log_path = _redact_private_paths(str(log_path))
    print(f"{label} (log: {safe_log_path}):\n{tail}", file=sys.stderr)


def _snapshot_tree_mtimes(root: Path) -> dict[str, float]:
    snap: dict[str, float] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            p = Path(dirpath) / fname
            rel = str(p.relative_to(root))
            try:
                snap[rel] = p.stat().st_mtime
            except OSError:
                snap[rel] = -1.0
    return snap


_LUXCORE_CALIB_SCRIPT = r"""
import json
import math
from pathlib import Path
import sys
import bpy

out_dir = Path(sys.argv[sys.argv.index("--") + 1])
scene = bpy.context.scene
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

# Simple procedural pool reference for LuxCore Bidir/LightTracing comparison.
me_f = bpy.data.meshes.new("LuxFloor")
me_f.from_pydata([(-2, -2, -1.4), (2, -2, -1.4), (2, 2, -1.4), (-2, 2, -1.4)], [], [(0, 1, 2, 3)])
me_f.update()
floor = bpy.data.objects.new("LuxFloor", me_f)
scene.collection.objects.link(floor)
mat_f = bpy.data.materials.new("LuxFloorMat")
bsdf_f = mat_f.node_tree.nodes.get("Principled BSDF") or mat_f.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
bsdf_f.inputs["Base Color"].default_value = (0.82, 0.86, 0.88, 1.0)
bsdf_f.inputs["Roughness"].default_value = 0.55
floor.data.materials.append(mat_f)

me_w = bpy.data.meshes.new("LuxWater")
me_w.from_pydata([(-2, -2, 0.0), (2, -2, 0.0), (2, 2, 0.0), (-2, 2, 0.0)], [], [(0, 1, 2, 3)])
me_w.update()
water = bpy.data.objects.new("LuxWater", me_w)
scene.collection.objects.link(water)
mat_w = bpy.data.materials.new("LuxWaterMat")
nt_w = mat_w.node_tree
nt_w.nodes.clear()
glass = nt_w.nodes.new("ShaderNodeBsdfGlass")
glass.inputs["IOR"].default_value = 1.333
glass.inputs["Roughness"].default_value = 0.015
out_w = nt_w.nodes.new("ShaderNodeOutputMaterial")
nt_w.links.new(glass.outputs["BSDF"], out_w.inputs["Surface"])
water.data.materials.append(mat_w)

sun_d = bpy.data.lights.new("LuxSun", type="SUN")
sun_d.energy = 6.0
sun_o = bpy.data.objects.new("LuxSun", sun_d)
scene.collection.objects.link(sun_o)
sun_o.rotation_euler = (math.radians(45.0), 0.0, math.radians(15.0))

cam_d = bpy.data.cameras.new("LuxCam")
cam_d.lens = 35.0
cam_o = bpy.data.objects.new("LuxCam", cam_d)
scene.collection.objects.link(cam_o)
cam_o.location = (0.0, -4.3, 3.35)
cam_o.rotation_euler = (math.radians(49.0), 0.0, 0.0)
scene.camera = cam_o

scene.render.engine = "LUXCORE"
# Required BlendLuxCore v2.11.1 GPU rules: gpu_backend="CUDA" BEFORE update_devices_if_necessary(), CUDA_GPU only.
lc_prefs = (
    bpy.context.preferences.addons.get("bl_ext.user_default.blendluxcore")
    or bpy.context.preferences.addons.get("BlendLuxCore")
)
if lc_prefs is None:
    raise RuntimeError("BlendLuxCore addon not found in disposable profile")
if hasattr(lc_prefs.preferences, "gpu_backend"):
    lc_prefs.preferences.gpu_backend = "CUDA"
lc_cfg = scene.luxcore.config
if hasattr(scene.luxcore, "devices") and hasattr(scene.luxcore.devices, "update_devices_if_necessary"):
    scene.luxcore.devices.update_devices_if_necessary()
    for dev in scene.luxcore.devices.devices:
        if getattr(dev, "type", "") == "CUDA_GPU":
            dev.enabled = True
lc_cfg.device = "OCL"
lc_use_native_cpu = False
if hasattr(scene.luxcore, "devices") and hasattr(scene.luxcore.devices, "use_native_cpu"):
    scene.luxcore.devices.use_native_cpu = True
    lc_use_native_cpu = bool(scene.luxcore.devices.use_native_cpu)
lc_cfg.use_tiles = False
if hasattr(lc_cfg, "photongi") and hasattr(lc_cfg.photongi, "debug"):
    lc_cfg.photongi.debug = "off"
lc_cfg.path.hybridbackforward_enable = True
lc_cfg.path.hybridbackforward_lightpartition_opencl = 100.0
scene.luxcore.denoiser.enabled = True
scene.luxcore.denoiser.type = "OIDN"
scene.luxcore.halt.enable = True
scene.luxcore.halt.use_samples = True
scene.luxcore.halt.samples = 16
scene.luxcore.halt.use_light_samples = True
scene.luxcore.halt.light_samples = 16
scene.luxcore.halt.use_time = True
scene.luxcore.halt.time = 60
scene.render.resolution_x = 256
scene.render.resolution_y = 256
scene.render.resolution_percentage = 100

scene.render.use_compositing = True
if hasattr(scene, "compositing_node_group"):
    if scene.compositing_node_group is None:
        scene.compositing_node_group = bpy.data.node_groups.new("LuxComp", "CompositorNodeTree")
    cnt = scene.compositing_node_group
else:
    cnt = scene.node_tree
cnt.nodes.clear()
rl = cnt.nodes.new("CompositorNodeRLayers")
fo = cnt.nodes.new("CompositorNodeOutputFile")
if hasattr(fo.format, "media_type"):
    fo.format.media_type = "IMAGE"
fo.format.file_format = "OPEN_EXR"
fo.format.color_depth = "32"
if hasattr(fo, "file_name"):
    fo.file_name = ""
if hasattr(fo, "directory"):
    fo.directory = str(out_dir)
else:
    fo.base_path = str(out_dir)
if scene.view_layers:
    scene.view_layers[0].update_render_passes()
src_sock = rl.outputs.get("DENOISED")
if src_sock is None:
    raise RuntimeError("LuxCore DENOISED render pass socket not available; refusing silent fallback to Image.")
if hasattr(fo, "file_output_items"):
    fo.file_output_items.clear()
    item = fo.file_output_items.new("RGBA", "luxcore_calibration_ref_")
    item.save_as_render = False
    cnt.links.new(src_sock, fo.inputs[0])
else:
    fo.file_slots.clear()
    slot = fo.file_slots.new("luxcore_calibration_ref_")
    slot.save_as_render = False
    cnt.links.new(src_sock, fo.inputs[0])

scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(out_dir / "luxcore_calibration_ref.png")
bpy.ops.render.render(write_still=True)

# Normalize compositor numbered filename to luxcore_calibration_ref.exr if needed.
matches = sorted(out_dir.glob("luxcore_calibration_ref_*.exr"))
if matches:
    matches[0].replace(out_dir / "luxcore_calibration_ref.exr")
(out_dir / "luxcore_calib_runtime.json").write_text(
    json.dumps(
        {
            "device": str(lc_cfg.device),
            "use_native_cpu": lc_use_native_cpu,
            "hybridbackforward_enable": bool(lc_cfg.path.hybridbackforward_enable),
            "hybridbackforward_lightpartition_opencl": float(lc_cfg.path.hybridbackforward_lightpartition_opencl),
            "pass_used": "DENOISED",
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("LUXCORE_CALIB_OK")
"""


def _build_luxcore_disposable_copy(src_profile: Path, tmp_root: Path) -> Path:
    dst = tmp_root / "luxcore_profile_copy"
    shutil.copytree(src_profile, dst)
    return dst


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3 RTX 5080 verification under pinned GPU lease.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--blender-exe", type=Path, default=_resolve_default_blender_exe())
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num-frames", type=int, default=56)
    parser.add_argument("--timeout-s", type=float, default=900.0)
    parser.add_argument("--with-luxcore-calibration", action="store_true")
    parser.add_argument("--luxcore-profile", type=Path, default=DEFAULT_LUXCORE_PROFILE)
    parser.add_argument("--allow-custom-lock-path", action="store_true")
    parser.add_argument("--lock-path", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if os.name != "nt":
        print(
            "Stage 3 live GPU verification harness currently requires Windows (Win32 Job Objects).",
            file=sys.stderr,
        )
        return 2

    # Reject launch when invoked from inside blender.exe or when parent identity cannot be resolved.
    parent_name = _get_parent_image_name()
    if parent_name is None:
        print(
            "GPU_BUSY: Refusing Stage 3 launch because parent process image name could not be resolved.",
            file=sys.stderr,
        )
        return gpu_lease.EXIT_GPU_BUSY
    if parent_name == "blender.exe":
        print(
            "GPU_BUSY: Refusing Stage 3 launch because parent process is blender.exe.",
            file=sys.stderr,
        )
        return gpu_lease.EXIT_GPU_BUSY

    if args.with_luxcore_calibration and not args.luxcore_profile.is_dir():
        print(
            f"LuxCore calibration requested, but profile directory does not exist: {_redact_private_paths(str(args.luxcore_profile))}",
            file=sys.stderr,
        )
        return 1

    if args.lock_path is not None and not args.allow_custom_lock_path:
        print(
            "Refusing custom --lock-path without explicit --allow-custom-lock-path.",
            file=sys.stderr,
        )
        return 2
    effective_lock = args.lock_path if args.allow_custom_lock_path else gpu_lease.DEFAULT_LOCK_PATH
    run_id = uuid.uuid4().hex

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_script = TOOLS_DIR / "stage3_blender_scene.py"

    try:
        with gpu_lease.acquire_gpu_lease(
            "hoy-water-caustics-stage3",
            lock_path=effective_lock,
            force=False,
            allow_parent_pid=False,
        ) as lease_info:
            run_dir = out_dir / f"run_{run_id}"
            run_dir.mkdir(parents=True, exist_ok=False)
            with tempfile.TemporaryDirectory(prefix="hoy_wc_stage3_") as tmp:
                tdir = Path(tmp)
                cfg_dir = tdir / "user_config"
                ext_dir = tdir / "user_extensions"
                cfg_dir.mkdir(parents=True, exist_ok=True)
                ext_dir.mkdir(parents=True, exist_ok=True)

                # Build & install fresh extension into isolated profile.
                import build_extension  # noqa: E402

                ext_zip = build_extension.build_extension_zip(tdir / "dist", blender_exe=args.blender_exe)
                env = dict(os.environ)
                env["BLENDER_USER_CONFIG"] = str(cfg_dir)
                env["BLENDER_USER_EXTENSIONS"] = str(ext_dir)
                env["PYTHONPATH"] = ""
                env["PYTHONNOUSERSITE"] = "1"
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                env["PYTHONPYCACHEPREFIX"] = os.environ.get("PYTHONPYCACHEPREFIX") or str(tdir / "pycache")

                install_res = win_job_runner.run_in_job(
                    [
                        str(args.blender_exe),
                        "-b",
                        "--python-exit-code",
                        "1",
                        "--command",
                        "extension",
                        "install-file",
                        "-r",
                        "user_default",
                        "-e",
                        str(ext_zip),
                    ],
                    cwd=tdir,
                    env=env,
                    timeout_s=120.0,
                )
                if install_res.active_processes_after != 0:
                    print(
                        f"Job Object drain failed after extension install (active_processes_after={install_res.active_processes_after}).",
                        file=sys.stderr,
                    )
                    return 1
                if install_res.returncode != 0:
                    install_log = run_dir / "blender_install.log"
                    install_text = _redact_private_paths(
                        install_res.stdout + "\n" + install_res.stderr
                    )
                    install_log.write_text(
                        install_text,
                        encoding="utf-8",
                        newline="\n",
                    )
                    _print_log_tail(
                        f"Extension install failed (rc={install_res.returncode})",
                        install_log,
                        install_text,
                    )
                    return 1

                # --cycles-print-stats MUST appear AFTER '--'. Run Cycles Stage 3 scene FIRST.
                cmd = [
                    str(args.blender_exe),
                    "-b",
                    "--python-exit-code",
                    "1",
                    "--debug-cycles",
                    "--python",
                    str(scene_script),
                    "--",
                    "--cycles-print-stats",
                    "--out-dir",
                    str(run_dir),
                    "--run-id",
                    run_id,
                    "--samples",
                    str(args.samples),
                    "--resolution",
                    str(args.resolution),
                    "--num-frames",
                    str(args.num_frames),
                ]
                if args.with_luxcore_calibration:
                    cmd.append("--with-luxcore-calibration")

                run_res = win_job_runner.run_in_job(
                    cmd,
                    cwd=tdir,
                    env=env,
                    timeout_s=args.timeout_s,
                )
                lease_json = json.dumps(_redact_structured(lease_info), indent=2)
                raw_stage3_log = f"=== STDOUT ===\n{run_res.stdout}\n=== STDERR ===\n{run_res.stderr}\n"
                combined_log = (
                    f"=== LEASE ===\n{lease_json}\n"
                    f"=== STDOUT ===\n{_redact_private_paths(run_res.stdout)}\n"
                    f"=== STDERR ===\n{_redact_private_paths(run_res.stderr)}\n"
                )
                log_path = run_dir / "blender_stage3.log"
                log_path.write_text(combined_log, encoding="utf-8", newline="\n")
                if run_res.active_processes_after != 0:
                    print(
                        f"Job Object drain failed after Cycles Stage 3 run (active_processes_after={run_res.active_processes_after}).",
                        file=sys.stderr,
                    )
                    return 1
                if run_res.timed_out or run_res.returncode != 0:
                    reason = "timed out" if run_res.timed_out else f"rc={run_res.returncode}"
                    _print_log_tail(
                        f"Stage 3 Blender run failed ({reason})",
                        log_path,
                        run_res.stdout + "\n" + run_res.stderr,
                    )
                    return 1

                # Optional disposable-copy BlendLuxCore calibration AFTER Cycles Stage 3 completes.
                if args.with_luxcore_calibration:
                    snap_before = _snapshot_tree_mtimes(args.luxcore_profile)
                    lux_copy = _build_luxcore_disposable_copy(args.luxcore_profile, tdir)
                    lux_env = dict(os.environ)
                    lux_env["BLENDER_USER_CONFIG"] = str(lux_copy / "config")
                    lux_env["BLENDER_USER_EXTENSIONS"] = str(lux_copy / "extensions")
                    lux_env["PYTHONPATH"] = ""
                    lux_env["PYTHONNOUSERSITE"] = "1"
                    lux_env["PYTHONDONTWRITEBYTECODE"] = "1"
                    lux_env["PYTHONPYCACHEPREFIX"] = os.environ.get("PYTHONPYCACHEPREFIX") or str(
                        tdir / "lux_pycache"
                    )
                    lux_script = tdir / "luxcore_calib_inner.py"
                    lux_script.write_text(_LUXCORE_CALIB_SCRIPT, encoding="utf-8", newline="\n")
                    lux_res = win_job_runner.run_in_job(
                        [
                            str(args.blender_exe),
                            "-b",
                            "--python-exit-code",
                            "1",
                            "--python",
                            str(lux_script),
                            "--",
                            str(run_dir),
                        ],
                        cwd=tdir,
                        env=lux_env,
                        timeout_s=min(args.timeout_s, 180.0),
                    )
                    lux_log = run_dir / "blender_luxcore_calib.log"
                    lux_log_text = _redact_private_paths(lux_res.stdout + "\n" + lux_res.stderr)
                    lux_log.write_text(lux_log_text, encoding="utf-8", newline="\n")
                    snap_after = _snapshot_tree_mtimes(args.luxcore_profile)
                    profile_unchanged = snap_before == snap_after
                    _write_json_atomic(
                        run_dir / "luxcore_calibration_params.json",
                        {
                            "disposable_profile_dir": "<TEMP_LUXCORE_COPY>",
                            "hybridbackforward_enable": True,
                            "hybridbackforward_lightpartition_opencl": 100.0,
                            "returncode": lux_res.returncode,
                            "timed_out": lux_res.timed_out,
                            "active_processes_after": lux_res.active_processes_after,
                            "source_profile_unchanged": profile_unchanged,
                        },
                    )
                    if lux_res.active_processes_after != 0:
                        print(
                            f"Job Object drain failed after LuxCore calibration (active_processes_after={lux_res.active_processes_after}).",
                            file=sys.stderr,
                        )
                        return 1
                    if lux_res.timed_out or lux_res.returncode != 0:
                        _print_log_tail(
                            f"LuxCore calibration failed (rc={lux_res.returncode})",
                            lux_log,
                            lux_log_text,
                        )
                        return 1
                    if not profile_unchanged:
                        print("LuxCore source profile was unexpectedly modified!", file=sys.stderr)
                        return 1

                rep = stage3_analyze.analyze_stage3_dir(
                    run_dir,
                    log_path=run_dir / "blender_stage3.log",
                    raw_log_text=raw_stage3_log,
                    expected_run_id=run_id,
                    require_luxcore=bool(args.with_luxcore_calibration),
                )
                _write_json_atomic(
                    out_dir / "latest_run.json",
                    {
                        "run_id": run_id,
                        "run_dir": run_dir.name,
                        "all_ok": bool(rep.get("all_ok")),
                    },
                )
    except win_job_runner.JobDrainError as exc:
        print(f"JOB_DRAIN_ERROR: {_redact_private_paths(str(exc))}", file=sys.stderr)
        return 1
    except gpu_lease.GpuBusyError as exc:
        print(f"GPU_BUSY: {_redact_private_paths(str(exc))}", file=sys.stderr)
        return gpu_lease.EXIT_GPU_BUSY

    return 0 if rep.get("all_ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
