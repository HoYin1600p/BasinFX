"""Unit tests for hoy_water_caustics.exr_io, BakeSession, and cli."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import OpenImageIO as oiio

sys.dont_write_bytecode = True

from hoy_water_caustics import cli
from hoy_water_caustics.config import (
    ConfigValidationError,
    EmitterRainConfig,
    InitialSpectrumConfig,
    SimulationConfig,
    SolverNumericalError,
    config_from_dict,
    config_to_dict,
)
from hoy_water_caustics.exr_io import (
    BakeSession,
    ExrIOError,
    StrictJsonError,
    bake_sequence_to_dir,
    dumps_strict_json,
    load_bathymetry_exr,
    loads_strict_json,
    read_exr,
    write_exr,
)


def _small_cfg(**overrides) -> SimulationConfig:
    params = dict(
        resolution=16,
        num_frames=3,
        start_frame=1,
        fps=24.0,
        mode="periodic",
        loop=True,
        warmup_frames=2,
        seed=42,
        rays_per_cell_axis=1,
        initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
        rain=EmitterRainConfig(enabled=True, rate_hz=4.0, amplitude_m=0.12),
    )
    params.update(overrides)
    return SimulationConfig(**params)


class TestExrIOAndBakeSession(unittest.TestCase):
    def test_fp32_exact_1_50049_vs_half_and_metadata_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Single-channel signed height with hoy:generation_id.
            h = np.array([[-0.25, 0.0], [0.5, 1.50049]], dtype=np.float32)
            h_path = tdir / "height_0001.exr"
            write_exr(
                h_path,
                h,
                bit_depth="float32",
                compression="zips",
                extra_attribs={"hoy:generation_id": "a" * 32},
            )
            inp = oiio.ImageInput.open(str(h_path))
            self.assertIsNotNone(inp)
            try:
                spec = inp.spec()
                self.assertEqual(spec.format, oiio.FLOAT)
                self.assertEqual(tuple(spec.channelnames), ("Y",))
                self.assertIn(
                    spec.get_string_attribute("oiio:ColorSpace"),
                    ("Linear", "lin_rec709_scene"),
                )
                self.assertEqual(spec.get_string_attribute("hoy:generation_id"), "a" * 32)
            finally:
                inp.close()

            arr, meta = read_exr(h_path)
            self.assertEqual(arr.shape, (2, 2))
            self.assertEqual(arr.dtype, np.float32)
            self.assertLess(abs(float(arr[1, 1]) - 1.50049), 1e-6)
            self.assertAlmostEqual(float(arr[0, 0]), -0.25, places=6)
            self.assertEqual(meta.get("hoy:generation_id"), "a" * 32)

            # RGB FP32 vs HALF quantization check.
            rgb = np.full((2, 2, 3), 1.50049, dtype=np.float32)
            rgb[:, :, 0] = 0.25
            rgb[:, :, 2] = 7.25
            fp32_p = tdir / "rgb_fp32.exr"
            half_p = tdir / "rgb_half.exr"
            write_exr(fp32_p, rgb, bit_depth="float32")
            write_exr(half_p, rgb, bit_depth="float16")

            arr32, _ = read_exr(fp32_p)
            arr16, _ = read_exr(half_p)
            self.assertLess(abs(float(arr32[0, 0, 1]) - 1.50049), 1e-6)
            self.assertAlmostEqual(float(arr16[0, 0, 1]), 1.5009766, places=4)
            self.assertNotAlmostEqual(float(arr16[0, 0, 1]), 1.50049, places=4)

            inp_rgb = oiio.ImageInput.open(str(fp32_p))
            try:
                self.assertEqual(tuple(inp_rgb.spec().channelnames), ("R", "G", "B"))
            finally:
                inp_rgb.close()

    def test_half_overflow_and_negative_bathymetry_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            with self.assertRaises(ExrIOError):
                write_exr(
                    tdir / "ovf.exr",
                    np.full((4, 4), 70000.0, dtype=np.float32),
                    bit_depth="float16",
                )
            with self.assertRaises(ExrIOError):
                write_exr(
                    tdir / "inf_cast.exr",
                    np.full((4, 4), 1e300, dtype=np.float64),
                    bit_depth="float32",
                )
            bad_bathy = tdir / "neg_bathy.exr"
            write_exr(bad_bathy, np.full((16, 16), -0.1, dtype=np.float32))
            with self.assertRaises(ExrIOError):
                load_bathymetry_exr(bad_bathy, 16)

            wrong_res = tdir / "wrong_bathy.exr"
            write_exr(wrong_res, np.full((8, 8), 1.0, dtype=np.float32))
            with self.assertRaises(ExrIOError):
                load_bathymetry_exr(wrong_res, 16)

            ok_bathy = tdir / "ok_bathy.exr"
            write_exr(ok_bathy, np.full((16, 16), 1.25, dtype=np.float32))
            loaded = load_bathymetry_exr(ok_bathy, 16)
            self.assertEqual(loaded.shape, (16, 16))
            self.assertAlmostEqual(float(loaded[0, 0]), 1.25, places=6)

    def test_strict_json_rejections(self) -> None:
        bad_payloads: list[str | bytes] = [
            '{"x": 1e999}',
            '{"x": NaN}',
            '{"x": Infinity}',
            b"\xef\xbb\xbf{}",
            b"\xff\xfe",
            '{"a": {"b": 1, "b": 2}}',
            '{"a": 1, "a": 1}',
        ]
        for payload in bad_payloads:
            with self.assertRaises(StrictJsonError, msg=f"Should reject {payload!r}"):
                loads_strict_json(payload)

        with self.assertRaises((StrictJsonError, ValueError)):
            dumps_strict_json({"bad": float("nan")})

        # Unknown key & bool-as-number rejected by config_from_dict.
        d = config_to_dict(_small_cfg())
        d["extra_bad"] = 1
        with self.assertRaises(ConfigValidationError):
            config_from_dict(d)
        d2 = config_to_dict(_small_cfg())
        d2["num_frames"] = False
        with self.assertRaises(ConfigValidationError):
            config_from_dict(d2)

    def test_determinism_pixels_equal_generation_id_differs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "run1"
            out2 = Path(tmp) / "run2"
            cfg = _small_cfg()
            m1 = bake_sequence_to_dir(cfg, out1, overwrite=False)
            m2 = bake_sequence_to_dir(cfg, out2, overwrite=False)
            self.assertNotEqual(m1["generation_id"], m2["generation_id"])
            for stem in ("height", "normal", "caustics"):
                for k in range(1, 4):
                    a1, meta1 = read_exr(out1 / f"{stem}_{k:04d}.exr")
                    a2, meta2 = read_exr(out2 / f"{stem}_{k:04d}.exr")
                    self.assertTrue(np.array_equal(a1, a2))
                    self.assertEqual(meta1.get("hoy:generation_id"), m1["generation_id"])
                    self.assertEqual(meta2.get("hoy:generation_id"), m2["generation_id"])

    def test_bake_session_cancel_at_every_state_and_post_complete_close(self) -> None:
        target_states = ("PREFLIGHT", "WARMUP", "ALIGN", "OPTICS", "WRITE", "FINALIZE")
        for target_state in target_states:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / f"cancel_{target_state.lower()}"
                sess = BakeSession(_small_cfg(num_frames=2), out_dir, overwrite=False)
                seen_states: set[str] = set()
                cancelled = False
                try:
                    for _ in range(500):
                        seen_states.add(sess.state)
                        if not cancelled and sess.state == target_state:
                            sess.request_cancel()
                            cancelled = True
                        active = sess.step_unit()
                        if not active:
                            break
                finally:
                    sess.close()
                if cancelled:
                    self.assertEqual(sess.state, "CANCELLED", f"target={target_state}, seen={seen_states}")
                    self.assertFalse((out_dir / "manifest.json").exists())
                else:
                    self.fail(f"Never observed state {target_state} (seen={seen_states})")

        # Normal completion + idempotent post-COMPLETE close().
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "complete_run"
            sess = BakeSession(_small_cfg(num_frames=2), out_dir, overwrite=False)
            max_tick_s = 0.0
            while True:
                t0 = time.monotonic()
                active = sess.step_unit()
                max_tick_s = max(max_tick_s, time.monotonic() - t0)
                if not active:
                    break
            self.assertEqual(sess.state, "COMPLETE")
            self.assertFalse(sess.step_unit())
            manifest = sess.result_manifest
            self.assertIsNotNone(manifest)
            # close() post-COMPLETE must leave committed files intact.
            sess.close()
            sess.close()
            self.assertTrue((out_dir / "manifest.json").is_file())
            self.assertTrue((out_dir / "caustics_0001.exr").is_file())
            self.assertLess(max_tick_s, 10.0)

    def test_cli_exit_codes_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg_path = tdir / "cfg.json"
            out_ok = tdir / "out_ok"
            # Exit 0: dump-default-config, validate-config, bake with --no-jet --no-wake.
            rc_dump = cli.main(["dump-default-config", "--out", str(cfg_path)])
            self.assertEqual(rc_dump, 0)
            cfg_obj = loads_strict_json(cfg_path.read_bytes())
            cfg_obj["resolution"] = 16
            cfg_obj["num_frames"] = 2
            cfg_obj["warmup_frames"] = 2
            cfg_obj["rays_per_cell_axis"] = 1
            cfg_obj["jet"]["enabled"] = True
            cfg_obj["wake"]["enabled"] = True
            cfg_path.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8", newline="\n")

            self.assertEqual(cli.main(["validate-config", "--config", str(cfg_path)]), 0)
            self.assertEqual(
                cli.main(
                    [
                        "bake",
                        "--config",
                        str(cfg_path),
                        "--out",
                        str(out_ok),
                        "--no-jet",
                        "--no-wake",
                    ]
                ),
                0,
            )
            saved_manifest = loads_strict_json((out_ok / "manifest.json").read_bytes())
            self.assertFalse(saved_manifest["config"]["jet"]["enabled"])
            self.assertFalse(saved_manifest["config"]["wake"]["enabled"])

            # Exit 2: invalid config.
            bad_cfg = tdir / "bad.json"
            bad_obj = dict(cfg_obj)
            bad_obj["resolution"] = 2
            bad_cfg.write_text(json.dumps(bad_obj), encoding="utf-8")
            self.assertEqual(
                cli.main(["bake", "--config", str(bad_cfg), "--out", str(tdir / "out_bad")]),
                2,
            )

            # Exit 3: non-empty output dir without --overwrite.
            self.assertEqual(
                cli.main(["bake", "--config", str(cfg_path), "--out", str(out_ok)]),
                3,
            )

            # Exit 4: SolverNumericalError.
            with mock.patch.object(
                cli, "bake_sequence_to_dir", side_effect=SolverNumericalError("nan")
            ):
                self.assertEqual(
                    cli.main(
                        [
                            "bake",
                            "--config",
                            str(cfg_path),
                            "--out",
                            str(tdir / "out_nan"),
                        ]
                    ),
                    4,
                )

            # Exit 130: KeyboardInterrupt.
            with mock.patch.object(cli, "bake_sequence_to_dir", side_effect=KeyboardInterrupt()):
                self.assertEqual(
                    cli.main(
                        [
                            "bake",
                            "--config",
                            str(cfg_path),
                            "--out",
                            str(tdir / "out_cancel"),
                        ]
                    ),
                    130,
                )

            # Exit 2: non-mapping nested config sections (null, list, str).
            for bad_val in (None, [], "bad"):
                bad_nested = dict(cfg_obj)
                bad_nested["rain"] = bad_val
                bad_n_path = tdir / "bad_nested.json"
                bad_n_path.write_text(json.dumps(bad_nested), encoding="utf-8")
                self.assertEqual(
                    cli.main(["bake", "--config", str(bad_n_path), "--out", str(tdir / "out_bn")]),
                    2,
                )

    def test_bathymetry_png_rejected_header_before_read_and_closed_new_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Non-EXR format (PNG) rejected by load_bathymetry_exr.
            png_path = tdir / "fake_bathy.png"
            out = oiio.ImageOutput.create(str(png_path))
            self.assertIsNotNone(out)
            spec = oiio.ImageSpec(16, 16, 1, oiio.UINT8)
            self.assertTrue(out.open(str(png_path), spec))
            self.assertTrue(out.write_image(np.zeros((16, 16, 1), dtype=np.uint8)))
            out.close()
            with self.assertRaises(ExrIOError):
                load_bathymetry_exr(png_path, 16)

            # Header-before-read size mismatch must NOT call read_image().
            wrong_exr = tdir / "wrong_sz.exr"
            write_exr(wrong_exr, np.full((8, 8), 1.0, dtype=np.float32))
            real_open = oiio.ImageInput.open

            class _SpyInput:
                def __init__(self, inner):
                    self._inner = inner
                    self.read_called = False

                def __getattr__(self, name):
                    if name == "read_image":
                        def _spy(*a, **kw):
                            self.read_called = True
                            return self._inner.read_image(*a, **kw)
                        return _spy
                    return getattr(self._inner, name)

            spies = []

            def _wrapped_open(p):
                s = _SpyInput(real_open(p))
                spies.append(s)
                return s

            with mock.patch.object(oiio.ImageInput, "open", side_effect=_wrapped_open):
                with self.assertRaises(ExrIOError):
                    load_bathymetry_exr(wrong_exr, 16)
            self.assertTrue(spies and not spies[0].read_called)

            # config.validate() runs BEFORE loading bathymetry EXR in BakeSession.__init__.
            with mock.patch("hoy_water_caustics.exr_io._load_bathymetry_exr_internal") as mock_bathy:
                with self.assertRaises(ConfigValidationError):
                    BakeSession(_small_cfg(resolution=2), tdir / "bad_cfg_bathy", bathymetry_path=wrong_exr)
                mock_bathy.assert_not_called()

            # Saturated-chunk RAM preflight rejections (independent of resolution).
            with self.assertRaises(ConfigValidationError):
                SimulationConfig(
                    resolution=512,
                    num_frames=4,
                    max_ram_bytes=128 * 1024 * 1024,
                ).validate(uses_bathymetry=True)
            with self.assertRaises(ConfigValidationError):
                SimulationConfig(
                    resolution=128,
                    num_frames=4,
                    rays_per_cell_axis=3,
                    max_ram_bytes=96 * 1024 * 1024,
                ).validate(uses_bathymetry=False)
            with self.assertRaises(ConfigValidationError):
                SimulationConfig(
                    resolution=192,
                    num_frames=4,
                    rays_per_cell_axis=2,
                    max_ram_bytes=100 * 1024 * 1024,
                ).validate(uses_bathymetry=False)

            # dispersion=False progress advances smoothly to 100% (completed_units == total_units).
            sess_prog = BakeSession(_small_cfg(dispersion=False), tdir / "prog_nd")
            seen_units = []
            while sess_prog.step_unit():
                seen_units.append(sess_prog.completed_units)
            self.assertEqual(sess_prog.state, "COMPLETE")
            self.assertEqual(sess_prog.completed_units, sess_prog.total_units)
            sess_prog.close()

            # Multi-chunk (> 131,072 rays) progress accounts for timed sub-batches smoothly.
            sess_mc = BakeSession(
                _small_cfg(resolution=256, num_frames=1, rays_per_cell_axis=2, warmup_frames=1, dispersion=False),
                tdir / "prog_mc",
            )
            ratios = []
            while sess_mc.step_unit():
                if sess_mc.total_units > 0:
                    ratios.append(sess_mc.completed_units / sess_mc.total_units)
            self.assertEqual(sess_mc.state, "COMPLETE")
            self.assertEqual(sess_mc.completed_units, sess_mc.total_units)
            self.assertTrue(all(ratios[i] <= ratios[i + 1] + 1e-12 for i in range(len(ratios) - 1)))
            if len(ratios) >= 2:
                self.assertLess(1.0 - ratios[-2], 0.30)
            sess_mc.close()

            # step_unit() on closed NEW session raises RuntimeError.
            sess = BakeSession(_small_cfg(), tdir / "closed_new")
            sess.close()
            with self.assertRaises(RuntimeError):
                sess.step_unit()


if __name__ == "__main__":
    unittest.main()
