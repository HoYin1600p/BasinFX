"""Tests for BasinFX v0.2.0 core physics, optics, foam, presets, relight, and CLI."""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import hoy_water_caustics as hwc  # noqa: E402
from hoy_water_caustics import (  # noqa: E402
    MIN_SUN_ELEVATION_DEG,
    ConfigValidationError,
    EmitterRainConfig,
    FoamConfig,
    InitialSpectrumConfig,
    OutputDirectoryUnsafeError,
    SimulationConfig,
    apply_soft_knee_cap,
    cli,
    config_from_dict,
    config_to_dict,
    effective_caustics_blur_px,
    get_preset,
    sky_angles_from_sun_dir,
    sun_dir_from_sky_angles,
)
from hoy_water_caustics.caustics import FrameOpticsStepper  # noqa: E402
from hoy_water_caustics.exr_io import (  # noqa: E402
    BakeSession,
    ExrIOError,
    RelightSession,
    bake_sequence_to_dir,
    read_exr,
    relight_sequence_from_dir,
    write_exr,
)
from hoy_water_caustics._manifest import compute_file_sha256  # noqa: E402
from hoy_water_caustics.foam import FoamAccumulator  # noqa: E402
from hoy_water_caustics.solver import IncrementalWaveSimulator  # noqa: E402


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main(args)
    return rc, out.getvalue(), err.getvalue()


class TestV020VersionAndCompat(unittest.TestCase):
    def test_version_bump_to_0_2_0(self) -> None:
        self.assertEqual(hwc.__version__, "0.2.0")
        pyproject = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "0.2.0"', pyproject)
        from hoy_water_caustics import exr_io

        with mock.patch.dict(sys.modules, {"hoy_water_caustics": None}):
            self.assertEqual(exr_io._get_generator_version(), "0.2.0")

    def test_legacy_v010_config_dict_and_positional_compat(self) -> None:
        legacy = config_to_dict(SimulationConfig(resolution=32, num_frames=2))
        legacy.pop("caustics_max_peak")
        legacy.pop("grazing_blur_scale")
        cfg = config_from_dict(legacy)
        self.assertIsNone(cfg.caustics_max_peak)
        self.assertFalse(cfg.grazing_blur_scale)

        # Verify positional construction through foam field still works unchanged.
        pos_cfg = SimulationConfig(
            32, 2, 1, 24.0, "periodic", 4.0, 1.4, 1.1, 0.65, 2, True, True, 2, 42,
            1.333, 1, False, 0.004, (0.0, 0.0, -1.0), 0.65, "float32", "zips", 65536,
            None, None,
            InitialSpectrumConfig(),
            EmitterRainConfig(enabled=False),
        )
        self.assertIsNone(pos_cfg.caustics_max_peak)
        self.assertFalse(pos_cfg.grazing_blur_scale)
        pos_cfg.validate()


class TestF1SkyAnglesAndCli(unittest.TestCase):
    def test_issue_vectors_zenith_bounds_and_night_roundtrip(self) -> None:
        # Exports present
        self.assertAlmostEqual(MIN_SUN_ELEVATION_DEG, math.degrees(math.asin(0.05)), places=12)

        v1 = sun_dir_from_sky_angles(46.0, 62.0)
        for a, b in zip(v1, (-0.61335, -0.32612, -0.71934)):
            self.assertAlmostEqual(a, b, places=5)
        e1, r1 = sky_angles_from_sun_dir(v1)
        self.assertAlmostEqual(e1, 46.0, places=9)
        self.assertAlmostEqual(r1, 62.0, places=9)

        v2 = sun_dir_from_sky_angles(7.5, 98.0)
        for a, b in zip(v2, (-0.98180, 0.13798, -0.13053)):
            self.assertAlmostEqual(a, b, places=5)
        e2, r2 = sky_angles_from_sun_dir(v2)
        self.assertAlmostEqual(e2, 7.5, places=9)
        self.assertAlmostEqual(r2, 98.0, places=9)

        # Exact zenith
        self.assertEqual(sun_dir_from_sky_angles(90.0, 123.0), (0.0, 0.0, -1.0))
        ez, rz = sky_angles_from_sun_dir((0.0, 0.0, -1.0))
        self.assertEqual(ez, 90.0)
        self.assertEqual(rz, 0.0)

        # Rotation wrapping
        self.assertAlmostEqual(sky_angles_from_sun_dir(sun_dir_from_sky_angles(30.0, -90.0))[1], 270.0, places=9)
        self.assertAlmostEqual(sky_angles_from_sun_dir(sun_dir_from_sky_angles(30.0, 450.0))[1], 90.0, places=9)

        # Boundary checks: exact min rejected, 2.866 accepted, >90 rejected
        with self.assertRaises(ConfigValidationError):
            sun_dir_from_sky_angles(MIN_SUN_ELEVATION_DEG, 0.0)
        with self.assertRaises(ConfigValidationError):
            sun_dir_from_sky_angles(2.0, 0.0)
        with self.assertRaises(ConfigValidationError):
            sun_dir_from_sky_angles(90.1, 0.0)
        with self.assertRaises(ConfigValidationError):
            sun_dir_from_sky_angles(True, 0.0)  # type: ignore[arg-type]
        with self.assertRaises(ConfigValidationError):
            sun_dir_from_sky_angles(float("nan"), 0.0)
        v_min_ok = sun_dir_from_sky_angles(2.866, 0.0)
        self.assertLess(v_min_ok[2], -0.05)

        # Night vector remains inspectable (signed elevation in [-90, 90]).
        night_z = math.sin(math.radians(2.2))
        night_xy = math.cos(math.radians(2.2))
        en, rn = sky_angles_from_sun_dir((-night_xy * math.sin(math.radians(40.0)), -night_xy * math.cos(math.radians(40.0)), night_z))
        self.assertAlmostEqual(en, -2.2, places=9)
        self.assertAlmostEqual(rn, 40.0, places=9)

    def test_cli_sun_dir_equals_and_sky_flags_mutual_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)

            # Negative-X = syntax
            out_eq = tdir / "eq_bake"
            rc, _stdout, _stderr = _run_cli([
                "bake", "--resolution", "16", "--num-frames", "1", "--warmup-frames", "0",
                "--rays-per-cell", "1", "--sun-dir=-0.61335,-0.32612,-0.71934",
                "--out", str(out_eq), "--quiet",
            ])
            self.assertEqual(rc, 0)
            m_eq = json.loads((out_eq / "manifest.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(m_eq["config"]["sun_dir"][0], -0.61335, places=5)

            # --sun-elevation + --sun-rotation
            out_sky = tdir / "sky_bake"
            rc, _stdout, _stderr = _run_cli([
                "bake", "--resolution", "16", "--num-frames", "1", "--warmup-frames", "0",
                "--rays-per-cell", "1", "--sun-elevation", "46.0", "--sun-rotation", "62.0",
                "--out", str(out_sky), "--quiet",
            ])
            self.assertEqual(rc, 0)
            m_sky = json.loads((out_sky / "manifest.json").read_text(encoding="utf-8"))
            for a, b in zip(m_sky["config"]["sun_dir"], (-0.61335, -0.32612, -0.71934)):
                self.assertAlmostEqual(a, b, places=5)

            # --sun-elevation alone defaults rotation to 0.0
            out_rot0 = tdir / "rot0_bake"
            rc, _stdout, _stderr = _run_cli([
                "bake", "--resolution", "16", "--num-frames", "1", "--warmup-frames", "0",
                "--rays-per-cell", "1", "--sun-elevation", "45.0",
                "--out", str(out_rot0), "--quiet",
            ])
            self.assertEqual(rc, 0)
            m_r0 = json.loads((out_rot0 / "manifest.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(m_r0["config"]["sun_dir"][0], 0.0, places=9)
            self.assertAlmostEqual(m_r0["config"]["sun_dir"][1], -math.sqrt(0.5), places=6)

            # Mutual exclusion & missing elevation -> exit 2
            for bad_args in (
                ["--sun-dir=0,0,-1", "--sun-elevation", "45.0"],
                ["--sun-dir=0,0,-1", "--sun-rotation", "10.0"],
                ["--sun-rotation", "10.0"],
                ["--sun-elevation", "2.865"],
            ):
                rc, _out, _err = _run_cli([
                    "bake", "--resolution", "16", "--num-frames", "1", "--warmup-frames", "0",
                    "--rays-per-cell", "1", *bad_args, "--out", str(tdir / "bad"), "--quiet",
                ])
                self.assertEqual(rc, 2, f"Expected exit 2 for {bad_args}")


class TestF6F11SoftKneeAndGrazingBlur(unittest.TestCase):
    def test_validation_and_grazing_blur_scaling(self) -> None:
        for bad_cap in (True, False, float("nan"), float("inf"), 1.0, 1.49, 0.0, -5.0):
            with self.assertRaises(ConfigValidationError):
                SimulationConfig(resolution=16, num_frames=1, caustics_max_peak=bad_cap).validate()  # type: ignore[arg-type]

        # Grazing blur scaling
        sun_46 = sun_dir_from_sky_angles(46.0, 62.0)
        sun_75 = sun_dir_from_sky_angles(7.5, 98.0)
        c_off = SimulationConfig(resolution=16, num_frames=1, blur_px=0.55, sun_dir=sun_75, grazing_blur_scale=False)
        self.assertEqual(effective_caustics_blur_px(c_off), 0.55)
        c_zero = SimulationConfig(resolution=16, num_frames=1, blur_px=0.0, sun_dir=sun_75, grazing_blur_scale=True)
        self.assertEqual(effective_caustics_blur_px(c_zero), 0.0)
        c_high = SimulationConfig(resolution=16, num_frames=1, blur_px=0.55, sun_dir=sun_46, grazing_blur_scale=True)
        self.assertAlmostEqual(effective_caustics_blur_px(c_high), 0.55, places=12)
        c_low = SimulationConfig(resolution=16, num_frames=1, blur_px=0.55, sun_dir=sun_75, grazing_blur_scale=True)
        expected_low = 0.55 * math.sqrt(math.sin(math.radians(45.0)) / abs(sun_75[2]))
        self.assertAlmostEqual(effective_caustics_blur_px(c_low), expected_low, places=9)
        c_clamp = SimulationConfig(resolution=16, num_frames=1, blur_px=12.0, sun_dir=sun_75, grazing_blur_scale=True)
        self.assertEqual(effective_caustics_blur_px(c_clamp), 16.0)

    def test_soft_knee_c1_monotonic_mean_preservation_and_sparse_cases(self) -> None:
        # C1 continuity at K = max(1.0, 0.75 * M)
        m = 10.0
        k = 7.5
        eps = 1e-6
        xs = np.array([k - eps, k, k + eps], dtype=np.float64)
        ys, lift, res = apply_soft_knee_cap(xs, m, preserve_mean=False)
        self.assertEqual(lift, 0.0)
        self.assertEqual(res, 0.0)
        self.assertAlmostEqual(ys[1], k, places=12)
        slope_l = (ys[1] - ys[0]) / eps
        slope_r = (ys[2] - ys[1]) / eps
        self.assertAlmostEqual(slope_l, 1.0, places=5)
        self.assertAlmostEqual(slope_r, 1.0, places=5)

        # Monotonicity & upper bound
        grid = np.linspace(0.0, 500.0, 1001, dtype=np.float64)
        capped, _, _ = apply_soft_knee_cap(grid, m, preserve_mean=False)
        self.assertTrue(bool(np.all(np.diff(capped) >= 0.0)))
        self.assertLessEqual(float(np.max(capped)), m)

        # Exact closed-form convex lift on mean=1.0 heavy-tail field (96% 0.2, 4% 20.2)
        heavy = np.full(100, 0.2, dtype=np.float64)
        heavy[:4] = 20.2
        self.assertAlmostEqual(float(np.mean(heavy)), 1.0, places=12)
        lifted, alpha, res_e = apply_soft_knee_cap(heavy, m, preserve_mean=True)
        self.assertGreater(alpha, 0.0)
        self.assertAlmostEqual(float(np.mean(lifted)), 1.0, places=12)
        self.assertAlmostEqual(res_e, 0.0, places=12)
        self.assertLessEqual(float(np.max(lifted)), m)

        # Near-one cap works cleanly inside apply_soft_knee_cap
        near, alpha_n, res_n = apply_soft_knee_cap(heavy, 1.2, preserve_mean=True)
        self.assertGreater(alpha_n, 0.0)
        self.assertLessEqual(float(np.max(near)), 1.2)
        self.assertAlmostEqual(float(np.mean(near)), 1.0, places=12)
        self.assertAlmostEqual(res_n, 0.0, places=12)

        # Partially wet mask keeps dry cells strictly zero (no lifting)
        wet = np.ones_like(heavy, dtype=bool)
        wet[50:] = False
        partial, alpha_p, _ = apply_soft_knee_cap(heavy, m, preserve_mean=True, wet_mask=wet)
        self.assertEqual(alpha_p, 0.0)
        self.assertTrue(bool(np.all(partial[~wet] == 0.0)))

        # Reject bool/non-finite/<=1.0
        for bad in (True, float("nan"), float("inf"), 1.0, 0.5):
            with self.assertRaises(ConfigValidationError):
                apply_soft_knee_cap(grid, bad)  # type: ignore[arg-type]

    def test_peak_warning_fixture_and_capped_relight(self) -> None:
        base = get_preset("tropical_lagoon").config
        sun_75 = sun_dir_from_sky_angles(7.5, 98.0)
        cfg = replace(
            base,
            resolution=256,
            num_frames=1,
            rays_per_cell_axis=1,
            dispersion=False,
            blur_px=0.55,
            sun_dir=sun_75,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            uncapped_dir = tdir / "uncapped"
            rc, _out, err = _run_cli([
                "bake",
                "--preset", "tropical_lagoon",
                "--resolution", "256",
                "--num-frames", "1",
                "--rays-per-cell", "1",
                "--no-dispersion",
                "--blur-px", "0.55",
                "--sun-elevation", "7.5",
                "--sun-rotation", "98.0",
                "--out", str(uncapped_dir),
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            m = json.loads((uncapped_dir / "manifest.json").read_text(encoding="utf-8"))
            peak = m["stats"]["caustics_peak_max"]
            self.assertGreater(peak, 25.0)
            self.assertAlmostEqual(peak, 30.59, delta=0.5)
            self.assertIn("peak_warning", m["stats"])
            self.assertIn("Warning:", err)
            self.assertIn("25.0x", err)

            # Capped relight enforces <= 10.0 and preserves mean ~ 1.0 with separate lift alpha.
            capped_dir = tdir / "capped"
            m_cap = relight_sequence_from_dir(
                uncapped_dir,
                capped_dir,
                overrides={"caustics_max_peak": 10.0},
            )
            self.assertLessEqual(m_cap["stats"]["caustics_peak_max"], 10.0)
            self.assertNotIn("peak_warning", m_cap["stats"])
            f0 = m_cap["stats"]["frames"][0]
            self.assertAlmostEqual(f0["caustics_mean"], 1.0, delta=1e-3)
            self.assertIn("soft_knee_lift_alpha", f0)
            self.assertGreater(f0["soft_knee_lift_alpha"], 0.0)

            # Low cap (< 4.0) emits warning.
            low_warns: list[str] = []
            relight_sequence_from_dir(
                uncapped_dir,
                tdir / "low_cap",
                overrides={"caustics_max_peak": 2.0},
                warnings_out=low_warns,
            )
            self.assertTrue(any("below 4.0" in w for w in low_warns))

            # Verify grazing blur scaling reduces peak on uncapped fixture.
            cfg_scaled = replace(cfg, grazing_blur_scale=True)
            m_sc = bake_sequence_to_dir(cfg_scaled, tdir / "scaled")
            self.assertLess(m_sc["stats"]["caustics_peak_max"], peak)


class TestF7FoamCalibrationAndWarmupFastPath(unittest.TestCase):
    def test_preset_thresholds_and_lagoon_cove_calibration(self) -> None:
        # calm_pool untouched
        calm = get_preset("calm_pool").config.foam
        self.assertEqual((calm.steepness_threshold, calm.curvature_threshold, calm.splash_threshold), (0.25, 8.0, 0.45))
        lagoon = get_preset("tropical_lagoon").config.foam
        self.assertEqual((lagoon.steepness_threshold, lagoon.curvature_threshold, lagoon.decay_per_s, lagoon.shore_depth_m, lagoon.splash_threshold), (0.14, 0.85, 1.5, 0.22, 0.25))
        cove = get_preset("shallow_cove").config.foam
        self.assertEqual((cove.steepness_threshold, cove.curvature_threshold, cove.decay_per_s, cove.shore_depth_m, cove.splash_threshold), (0.14, 1.35, 1.6, 0.25, 0.25))
        pond = get_preset("murky_pond").config.foam
        self.assertEqual((pond.steepness_threshold, pond.curvature_threshold, pond.decay_per_s, pond.shore_depth_m, pond.splash_threshold), (0.14, 2.0, 1.5, 0.16, 0.28))

        for name in ("tropical_lagoon", "shallow_cove"):
            p = get_preset(name).config
            cfg = replace(p, resolution=256, foam=replace(p.foam, enabled=True))
            sim = IncrementalWaveSimulator(cfg)
            acc = FoamAccumulator(cfg, cfg.validate())
            acc.warmup_ambient_loop(sim.schedule, sim.x_grid, sim.y_grid)
            cmax = 0.0
            means = []
            for _ in range(cfg.num_frames):
                f = None
                while f is None:
                    f = sim.step_unit(max_elapsed_s=1.0)
                r = acc.step_frame(f.height_m)
                cmax = max(cmax, r.crest_max)
                means.append(float(np.mean(r.foam_rgb[..., 0])))
            self.assertGreater(cmax, 0.0)
            self.assertLess(cmax, 0.8)
            self.assertLess(float(np.mean(means)), 0.08)

    def test_analytical_skip_and_early_exit_match_full_warmup_exact(self) -> None:
        # Sub-threshold ambient reproducer: quiet ambient skips crest warmup yet MUST produce
        # identical frame-1 splash_max == 1.0 by seeding _prev_height at exact T_clip!
        cfg = SimulationConfig(
            resolution=32,
            num_frames=4,
            fps=24.0,
            mode="periodic",
            domain_size_m=4.0,
            wave_speed_m_s=0.02,
            loop=True,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=1, max_wavenumber=1, amplitude_m=0.01),
            rain=EmitterRainConfig(enabled=False),
            foam=FoamConfig(enabled=True),
        )
        stepping = cfg.validate()
        sim = IncrementalWaveSimulator(cfg)
        b_slope, b_curv, _b_v = sim.schedule.ambient_foam_bounds()
        self.assertLess(b_slope, cfg.foam.steepness_threshold)
        self.assertLess(b_curv, cfg.foam.curvature_threshold)

        # Reference full warmup (bypass analytical skip)
        acc_ref = FoamAccumulator(cfg, stepping)
        dt = stepping.dt_frame_s
        n = cfg.num_frames
        warm_count = min(4 * n, max(8, math.ceil(5.0 / max(cfg.foam.decay_per_s * dt, 1e-4))))
        buf = np.empty((32, 32), dtype=np.float64)
        for s in range(warm_count):
            k = (n - warm_count + s) % n
            sim.schedule.evaluate_ambient(float(k + 1) * dt, sim.x_grid, sim.y_grid, out=buf)
            acc_ref.observe_warmup_frame(buf)

        # Analytical skip path
        acc_skip = FoamAccumulator(cfg, stepping)
        wt = acc_skip.prepare_ambient_warmup(sim.schedule, sim.x_grid, sim.y_grid, loop=True)
        self.assertEqual(wt, 0)
        self.assertTrue(acc_skip._warmup_skipped_subthreshold)

        # Early exit path (pretend triangle bounds were too loose by masking ambient_foam_bounds)
        acc_early = FoamAccumulator(cfg, stepping)
        with mock.patch.object(sim.schedule, "ambient_foam_bounds", return_value=(99.0, 99.0, 99.0)):
            wt_e = acc_early.prepare_ambient_warmup(sim.schedule, sim.x_grid, sim.y_grid, loop=True)
            self.assertEqual(wt_e, warm_count)
            more, stepped = acc_early.step_ambient_warmup(max_elapsed_s=None)
            self.assertFalse(more)
            self.assertEqual(stepped, n)  # exited after exactly 1 periodic cycle!

        # Compare frame 1..N outputs bit-for-bit across all 3 paths.
        f1_splash_seen = False
        for frame_i in range(n):
            frame = None
            while frame is None:
                frame = sim.step_unit(max_elapsed_s=1.0)
            r_ref = acc_ref.step_frame(frame.height_m)
            r_skip = acc_skip.step_frame(frame.height_m)
            r_early = acc_early.step_frame(frame.height_m)
            if frame_i == 0:
                self.assertEqual(r_ref.splash_max, 1.0)
                f1_splash_seen = True
            np.testing.assert_array_equal(r_skip.foam_rgb, r_ref.foam_rgb)
            np.testing.assert_array_equal(r_early.foam_rgb, r_ref.foam_rgb)
        self.assertTrue(f1_splash_seen)

        # Verify FINALIZE warning is NOT emitted when splash > 0 even if crest == 0 and shore == 0!
        with tempfile.TemporaryDirectory() as tmp:
            sess = BakeSession(replace(cfg, rays_per_cell_axis=1), Path(tmp) / "splash_only")
            m = sess.run_all()
            self.assertGreater(max(f["foam_splash_max"] for f in m["stats"]["frames"]), 0.0)
            self.assertFalse(any("produced 0.0 across all frames" in w for w in sess.warnings))

            # Verify FINALIZE warning IS emitted when all 3 RGB channels are 0.0.
            cfg_zero = SimulationConfig(
                resolution=16,
                num_frames=2,
                mode="periodic",
                depth_m=2.0,
                rays_per_cell_axis=1,
                initial_spectrum=InitialSpectrumConfig(enabled=False),
                rain=EmitterRainConfig(enabled=False),
                foam=FoamConfig(enabled=True),
            )
            sess_z = BakeSession(cfg_zero, Path(tmp) / "all_zero")
            sess_z.run_all()
            self.assertTrue(any("produced 0.0 across all frames" in w for w in sess_z.warnings))

    def test_zero_state_advection_blur_fast_path(self) -> None:
        cfg = SimulationConfig(resolution=16, num_frames=2, foam=FoamConfig(enabled=True))
        acc = FoamAccumulator(cfg)
        zeros = np.zeros((16, 16), dtype=np.float32)
        with (
            mock.patch("hoy_water_caustics.foam.bilinear_sample_2d", side_effect=AssertionError("should skip")),
            mock.patch("hoy_water_caustics.foam.gaussian_blur_2d", side_effect=AssertionError("should skip")),
        ):
            r = acc.step_frame(zeros)
        self.assertEqual(r.crest_max, 0.0)
        self.assertEqual(r.shore_max, 0.0)
        self.assertEqual(r.splash_max, 0.0)


class TestF5RelightSessionAndCli(unittest.TestCase):
    def test_relight_identity_sun_change_no_foam_and_metadata(self) -> None:
        cfg = SimulationConfig(
            resolution=32,
            num_frames=3,
            fps=24.0,
            mode="periodic",
            loop=True,
            warmup_frames=2,
            rays_per_cell_axis=1,
            dispersion=False,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=6, amplitude_m=0.04),
            rain=EmitterRainConfig(enabled=True, rate_hz=8.0, amplitude_m=0.16),
            foam=FoamConfig(enabled=True, steepness_threshold=0.08, curvature_threshold=1.5),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src = tdir / "day"
            m_src = bake_sequence_to_dir(cfg, src)
            src_gen = m_src["generation_id"]
            self.assertTrue(m_src["files"]["foam_used"])
            self.assertGreater(m_src["stepping"]["realized_rain_events"], 0)

            # 1) Bit-exact identity relight with unchanged optics
            ident = tdir / "ident"
            m_ident = relight_sequence_from_dir(src, ident)
            self.assertNotEqual(m_ident["generation_id"], src_gen)
            self.assertEqual(m_ident["relight_source_generation_id"], src_gen)
            self.assertEqual(m_ident["stepping"]["realized_rain_events"], m_src["stepping"]["realized_rain_events"])
            self.assertEqual(m_ident["stats"]["loop_diagnostics"], m_src["stats"]["loop_diagnostics"])
            self.assertEqual(m_ident["stats"]["foam_loop_diagnostics"], m_src["stats"]["foam_loop_diagnostics"])
            for f in range(1, 4):
                for kind in ("height", "normal", "caustics", "foam"):
                    a, ma = read_exr(src / f"{kind}_{f:04d}.exr")
                    b, mb = read_exr(ident / f"{kind}_{f:04d}.exr")
                    np.testing.assert_array_equal(a, b)
                    self.assertEqual(ma["hoy:generation_id"], src_gen)
                    self.assertEqual(mb["hoy:generation_id"], m_ident["generation_id"])
                self.assertEqual(
                    m_ident["stats"]["frames"][f - 1]["foam_splash_max"],
                    m_src["stats"]["frames"][f - 1]["foam_splash_max"],
                )

            # 2) CLI relight to golden hour without running solver/foam
            golden = tdir / "golden"
            rc, _out, _err = _run_cli([
                "bake",
                "--relight-from", str(src),
                "--out", str(golden),
                "--sun-elevation", "7.5",
                "--sun-rotation", "98.0",
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            m_gold = json.loads((golden / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m_gold["relight_source_generation_id"], src_gen)
            c_day, _ = read_exr(src / "caustics_0001.exr")
            c_gold, _ = read_exr(golden / "caustics_0001.exr")
            self.assertFalse(np.array_equal(c_day, c_gold))
            h_day, _ = read_exr(src / "height_0001.exr")
            h_gold, _ = read_exr(golden / "height_0001.exr")
            np.testing.assert_array_equal(h_day, h_gold)

            # 3) --no-foam strips foam EXRs and metadata (and allows depth override)
            nofoam = tdir / "nofoam"
            rc, _out, _err = _run_cli([
                "bake",
                "--relight-from", str(src),
                "--out", str(nofoam),
                "--no-foam",
                "--depth", "2.0",
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            m_nf = json.loads((nofoam / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(m_nf["files"]["foam_used"])
            self.assertNotIn("foam_loop_diagnostics", m_nf["stats"])
            self.assertNotIn("foam_splash_max", m_nf["stats"]["frames"][0])
            self.assertFalse((nofoam / "foam_0001.exr").exists())

            # Refusing depth override while keeping depth-dependent foam
            with self.assertRaises(ConfigValidationError):
                relight_sequence_from_dir(src, tdir / "bad_depth", overrides={"depth_m": 2.0})

            # Refusing --foam on a no-foam source
            with self.assertRaises(ConfigValidationError):
                relight_sequence_from_dir(nofoam, tdir / "bad_add_foam", include_foam=True)

            # 4) Clobber refusal + nested dir refusal + allowed in-place relight
            with self.assertRaises(OutputDirectoryUnsafeError):
                relight_sequence_from_dir(src, src, overwrite=True)
            with self.assertRaises(OutputDirectoryUnsafeError):
                relight_sequence_from_dir(src, src, allow_in_place=True)
            with self.assertRaises(OutputDirectoryUnsafeError):
                relight_sequence_from_dir(src, src / "nested_out")
            with self.assertRaises(OutputDirectoryUnsafeError):
                relight_sequence_from_dir(src, tdir)

            # In-place relight succeeds when BOTH flags are passed
            ip_copy = tdir / "inplace"
            relight_sequence_from_dir(src, ip_copy)
            rc, _out, _err = _run_cli([
                "bake",
                "--relight-from", str(ip_copy),
                "--out", str(ip_copy),
                "--allow-in-place-relight",
                "--overwrite",
                "--sun-elevation", "30.0",
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            m_ip = json.loads((ip_copy / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotEqual(m_ip["generation_id"], src_gen)

            # 5) Wave/domain/preset/config override refusals (CLI exit 2 & API)
            for bad_flags in (
                ["--resolution", "64"],
                ["--preset", "calm_pool"],
                ["--wave-speed", "2.0"],
                ["--seed", "99"],
                ["--no-wake"],
            ):
                rc, _out, _err = _run_cli([
                    "bake", "--relight-from", str(src), "--out", str(tdir / "bad_flag"),
                    *bad_flags, "--quiet",
                ])
                self.assertEqual(rc, 2, f"Expected exit 2 for {bad_flags}")
            with self.assertRaises(ConfigValidationError):
                relight_sequence_from_dir(src, tdir / "bad_kw", overrides={"resolution": 64})

    def test_bathymetry_hash_float16_warning_narrowing_and_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bathy_p = tdir / "bathy.exr"
            write_exr(bathy_p, np.full((16, 16), 1.2, dtype=np.float32))
            bathy_other = tdir / "bathy_other.exr"
            write_exr(bathy_other, np.full((16, 16), 0.9, dtype=np.float32))

            cfg_b = SimulationConfig(
                resolution=16, num_frames=2, warmup_frames=0, rays_per_cell_axis=1,
                initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
                rain=EmitterRainConfig(enabled=False),
            )
            src_b = tdir / "src_b"
            m_b = bake_sequence_to_dir(cfg_b, src_b, bathymetry_path=bathy_p)
            self.assertIn("bathymetry_sha256", m_b["files"])

            # Missing --bathymetry refused
            with self.assertRaises(ConfigValidationError):
                relight_sequence_from_dir(src_b, tdir / "miss_b")
            # Wrong bathymetry hash refused
            with self.assertRaises(ConfigValidationError):
                relight_sequence_from_dir(src_b, tdir / "wrong_b", bathymetry_path=bathy_other)
            # Matching bathymetry succeeds
            m_rb = relight_sequence_from_dir(src_b, tdir / "ok_b", bathymetry_path=bathy_p)
            self.assertEqual(m_rb["files"]["bathymetry_sha256"], m_b["files"]["bathymetry_sha256"])
            # Depth override refused on bathymetry
            with self.assertRaises(ConfigValidationError):
                relight_sequence_from_dir(src_b, tdir / "bad_db", bathymetry_path=bathy_p, overrides={"depth_m": 2.0})

            # Legacy v0.1.0 bathymetry manifest without bathymetry_sha256 warns and succeeds
            legacy_b = tdir / "legacy_b"
            shutil.copytree(src_b, legacy_b)
            lm = json.loads((legacy_b / "manifest.json").read_text(encoding="utf-8"))
            lm["files"].pop("bathymetry_sha256")
            (legacy_b / "manifest.json").write_text(json.dumps(lm), encoding="utf-8")
            leg_warns: list[str] = []
            relight_sequence_from_dir(legacy_b, tdir / "legacy_out", bathymetry_path=bathy_p, warnings_out=leg_warns)
            self.assertTrue(any("no bathymetry_sha256" in w for w in leg_warns))

            # Float32 -> float16 lossy narrowing refused
            with self.assertRaises(ConfigValidationError):
                relight_sequence_from_dir(src_b, tdir / "narrow", bathymetry_path=bathy_p, overrides={"bit_depth": "float16"})

            # Float16 source warns cleanly
            src_16 = tdir / "src_16"
            bake_sequence_to_dir(replace(cfg_b, bit_depth="float16"), src_16)
            w16: list[str] = []
            relight_sequence_from_dir(src_16, tdir / "out_16", warnings_out=w16)
            self.assertTrue(any("float16" in w for w in w16))

            # Concurrent source generation mismatch detection on per-frame read
            src_tamper = tdir / "src_tamper"
            relight_sequence_from_dir(src_16, src_tamper)
            sess = RelightSession(src_tamper, tdir / "tamper_out")
            tampered = False
            with self.assertRaises(OutputDirectoryUnsafeError):
                while sess.step_unit():
                    if not tampered and sess.state == "READ":
                        h, _ = read_exr(src_tamper / "height_0001.exr")
                        write_exr(
                            src_tamper / "height_0001.exr",
                            h,
                            bit_depth="float16",
                            extra_attribs={"hoy:generation_id": "0" * 32, "hoy:channel_kind": "height", "hoy:frame": 1},
                        )
                        tampered = True

            # FINALIZE is cancellable; out_dir is not created
            cancel_out = tdir / "cancel_out"
            sess_c = RelightSession(src_16, cancel_out)
            while sess_c.step_unit():
                if sess_c.state == "FINALIZE":
                    sess_c.request_cancel()
            self.assertEqual(sess_c.state, "CANCELLED")
            self.assertFalse(cancel_out.exists())

            # COMMIT is non-cancellable
            commit_out = tdir / "commit_out"
            sess_cm = RelightSession(src_16, commit_out)
            while sess_cm.step_unit():
                if sess_cm.state == "COMMIT":
                    sess_cm.request_cancel()
            self.assertEqual(sess_cm.state, "COMPLETE")
            self.assertTrue((commit_out / "manifest.json").is_file())


class TestRound1CoreCliRegressions(unittest.TestCase):
    @staticmethod
    def _write_custom_exr(
        path: Path,
        arr: np.ndarray,
        *,
        channelnames: tuple[str, ...],
        extra_attribs: dict[str, object],
    ) -> None:
        import OpenImageIO as oiio

        arr32 = np.ascontiguousarray(arr, dtype=np.float32)
        if arr32.ndim == 2:
            h, w = arr32.shape
            c = 1
            buf = arr32.reshape((h, w, 1))
        else:
            h, w, c = arr32.shape
            buf = arr32
        spec = oiio.ImageSpec(w, h, c, oiio.FLOAT)
        spec.channelnames = channelnames
        spec.attribute("oiio:ColorSpace", "Linear")
        spec.attribute("compression", "zips")
        for key, value in extra_attribs.items():
            spec.attribute(key, value)
        out = oiio.ImageOutput.create(str(path))
        assert out is not None
        assert out.open(str(path), spec)
        assert out.write_image(buf)
        assert out.close()

    def test_missing_and_directory_bathymetry_raise_exr_io_error_and_exit_3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            missing = tdir / "does_not_exist.exr"
            bathy_dir = tdir / "bathy_dir"
            bathy_dir.mkdir()
            valid_bathy = tdir / "valid_bathy.exr"
            write_exr(valid_bathy, np.full((16, 16), 1.1, dtype=np.float32))

            # Direct compute_file_sha256 safety
            for bad_path in (missing, bathy_dir):
                with self.assertRaises(ExrIOError):
                    compute_file_sha256(bad_path)

            cfg = SimulationConfig(
                resolution=16,
                num_frames=1,
                warmup_frames=0,
                rays_per_cell_axis=1,
                dispersion=False,
                initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
                rain=EmitterRainConfig(enabled=False),
            )
            # BakeSession API & CLI
            for bad_path in (missing, bathy_dir):
                with self.assertRaises(ExrIOError):
                    BakeSession(cfg, tdir / "bake_out_err", bathymetry_path=bad_path)
                rc, _out, err = _run_cli([
                    "bake",
                    "--resolution", "16",
                    "--num-frames", "1",
                    "--warmup-frames", "0",
                    "--rays-per-cell", "1",
                    "--bathymetry", str(bad_path),
                    "--out", str(tdir / "cli_bake_err"),
                    "--quiet",
                ])
                self.assertEqual(rc, 3, f"Expected exit 3 for bake --bathymetry {bad_path}: {err}")

            # RelightSession API & CLI on a valid bathymetry bake
            src_b = tdir / "src_b"
            bake_sequence_to_dir(cfg, src_b, bathymetry_path=valid_bathy)
            for bad_path in (missing, bathy_dir):
                with self.assertRaises(ExrIOError):
                    RelightSession(src_b, tdir / "rel_out_err", bathymetry_path=bad_path)
                rc, _out, err = _run_cli([
                    "bake",
                    "--relight-from", str(src_b),
                    "--bathymetry", str(bad_path),
                    "--out", str(tdir / "cli_rel_err"),
                    "--quiet",
                ])
                self.assertEqual(rc, 3, f"Expected exit 3 for relight --bathymetry {bad_path}: {err}")

    def test_relight_negated_booleans_exit_2_and_no_caustics_max_peak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = SimulationConfig(
                resolution=16,
                num_frames=2,
                warmup_frames=0,
                rays_per_cell_axis=1,
                dispersion=False,
                caustics_max_peak=8.0,
                initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
                rain=EmitterRainConfig(enabled=False),
            )
            src = tdir / "src"
            m_src = bake_sequence_to_dir(cfg, src)
            self.assertEqual(m_src["config"]["caustics_max_peak"], 8.0)

            for flag in ("--no-loop", "--no-auto-substep", "--no-spectrum", "--no-rain", "--no-jet", "--no-wake"):
                rc, _out, err = _run_cli([
                    "bake",
                    "--relight-from", str(src),
                    "--out", str(tdir / f"bad_{flag.lstrip('-')}"),
                    flag,
                    "--quiet",
                ])
                self.assertEqual(rc, 2, f"Expected exit 2 for {flag}, got {rc}: {err}")
                self.assertIn(flag, err)

            for flag in ("--loop", "--auto-substep", "--spectrum", "--rain", "--jet"):
                rc, _out, err = _run_cli([
                    "bake",
                    "--relight-from", str(src),
                    "--out", str(tdir / f"bad_pos_{flag.lstrip('-')}"),
                    flag,
                    "--quiet",
                ])
                self.assertEqual(rc, 2, f"Expected exit 2 for {flag}, got {rc}: {err}")
                self.assertIn(flag, err)

            # Mutual exclusion for --caustics-max-peak / --no-caustics-max-peak
            rc, _out, _err = _run_cli([
                "bake",
                "--relight-from", str(src),
                "--out", str(tdir / "bad_peak_combo"),
                "--caustics-max-peak", "10.0",
                "--no-caustics-max-peak",
                "--quiet",
            ])
            self.assertEqual(rc, 2)
            rc, _out, _err = _run_cli([
                "bake",
                "--resolution", "16",
                "--num-frames", "1",
                "--warmup-frames", "0",
                "--rays-per-cell", "1",
                "--caustics-max-peak", "10.0",
                "--no-caustics-max-peak",
                "--out", str(tdir / "bad_bake_peak_combo"),
                "--quiet",
            ])
            self.assertEqual(rc, 2)

            # --no-caustics-max-peak clears inherited cap during relight
            cleared = tdir / "cleared"
            rc, _out, err = _run_cli([
                "bake",
                "--relight-from", str(src),
                "--out", str(cleared),
                "--no-caustics-max-peak",
                "--quiet",
            ])
            self.assertEqual(rc, 0, err)
            m_clr = json.loads((cleared / "manifest.json").read_text(encoding="utf-8"))
            self.assertIsNone(m_clr["config"]["caustics_max_peak"])

    def test_relight_strict_exr_header_validation_before_reading_pixels(self) -> None:
        import OpenImageIO as oiio

        cfg = SimulationConfig(
            resolution=16,
            num_frames=1,
            warmup_frames=0,
            rays_per_cell_axis=1,
            dispersion=False,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
            rain=EmitterRainConfig(enabled=False),
            foam=FoamConfig(enabled=True, steepness_threshold=0.08, curvature_threshold=1.5),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src = tdir / "src"
            m_src = bake_sequence_to_dir(cfg, src)
            gen_id = m_src["generation_id"]
            h_orig, _ = read_exr(src / "height_0001.exr")
            f_orig, _ = read_exr(src / "foam_0001.exr")

            def _assert_rejected_without_pixel_read(case_name: str, src_dir: Path, target_file: str) -> None:
                read_calls: list[str] = []
                real_open = oiio.ImageInput.open

                def _spy_open(path_str: str, *args: object, **kwargs: object) -> object:
                    inp = real_open(path_str, *args, **kwargs)
                    if inp is None:
                        return None
                    real_read = inp.read_image

                    def _spy_read(*r_args: object, **r_kwargs: object) -> object:
                        read_calls.append(Path(path_str).name)
                        return real_read(*r_args, **r_kwargs)

                    class _Proxy:
                        def __getattr__(self, name: str) -> object:
                            if name == "read_image":
                                return _spy_read
                            return getattr(inp, name)

                    return _Proxy()

                with mock.patch("hoy_water_caustics.exr_io.oiio.ImageInput.open", side_effect=_spy_open):
                    with self.assertRaises(OutputDirectoryUnsafeError, msg=case_name):
                        relight_sequence_from_dir(src_dir, tdir / f"out_{case_name}")
                self.assertNotIn(target_file, read_calls, f"{case_name} read pixels of {target_file} before rejecting header")

            cases: list[tuple[str, str, np.ndarray, tuple[str, ...], dict[str, object]]] = [
                (
                    "missing_kind",
                    "height_0001.exr",
                    h_orig,
                    ("Y",),
                    {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": gen_id, "hoy:frame": 1},
                ),
                (
                    "missing_frame",
                    "height_0001.exr",
                    h_orig,
                    ("Y",),
                    {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": gen_id, "hoy:channel_kind": "height"},
                ),
                (
                    "fractional_frame",
                    "height_0001.exr",
                    h_orig,
                    ("Y",),
                    {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": gen_id, "hoy:channel_kind": "height", "hoy:frame": 1.5},
                ),
                (
                    "float_int_frame",
                    "height_0001.exr",
                    h_orig,
                    ("Y",),
                    {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": gen_id, "hoy:channel_kind": "height", "hoy:frame": 1.0},
                ),
                (
                    "wrong_frame",
                    "height_0001.exr",
                    h_orig,
                    ("Y",),
                    {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": gen_id, "hoy:channel_kind": "height", "hoy:frame": 2},
                ),
                (
                    "wrong_height_channel_name",
                    "height_0001.exr",
                    h_orig,
                    ("R",),
                    {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": gen_id, "hoy:channel_kind": "height", "hoy:frame": 1},
                ),
                (
                    "wrong_foam_channel_names",
                    "foam_0001.exr",
                    f_orig,
                    ("R", "G", "X"),
                    {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": gen_id, "hoy:channel_kind": "foam", "hoy:frame": 1},
                ),
            ]
            for name, filename, arr, ch_names, attribs in cases:
                bad_dir = tdir / f"bad_{name}"
                shutil.copytree(src, bad_dir)
                self._write_custom_exr(bad_dir / filename, arr, channelnames=ch_names, extra_attribs=attribs)
                _assert_rejected_without_pixel_read(name, bad_dir, filename)

    def test_bathymetry_snapshot_single_hash_decode_and_mismatch(self) -> None:
        import OpenImageIO as oiio

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bathy_p = tdir / "bathy.exr"
            bathy_alt = tdir / "bathy_alt.exr"
            write_exr(bathy_p, np.full((16, 16), 1.2, dtype=np.float32))
            write_exr(bathy_alt, np.full((16, 16), 0.7, dtype=np.float32))
            orig_bytes = bathy_p.read_bytes()
            import hashlib

            orig_sha = hashlib.sha256(orig_bytes).hexdigest()

            cfg = SimulationConfig(
                resolution=16,
                num_frames=1,
                warmup_frames=0,
                rays_per_cell_axis=1,
                dispersion=False,
                initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
                rain=EmitterRainConfig(enabled=False),
            )
            tmp_dir = Path(tempfile.gettempdir())
            before_snaps = set(tmp_dir.glob("hoy_bathy_*.exr"))

            # Replace bathy_p mid-flight right when OIIO opens the private temp snapshot:
            # recorded SHA and decoded pixels must both come from the original snapshot (1.2 m).
            opened_paths: list[str] = []
            real_open = oiio.ImageInput.open

            def _swap_on_oiio_open(path_str: str, *args: object, **kwargs: object) -> object:
                opened_paths.append(path_str)
                if Path(path_str) != bathy_p and "hoy_bathy_" in Path(path_str).name:
                    os.replace(bathy_alt, bathy_p)
                return real_open(path_str, *args, **kwargs)

            with mock.patch("hoy_water_caustics.exr_io.oiio.ImageInput.open", side_effect=_swap_on_oiio_open):
                sess = BakeSession(cfg, tdir / "snap_bake", bathymetry_path=bathy_p)
                m = sess.run_all()
            self.assertEqual(m["files"]["bathymetry_sha256"], orig_sha)
            self.assertAlmostEqual(m["files"]["bathymetry_min_depth_m"], 1.2, places=5)
            self.assertAlmostEqual(m["files"]["bathymetry_max_depth_m"], 1.2, places=5)
            self.assertTrue(any("hoy_bathy_" in Path(p).name for p in opened_paths))
            self.assertFalse(any(Path(p) == bathy_p for p in opened_paths))
            self.assertEqual(set(tmp_dir.glob("hoy_bathy_*.exr")) - before_snaps, set())

            # Mismatched hash against swapped bathy_p is rejected and leaves no temp snapshot.
            with self.assertRaises(ConfigValidationError):
                RelightSession(tdir / "snap_bake", tdir / "mismatch_out", bathymetry_path=bathy_p)
            self.assertEqual(set(tmp_dir.glob("hoy_bathy_*.exr")) - before_snaps, set())

            # Restore original file and verify in-flight fstat change raises ExrIOError with cleanup.
            bathy_p.write_bytes(orig_bytes)
            real_fstat = os.fstat
            fstat_calls = [0]

            def _unstable_fstat(fd: int) -> os.stat_result:
                res = real_fstat(fd)
                fstat_calls[0] += 1
                if fstat_calls[0] >= 2:
                    return os.stat_result((
                        res.st_mode, res.st_ino, res.st_dev, res.st_nlink, res.st_uid, res.st_gid,
                        res.st_size, res.st_atime, res.st_mtime + 5.0, res.st_ctime,
                    ))
                return res

            with mock.patch("hoy_water_caustics.exr_io.os.fstat", side_effect=_unstable_fstat):
                with self.assertRaises(ExrIOError):
                    BakeSession(cfg, tdir / "unstable_out", bathymetry_path=bathy_p)
            self.assertEqual(set(tmp_dir.glob("hoy_bathy_*.exr")) - before_snaps, set())

    def test_relight_manifest_validation_constant_count_and_tamper_detection(self) -> None:
        from hoy_water_caustics._manifest import read_and_validate_manifest_file as real_read_manifest

        cfg_1 = SimulationConfig(
            resolution=16, num_frames=1, warmup_frames=0, rays_per_cell_axis=1, dispersion=False,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
            rain=EmitterRainConfig(enabled=False),
        )
        cfg_5 = replace(cfg_1, num_frames=5)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src_1 = tdir / "src_1"
            src_5 = tdir / "src_5"
            bake_sequence_to_dir(cfg_1, src_1)
            bake_sequence_to_dir(cfg_5, src_5)

            counts: dict[str, int] = {"one": 0, "five": 0}
            for key, sdir in (("one", src_1), ("five", src_5)):
                def _counter(p: Path, _k: str = key) -> dict[str, object]:
                    counts[_k] += 1
                    return real_read_manifest(p)

                with mock.patch("hoy_water_caustics.exr_io.read_and_validate_manifest_file", side_effect=_counter):
                    relight_sequence_from_dir(sdir, tdir / f"rel_{key}")
            self.assertEqual(counts["one"], counts["five"])
            self.assertEqual(counts["five"], 5)

            # Tampering manifest.json between frame 1 and frame 2 triggers full revalidation and fails.
            tampered_src = tdir / "src_tamper"
            shutil.copytree(src_5, tampered_src)
            sess = RelightSession(tampered_src, tdir / "tamper_rel")
            tampered = False
            with self.assertRaises(OutputDirectoryUnsafeError):
                while sess.step_unit():
                    if not tampered and sess.state == "READ" and sess._frame_offset == 1:
                        mp = tampered_src / "manifest.json"
                        data = json.loads(mp.read_text(encoding="utf-8"))
                        data["generation_id"] = "0" * 32
                        mp.write_text(json.dumps(data), encoding="utf-8")
                        tampered = True


class TestRound3CoreRegressions(unittest.TestCase):
    def test_relight_rejects_same_generation_manifest_edit_mid_run(self) -> None:
        cfg = SimulationConfig(
            resolution=16,
            num_frames=3,
            warmup_frames=0,
            rays_per_cell_axis=1,
            dispersion=False,
            depth_m=1.4,
            ior=1.333,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
            rain=EmitterRainConfig(enabled=False),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src = tdir / "src"
            bake_sequence_to_dir(cfg, src)

            bathy_p = tdir / "bathy.exr"
            write_exr(bathy_p, np.full((16, 16), 1.2, dtype=np.float32))
            src_b = tdir / "src_b"
            m_b = bake_sequence_to_dir(cfg, src_b, bathymetry_path=bathy_p)
            orig_bathy_sha = str(m_b["files"]["bathymetry_sha256"])
            flipped_sha = ("0" if orig_bathy_sha[0] != "0" else "1") + orig_bathy_sha[1:]

            def _edit_depth(data: dict[str, object]) -> None:
                cfg_d = data["config"]
                assert isinstance(cfg_d, dict)
                cfg_d["depth_m"] = 2.0

            def _edit_ior(data: dict[str, object]) -> None:
                cfg_d = data["config"]
                assert isinstance(cfg_d, dict)
                cfg_d["ior"] = 1.5

            def _edit_bathy_sha(data: dict[str, object]) -> None:
                files_d = data["files"]
                assert isinstance(files_d, dict)
                files_d["bathymetry_sha256"] = flipped_sha

            def _edit_depth_int_type(data: dict[str, object]) -> None:
                cfg_d = data["config"]
                assert isinstance(cfg_d, dict)
                cfg_d["depth_m"] = 2

            # Case 1-2: planar source edits to depth_m and ior with unchanged generation_id
            # Case 3: bathymetry source edit to files.bathymetry_sha256 with unchanged generation_id
            # Case 4: type change (float 2.0 -> int 2) with unchanged generation_id
            src_int = tdir / "src_int"
            bake_sequence_to_dir(replace(cfg, depth_m=2.0), src_int)
            cases = [
                ("depth_m", src, None, _edit_depth),
                ("ior", src, None, _edit_ior),
                ("bathymetry_sha256", src_b, bathy_p, _edit_bathy_sha),
                ("depth_m_type", src_int, None, _edit_depth_int_type),
            ]
            for label, base_dir, bathy, mutator in cases:
                tamper_dir = tdir / f"tamper_{label}"
                shutil.copytree(base_dir, tamper_dir)
                out_dir = tdir / f"out_{label}"
                mp = tamper_dir / "manifest.json"
                orig_gen = json.loads(mp.read_text(encoding="utf-8"))["generation_id"]
                sess = RelightSession(tamper_dir, out_dir, bathymetry_path=bathy)
                tampered = False
                with self.assertRaises(OutputDirectoryUnsafeError, msg=label):
                    while sess.step_unit():
                        if not tampered and sess.state == "READ" and sess._frame_offset == 1:
                            data = json.loads(mp.read_text(encoding="utf-8"))
                            mutator(data)
                            self.assertEqual(data["generation_id"], orig_gen)
                            mp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                            tampered = True
                self.assertTrue(tampered, label)
                self.assertFalse(out_dir.exists(), label)

            # Also verify FINALIZE catches a same-generation edit even if the READ lstat fast path is skipped.
            tamper_fin = tdir / "tamper_finalize"
            shutil.copytree(src, tamper_fin)
            out_fin = tdir / "out_finalize"
            mp_fin = tamper_fin / "manifest.json"
            sess_fin = RelightSession(tamper_fin, out_fin)
            tampered_fin = False
            with self.assertRaises(OutputDirectoryUnsafeError):
                while sess_fin.step_unit():
                    if not tampered_fin and sess_fin.state == "FINALIZE":
                        data = json.loads(mp_fin.read_text(encoding="utf-8"))
                        _edit_ior(data)
                        mp_fin.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                        tampered_fin = True
            self.assertTrue(tampered_fin)
            self.assertFalse(out_fin.exists())

    def test_relight_in_place_rejects_same_generation_manifest_edit_before_commit(self) -> None:
        from hoy_water_caustics._recovery import read_exr_generation_id

        cfg = SimulationConfig(
            resolution=16,
            num_frames=2,
            warmup_frames=0,
            rays_per_cell_axis=1,
            dispersion=False,
            depth_m=1.4,
            ior=1.333,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
            rain=EmitterRainConfig(enabled=False),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src = tdir / "src"
            m_src = bake_sequence_to_dir(cfg, src)
            orig_gen = str(m_src["generation_id"])

            for field_name, new_value in (("depth_m", 2.0), ("ior", 1.5)):
                live_dir = tdir / f"in_place_{field_name}"
                shutil.copytree(src, live_dir)
                mp = live_dir / "manifest.json"
                caustics_p = live_dir / "caustics_0001.exr"
                orig_caustics_bytes = caustics_p.read_bytes()

                sess = RelightSession(
                    live_dir,
                    live_dir,
                    overwrite=True,
                    allow_in_place=True,
                )
                tampered = False
                tampered_bytes = b""
                with self.assertRaises(OutputDirectoryUnsafeError, msg=field_name):
                    while sess.step_unit():
                        if not tampered and sess.state == "COMMIT":
                            data = json.loads(mp.read_text(encoding="utf-8"))
                            data["config"][field_name] = new_value
                            self.assertEqual(data["generation_id"], orig_gen)
                            tampered_text = json.dumps(data, indent=2) + "\n"
                            mp.write_text(tampered_text, encoding="utf-8")
                            tampered_bytes = mp.read_bytes()
                            tampered = True

                self.assertTrue(tampered, field_name)
                self.assertEqual(sess.state, "FAILED", field_name)
                # Live source directory must NOT have been overwritten by the staged relight.
                self.assertEqual(mp.read_bytes(), tampered_bytes, field_name)
                self.assertEqual(caustics_p.read_bytes(), orig_caustics_bytes, field_name)
                self.assertEqual(read_exr_generation_id(caustics_p), orig_gen, field_name)
                # Uncommitted stage/journal siblings should be cleaned up.
                leftover = [
                    p.name for p in tdir.iterdir()
                    if p.name.startswith(f".{live_dir.name}.") and not p.name.endswith(".lock")
                ]
                self.assertEqual(leftover, [], f"{field_name} left siblings: {leftover}")

    def test_relight_in_place_rejects_same_generation_edit_during_staged_exr_scan(self) -> None:
        from hoy_water_caustics._recovery import read_exr_generation_id as real_read_exr_gen

        cfg = SimulationConfig(
            resolution=16,
            num_frames=2,
            warmup_frames=0,
            rays_per_cell_axis=1,
            dispersion=False,
            depth_m=1.4,
            ior=1.333,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
            rain=EmitterRainConfig(enabled=False),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src = tdir / "src"
            m_src = bake_sequence_to_dir(cfg, src)
            orig_gen = str(m_src["generation_id"])

            live_dir = tdir / "in_place_mid_scan"
            shutil.copytree(src, live_dir)
            mp = live_dir / "manifest.json"
            caustics_p = live_dir / "caustics_0001.exr"
            orig_caustics_bytes = caustics_p.read_bytes()

            sess = RelightSession(
                live_dir,
                live_dir,
                overwrite=True,
                allow_in_place=True,
            )
            while sess.step_unit():
                if sess.state == "COMMIT":
                    break
            self.assertEqual(sess.state, "COMMIT")

            injected: dict[str, object] = {"done": False, "bytes": b"", "scanned_path": ""}

            def _inject_during_staged_scan(exr_path: Path) -> str | None:
                res = real_read_exr_gen(exr_path)
                if not injected["done"] and ".stage." in exr_path.parent.name:
                    data = json.loads(mp.read_text(encoding="utf-8"))
                    data["config"]["ior"] = 1.5
                    self.assertEqual(data["generation_id"], orig_gen)
                    tampered_text = json.dumps(data, indent=2) + "\n"
                    mp.write_text(tampered_text, encoding="utf-8")
                    injected["bytes"] = mp.read_bytes()
                    injected["scanned_path"] = str(exr_path)
                    injected["done"] = True
                return res

            with mock.patch(
                "hoy_water_caustics.output_tx.read_exr_generation_id",
                side_effect=_inject_during_staged_scan,
            ):
                with self.assertRaises(OutputDirectoryUnsafeError):
                    sess.step_unit()

            self.assertTrue(injected["done"])
            self.assertIn(".stage.", str(injected["scanned_path"]))
            self.assertEqual(sess.state, "FAILED")
            # Live source directory must remain intact (no swap or overwrite).
            self.assertEqual(mp.read_bytes(), injected["bytes"])
            self.assertEqual(caustics_p.read_bytes(), orig_caustics_bytes)
            self.assertEqual(real_read_exr_gen(caustics_p), orig_gen)
            # No leftover stage/backup/trash/journal sibling artifacts (lock file allowed).
            leftover = [
                p.name for p in tdir.iterdir()
                if p.name.startswith(f".{live_dir.name}.") and not p.name.endswith(".lock")
            ]
            self.assertEqual(leftover, [], f"leftover siblings: {leftover}")


if __name__ == "__main__":
    unittest.main()
