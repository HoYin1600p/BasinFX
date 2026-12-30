"""Unit and CLI tests for breaking-wave crest foam, shoreline foam, and splash masks."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

import numpy as np

from hoy_water_caustics import (
    ConfigValidationError,
    EmitterJetConfig,
    EmitterRainConfig,
    FoamAccumulator,
    FoamConfig,
    InitialSpectrumConfig,
    SimulationConfig,
    SolverNumericalError,
    cli,
    compute_foam_sequence,
    config_from_dict,
    config_to_dict,
    get_preset,
)
from hoy_water_caustics._manifest import (
    FOAM_PATTERN,
    derive_canonical_sequence_files,
    read_and_validate_manifest_file,
    validate_existing_manifest,
)
from hoy_water_caustics.exr_io import (
    BakeSession,
    read_exr,
)


def _grid_xy(resolution: int, domain_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    dx = domain_size_m / float(resolution)
    xs = -0.5 * domain_size_m + (np.arange(resolution, dtype=np.float64) + 0.5) * dx
    ys = 0.5 * domain_size_m - (np.arange(resolution, dtype=np.float64) + 0.5) * dx
    return np.meshgrid(xs, ys)


class TestFoam(unittest.TestCase):
    def test_crest_and_splash_thresholds_and_bounds(self) -> None:
        res = 64
        domain_l = 4.0
        xx, yy = _grid_xy(res, domain_l)
        cfg = SimulationConfig(
            resolution=res,
            num_frames=3,
            mode="periodic",
            domain_size_m=domain_l,
            depth_m=1.4,
            foam=FoamConfig(
                enabled=True,
                steepness_threshold=0.22,
                curvature_threshold=1.5,
                decay_per_s=1.4,
                shore_depth_m=0.18,
                splash_threshold=0.40,
                advect_strength=0.25,
            ),
        )

        # Gentle calm wave produces zero splash and near-zero crest foam.
        calm_h = (0.002 * np.sin(2.0 * math.pi * xx / domain_l)).astype(np.float32)
        calm_res = compute_foam_sequence([calm_h, calm_h, calm_h], cfg)
        for r_f in calm_res:
            self.assertEqual(r_f.foam_rgb.shape, (res, res, 3))
            self.assertTrue(bool(np.all(np.isfinite(r_f.foam_rgb))))
            self.assertGreaterEqual(float(np.min(r_f.foam_rgb)), 0.0)
            self.assertLessEqual(float(np.max(r_f.foam_rgb)), 1.0)
            self.assertEqual(r_f.splash_max, 0.0)
            self.assertLess(r_f.crest_max, 1e-4)

        # Steep energetic moving crest produces strong crest foam and splash emission.
        r2_0 = (xx - 0.0) ** 2 + (yy - 0.0) ** 2
        r2_1 = (xx - 0.12) ** 2 + (yy - 0.0) ** 2
        crest_0 = (0.12 * np.exp(-r2_0 / (0.20 ** 2))).astype(np.float32)
        crest_1 = (0.15 * np.exp(-r2_1 / (0.20 ** 2))).astype(np.float32)
        crest_2 = (0.18 * np.exp(-((xx - 0.24) ** 2 + yy ** 2) / (0.20 ** 2))).astype(np.float32)
        energetic = compute_foam_sequence([crest_0, crest_1, crest_2], cfg)
        last = energetic[-1]
        self.assertTrue(bool(np.all(np.isfinite(last.foam_rgb))))
        self.assertGreaterEqual(float(np.min(last.foam_rgb)), 0.0)
        self.assertLessEqual(float(np.max(last.foam_rgb)), 1.0)
        self.assertGreater(last.crest_max, 0.3)
        self.assertGreater(last.splash_max, 0.2)

    def test_shoreline_bathymetry_and_bounded_wall_foam(self) -> None:
        res = 64
        domain_l = 4.0
        xx, _yy = _grid_xy(res, domain_l)
        # Dry bank on left (bathy == 0), shallow slope in middle, deep water on right.
        bathy = np.clip((xx + 1.0) * 0.5, 0.0, 1.5).astype(np.float32)
        ripple = (0.025 * np.sin(6.0 * math.pi * xx / domain_l)).astype(np.float32)

        cfg_bathy = SimulationConfig(
            resolution=res,
            num_frames=2,
            mode="bounded",
            domain_size_m=domain_l,
            depth_m=1.4,
            foam=FoamConfig(enabled=True, shore_depth_m=0.35, steepness_threshold=0.12),
        )
        res_list = compute_foam_sequence([ripple, -ripple], cfg_bathy, bathymetry_m=bathy)
        shore = res_list[-1].foam_rgb[:, :, 1]
        dry_mask = bathy <= 1e-4
        shallow_mask = (bathy > 0.02) & (bathy < 0.20)
        self.assertTrue(bool(np.any(dry_mask)))
        self.assertTrue(bool(np.any(shallow_mask)))
        self.assertEqual(float(np.max(shore[dry_mask])), 0.0)
        self.assertGreater(float(np.mean(shore[shallow_mask])), 0.1)

        # Bounded flat pool walls emit rim foam under wave agitation.
        cfg_wall = SimulationConfig(
            resolution=res,
            num_frames=2,
            mode="bounded",
            domain_size_m=domain_l,
            depth_m=1.4,
            foam=FoamConfig(enabled=True, shore_depth_m=0.30, steepness_threshold=0.12),
        )
        wall_res = compute_foam_sequence([ripple, -ripple], cfg_wall)
        wall_shore = wall_res[-1].foam_rgb[:, :, 1]
        self.assertGreater(float(np.mean(wall_shore[:, 0])), 0.1)
        self.assertGreater(float(np.mean(wall_shore[:, -1])), 0.1)
        self.assertEqual(float(np.mean(wall_shore[16:-16, 16:-16])), 0.0)

    def test_loop_continuity_and_periodic_seam(self) -> None:
        # 1) Ambient-only periodic loop
        cfg_amb = SimulationConfig(
            resolution=32,
            num_frames=12,
            fps=24.0,
            mode="periodic",
            loop=True,
            warmup_frames=0,
            rays_per_cell_axis=1,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=6, amplitude_m=0.05),
            rain=EmitterRainConfig(enabled=False),
            foam=FoamConfig(
                enabled=True,
                steepness_threshold=0.05,
                curvature_threshold=0.5,
                decay_per_s=2.0,
                splash_threshold=0.2,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            amb_dir = Path(tmp) / "amb_foam"
            manifest = BakeSession(cfg_amb, amb_dir).run_all()
            f0, _ = read_exr(amb_dir / (FOAM_PATTERN % 1))
            f1, _ = read_exr(amb_dir / (FOAM_PATTERN % 2))
            f_last, _ = read_exr(amb_dir / (FOAM_PATTERN % 12))
            self.assertTrue(manifest["files"]["foam_used"])
            self.assertEqual(manifest["conventions"]["foam_channels"], ["R", "G", "B"])

            # Check periodic border seam continuity on crest foam channel R.
            wrap_r = float(np.max(np.abs(f0[:, 0, 0] - f0[:, -1, 0])))
            step_r = float(np.max(np.abs(f0[:, 0, 0] - f0[:, 1, 0])))
            self.assertLess(wrap_r, max(1e-4, 2.5 * step_r + 0.05))

            # Check temporal wrap jump is bounded by interior frame-to-frame motion.
            seam_rms = float(np.sqrt(np.mean((f0[..., 0] - f_last[..., 0]) ** 2)))
            interior_rms = float(np.sqrt(np.mean((f1[..., 0] - f0[..., 0]) ** 2)))
            self.assertLess(seam_rms, max(0.05, 3.0 * interior_rms))

            # 2) Forced jet loop (hooks ALIGN cycle via align_frame_cb)
            cfg_jet = SimulationConfig(
                resolution=32,
                num_frames=8,
                fps=24.0,
                mode="bounded",
                loop=True,
                warmup_frames=6,
                rays_per_cell_axis=1,
                initial_spectrum=InitialSpectrumConfig(enabled=False),
                rain=EmitterRainConfig(enabled=False),
                jet=EmitterJetConfig(enabled=True, amplitude_m=1.2, freq_hz=3.0, radius_m=0.25),
                foam=FoamConfig(
                    enabled=True,
                    steepness_threshold=0.05,
                    curvature_threshold=0.4,
                    decay_per_s=2.0,
                    splash_threshold=0.2,
                ),
            )
            jet_dir = Path(tmp) / "jet_foam"
            manifest_j = BakeSession(cfg_jet, jet_dir).run_all()
            self.assertTrue(manifest_j["files"]["foam_used"])
            self.assertIn("foam_crest_max", manifest_j["stats"]["frames"][0])
            jf0, _ = read_exr(jet_dir / (FOAM_PATTERN % 1))
            jf_last, _ = read_exr(jet_dir / (FOAM_PATTERN % 8))
            self.assertTrue(bool(np.all(np.isfinite(jf0))))
            self.assertTrue(bool(np.all(np.isfinite(jf_last))))
            self.assertGreaterEqual(float(np.min(jf0)), 0.0)
            self.assertLessEqual(float(np.max(jf0)), 1.0)

    def test_cli_foam_manifest_overwrite_and_validation(self) -> None:
        # Config round-trip and validation rejections.
        cfg = SimulationConfig(resolution=32, num_frames=2, foam=FoamConfig(enabled=True))
        rt = config_from_dict(config_to_dict(cfg))
        self.assertEqual(rt.foam, cfg.foam)

        bad_dict = config_to_dict(cfg)
        bad_dict["foam"]["decay_per_s"] = 0.0
        with self.assertRaises(ConfigValidationError):
            config_from_dict(bad_dict)

        bad_dict2 = config_to_dict(cfg)
        bad_dict2["foam"]["extra_field"] = 1.0
        with self.assertRaises(ConfigValidationError):
            config_from_dict(bad_dict2)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cli_foam"
            rc = cli.main(
                [
                    "bake",
                    "--out",
                    str(out_dir),
                    "--mode",
                    "bounded",
                    "--resolution",
                    "32",
                    "--num-frames",
                    "2",
                    "--warmup-frames",
                    "0",
                    "--rays-per-cell",
                    "1",
                    "--foam",
                    "--foam-steepness",
                    "0.08",
                    "--foam-curvature",
                    "0.6",
                    "--foam-decay",
                    "1.2",
                    "--foam-shore-depth",
                    "0.2",
                    "--foam-splash-threshold",
                    "0.15",
                    "--foam-advect",
                    "0.3",
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)

            manifest_p = out_dir / "manifest.json"
            manifest = read_and_validate_manifest_file(manifest_p)
            self.assertTrue(manifest["files"]["foam_used"])
            self.assertEqual(manifest["files"]["foam_pattern"], FOAM_PATTERN)

            foam_1 = out_dir / (FOAM_PATTERN % 1)
            self.assertTrue(foam_1.is_file())
            arr, meta = read_exr(foam_1)
            self.assertEqual(arr.shape, (32, 32, 3))
            self.assertEqual(meta.get("hoy:generation_id"), manifest["generation_id"])
            self.assertEqual(meta.get("hoy:channel_kind"), "foam")

            gen_id, expected = validate_existing_manifest(manifest_p)
            self.assertEqual(gen_id, manifest["generation_id"])
            self.assertEqual(expected, derive_canonical_sequence_files(1, 2, include_foam=True))

            # Overwrite with foam enabled again succeeds.
            rc2 = cli.main(
                [
                    "bake",
                    "--out",
                    str(out_dir),
                    "--overwrite",
                    "--mode",
                    "bounded",
                    "--resolution",
                    "32",
                    "--num-frames",
                    "2",
                    "--warmup-frames",
                    "0",
                    "--rays-per-cell",
                    "1",
                    "--foam",
                    "--quiet",
                ]
            )
            self.assertEqual(rc2, 0)
            m2 = read_and_validate_manifest_file(manifest_p)
            self.assertNotEqual(m2["generation_id"], manifest["generation_id"])
            self.assertTrue(m2["files"]["foam_used"])

            # Overwrite with --no-foam removes foam EXRs cleanly.
            rc3 = cli.main(
                [
                    "bake",
                    "--out",
                    str(out_dir),
                    "--overwrite",
                    "--mode",
                    "bounded",
                    "--resolution",
                    "32",
                    "--num-frames",
                    "2",
                    "--warmup-frames",
                    "0",
                    "--rays-per-cell",
                    "1",
                    "--no-foam",
                    "--quiet",
                ]
            )
            self.assertEqual(rc3, 0)
            m3 = read_and_validate_manifest_file(manifest_p)
            self.assertFalse(m3["files"]["foam_used"])
            self.assertIsNone(m3["files"]["foam_pattern"])
            self.assertFalse(foam_1.exists())

    def test_fps_invariance_and_calm_pool_calibration(self) -> None:
        # Energetic wave run over identical 0.5 s duration at 24 fps vs 60 fps agrees closely.
        res = 48
        domain_l = 4.0
        xx, yy = _grid_xy(res, domain_l)
        r2 = xx ** 2 + yy ** 2
        dur = 0.5

        means = []
        for fps in (24.0, 60.0):
            nf = int(round(dur * fps))
            cfg = SimulationConfig(
                resolution=res,
                num_frames=nf,
                fps=fps,
                mode="periodic",
                domain_size_m=domain_l,
                foam=FoamConfig(enabled=True, steepness_threshold=0.20, curvature_threshold=4.0, decay_per_s=1.4),
            )
            acc = FoamAccumulator(cfg)
            last_mean = 0.0
            for k in range(nf):
                t = (k + 1) / fps
                amp = 0.14 * (0.5 + 0.5 * math.sin(2.0 * math.pi * 2.0 * t))
                h = (amp * np.exp(-r2 / (0.25 ** 2))).astype(np.float32)
                last_mean = float(np.mean(acc.step_frame(h).foam_rgb[..., 0]))
            means.append(last_mean)
        self.assertGreater(means[0], 0.005)
        rel_diff = abs(means[0] - means[1]) / max(means[0], means[1], 1e-6)
        self.assertLess(rel_diff, 0.15, f"24 vs 60 fps crest foam diverged: {means} (rel={rel_diff:.3f})")

        # calm_pool preset stays nearly clear when foam enabled; energetic presets emit crest & splash.
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            calm_base = get_preset("calm_pool").config
            calm_cfg = SimulationConfig(
                resolution=64,
                num_frames=12,
                fps=24.0,
                mode=calm_base.mode,
                domain_size_m=calm_base.domain_size_m,
                depth_m=calm_base.depth_m,
                wave_speed_m_s=calm_base.wave_speed_m_s,
                damping_per_s=calm_base.damping_per_s,
                rays_per_cell_axis=1,
                initial_spectrum=calm_base.initial_spectrum,
                rain=calm_base.rain,
                foam=FoamConfig(
                    enabled=True,
                    steepness_threshold=calm_base.foam.steepness_threshold,
                    curvature_threshold=calm_base.foam.curvature_threshold,
                    decay_per_s=calm_base.foam.decay_per_s,
                    shore_depth_m=calm_base.foam.shore_depth_m,
                    splash_threshold=calm_base.foam.splash_threshold,
                    advect_strength=calm_base.foam.advect_strength,
                ),
            )
            m_calm = BakeSession(calm_cfg, tdir / "calm_foam").run_all()
            calm_crest_vals = [
                float(np.mean(read_exr(tdir / "calm_foam" / (m_calm["files"]["foam_pattern"] % f["frame"]))[0][..., 0]))
                for f in m_calm["stats"]["frames"]
            ]
            mean_crest_r = sum(calm_crest_vals) / len(calm_crest_vals)
            max_splash = max(f["foam_splash_max"] for f in m_calm["stats"]["frames"])
            self.assertLess(mean_crest_r, 0.05, f"calm_pool got overly foamy: mean_crest_r={mean_crest_r}")
            self.assertLess(max_splash, 0.05, f"calm_pool emitted splash: max={max_splash}")

            for p_name in ("hot_tub", "fountain_plunge"):
                pb = get_preset(p_name).config
                p_cfg = SimulationConfig(
                    resolution=96,
                    num_frames=24,
                    fps=24.0,
                    mode=pb.mode,
                    domain_size_m=pb.domain_size_m,
                    depth_m=pb.depth_m,
                    wave_speed_m_s=pb.wave_speed_m_s,
                    damping_per_s=pb.damping_per_s,
                    warmup_frames=24,
                    rays_per_cell_axis=1,
                    initial_spectrum=pb.initial_spectrum,
                    rain=pb.rain,
                    jet=pb.jet,
                    wake=pb.wake,
                    foam=FoamConfig(
                        enabled=True,
                        steepness_threshold=pb.foam.steepness_threshold,
                        curvature_threshold=pb.foam.curvature_threshold,
                        decay_per_s=pb.foam.decay_per_s,
                        shore_depth_m=pb.foam.shore_depth_m,
                        splash_threshold=pb.foam.splash_threshold,
                        advect_strength=pb.foam.advect_strength,
                    ),
                )
                mp = BakeSession(p_cfg, tdir / f"{p_name}_foam").run_all()
                p_crest = max(f["foam_crest_max"] for f in mp["stats"]["frames"])
                p_splash = max(f["foam_splash_max"] for f in mp["stats"]["frames"])
                self.assertGreater(p_crest, 0.25, f"{p_name} crest too low: {p_crest}")
                self.assertGreater(p_splash, 0.25, f"{p_name} splash too low: {p_splash}")
                if p_name == "hot_tub":
                    ht_mean_r = sum(
                        float(np.mean(read_exr(tdir / f"{p_name}_foam" / (mp["files"]["foam_pattern"] % f["frame"]))[0][..., 0]))
                        for f in mp["stats"]["frames"]
                    ) / len(mp["stats"]["frames"])
                    self.assertLess(ht_mean_r, 0.45, f"hot_tub crest foam over-saturated: mean_r={ht_mean_r}")

    def test_nan_rejection_resumable_warmup_non_loop_and_slow_decay_warning(self) -> None:
        # 1) NaN input raises SolverNumericalError without contaminating state.
        cfg_nan = SimulationConfig(resolution=32, num_frames=2, foam=FoamConfig(enabled=True))
        acc = FoamAccumulator(cfg_nan)
        clean = np.zeros((32, 32), dtype=np.float32)
        acc.step_frame(clean)
        bad = clean.copy()
        bad[5, 5] = float("nan")
        with self.assertRaises(SolverNumericalError):
            acc.step_frame(bad)
        after = acc.step_frame(clean)
        self.assertTrue(bool(np.all(np.isfinite(after.foam_rgb))))
        self.assertEqual(float(np.max(after.foam_rgb)), 0.0)

        # Zero-median stationary interior followed by a crest still triggers seam warning.
        res_s = 32
        xx_s, yy_s = _grid_xy(res_s, 4.0)
        spike = (0.35 * np.exp(-(xx_s ** 2 + yy_s ** 2) / (0.20 ** 2))).astype(np.float32)
        cfg_zm = SimulationConfig(
            resolution=res_s,
            num_frames=10,
            loop=True,
            foam=FoamConfig(enabled=True, steepness_threshold=0.10, curvature_threshold=2.0),
        )
        acc_zm = FoamAccumulator(cfg_zm)
        for _ in range(9):
            acc_zm.step_frame(np.zeros((res_s, res_s), dtype=np.float32))
        acc_zm.step_frame(spike)
        zm_diag = acc_zm.build_loop_diagnostics()
        self.assertIsNotNone(zm_diag["warning"])

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 2) Resumable FOAM_WARMUP executes at least one batch before cancelling cleanly.
            cfg_warm = SimulationConfig(
                resolution=256,
                num_frames=12,
                mode="periodic",
                loop=True,
                rays_per_cell_axis=1,
                initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=4, amplitude_m=0.05),
                rain=EmitterRainConfig(enabled=False),
                foam=FoamConfig(enabled=True, decay_per_s=0.3),
            )
            sess = BakeSession(cfg_warm, tdir / "warm_cancel")
            seen_states: set[str] = set()
            cancelled = False
            warm_ticks = 0
            cancel_step = 0
            cancel_total = 0
            while sess.step_unit():
                seen_states.add(sess.state)
                if sess.state == "FOAM_WARMUP":
                    warm_ticks += 1
                    if sess._foam is not None and 0 < sess._foam._warm_step < sess._foam._warm_total:
                        cancel_step = int(sess._foam._warm_step)
                        cancel_total = int(sess._foam._warm_total)
                        sess.request_cancel()
                        cancelled = True
            self.assertIn("FOAM_WARMUP", seen_states)
            self.assertGreaterEqual(warm_ticks, 1)
            self.assertTrue(cancelled, "Expected cancellation mid-FOAM_WARMUP after at least one batch")
            self.assertGreater(cancel_step, 0)
            self.assertLess(cancel_step, cancel_total)
            self.assertEqual(sess.state, "CANCELLED")
            self.assertFalse((tdir / "warm_cancel").exists())

            # 2b) Short 1-frame non-loop ambient warmup is NOT capped at 4*num_frames.
            cfg_1f = SimulationConfig(
                resolution=32,
                num_frames=1,
                mode="periodic",
                loop=False,
                rays_per_cell_axis=1,
                initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=4, amplitude_m=0.05),
                rain=EmitterRainConfig(enabled=False),
                foam=FoamConfig(enabled=True, decay_per_s=0.5),
            )
            acc_1f = FoamAccumulator(cfg_1f)
            warm_1f = acc_1f.prepare_ambient_warmup(None, np.zeros((32, 32)), np.zeros((32, 32)), loop=False)
            self.assertGreaterEqual(warm_1f, 8, f"1-frame non-loop warmup was capped too short: {warm_1f}")

            # 2c) Direct FoamAccumulator validates surface_height RAM budget even when stepping is provided.
            cfg_base = SimulationConfig(resolution=32, num_frames=1, mode="bounded", warmup_frames=0)
            est_no_surf = cfg_base.estimate_resources(uses_surface_height=False)
            cfg_disk_tight = SimulationConfig(
                resolution=32,
                num_frames=1,
                mode="bounded",
                warmup_frames=0,
                max_disk_bytes=est_no_surf.estimated_disk_bytes,
            )
            with self.assertRaises(ConfigValidationError):
                FoamAccumulator(cfg_disk_tight, cfg_disk_tight.validate(), surface_height_m=np.zeros((32, 32), dtype=np.float32))

            # 3) Ambient-only non-loop bake warms up foam during FOAM_WARMUP ending at t=0.
            cfg_amb_nl = SimulationConfig(
                resolution=32,
                num_frames=6,
                mode="periodic",
                loop=False,
                rays_per_cell_axis=1,
                initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=6, amplitude_m=0.08),
                rain=EmitterRainConfig(enabled=False),
                foam=FoamConfig(enabled=True, steepness_threshold=0.08, curvature_threshold=2.0),
            )
            sess_anl = BakeSession(cfg_amb_nl, tdir / "amb_non_loop")
            saw_fw = False
            while sess_anl.step_unit():
                if sess_anl.state == "FOAM_WARMUP":
                    saw_fw = True
            self.assertTrue(saw_fw)
            self.assertGreater(sess_anl.result_manifest["stats"]["frames"][0]["foam_crest_max"], 0.05)

            # 4) Non-loop forced bake warms up foam during WARMUP with exact t=0 final ambient frame.
            from hoy_water_caustics.solver import IncrementalWaveSimulator
            seen_fields: list[np.ndarray] = []
            cfg_nl = SimulationConfig(
                resolution=32,
                num_frames=4,
                mode="bounded",
                loop=False,
                warmup_frames=4,
                rays_per_cell_axis=1,
                initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=4, amplitude_m=0.05),
                rain=EmitterRainConfig(enabled=False),
                jet=EmitterJetConfig(enabled=True, amplitude_m=8.0, freq_hz=2.0, radius_m=0.3),
                foam=FoamConfig(
                    enabled=True,
                    steepness_threshold=0.02,
                    curvature_threshold=0.2,
                    decay_per_s=1.0,
                ),
            )
            # Check final warmup ambient matches t=0.0 exactly (and clearly differs from t=dt).
            sim_chk = IncrementalWaveSimulator(cfg_nl, warmup_frame_cb=lambda h: seen_fields.append(h.copy()))
            while sim_chk.phase == "WARMUP":
                sim_chk.step_unit()
            self.assertEqual(len(seen_fields), 4)
            amb_t0 = np.empty((32, 32), dtype=np.float64)
            amb_dt = np.empty((32, 32), dtype=np.float64)
            sim_chk._schedule.evaluate_ambient(0.0, sim_chk._x_grid, sim_chk._y_grid, out=amb_t0)
            sim_chk._schedule.evaluate_ambient(1.0 / cfg_nl.fps, sim_chk._x_grid, sim_chk._y_grid, out=amb_dt)
            forced_end = sim_chk._solver_c1.height_m
            err_t0 = float(np.sqrt(np.mean((seen_fields[-1] - (amb_t0 + forced_end)) ** 2)))
            err_dt = float(np.sqrt(np.mean((seen_fields[-1] - (amb_dt + forced_end)) ** 2)))
            self.assertLess(err_t0, 1e-6, f"Final warmup ambient did not match t=0.0: rms={err_t0}")
            self.assertGreater(err_dt, 1e-4, "Final warmup ambient unexpectedly matched t=dt")
            m_nl = BakeSession(cfg_nl, tdir / "non_loop_warm").run_all()
            self.assertGreater(m_nl["stats"]["frames"][0]["foam_crest_max"], 0.01)

            # 5) Unconditional slow-decay seam warning using hot_tub @ 96^2, 24 frames, decay=0.15.
            hb = get_preset("hot_tub").config
            cfg_slow = SimulationConfig(
                resolution=96,
                num_frames=24,
                fps=24.0,
                mode=hb.mode,
                domain_size_m=hb.domain_size_m,
                depth_m=hb.depth_m,
                wave_speed_m_s=hb.wave_speed_m_s,
                damping_per_s=hb.damping_per_s,
                warmup_frames=24,
                loop=True,
                rays_per_cell_axis=1,
                initial_spectrum=hb.initial_spectrum,
                rain=hb.rain,
                jet=hb.jet,
                foam=FoamConfig(
                    enabled=True,
                    steepness_threshold=hb.foam.steepness_threshold,
                    curvature_threshold=hb.foam.curvature_threshold,
                    decay_per_s=0.15,
                    shore_depth_m=hb.foam.shore_depth_m,
                    splash_threshold=hb.foam.splash_threshold,
                ),
            )
            sess_slow = BakeSession(cfg_slow, tdir / "slow_decay")
            m_slow = sess_slow.run_all()
            fld = m_slow["stats"]["foam_loop_diagnostics"]
            self.assertIsNotNone(fld["warning"], f"Expected unconditional slow-decay warning, got {fld}")
            self.assertTrue(any("seam jump" in w.lower() for w in sess_slow.warnings))


if __name__ == "__main__":
    unittest.main()
