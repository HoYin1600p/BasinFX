"""Unit tests for hoy_water_caustics.config, emitters, and solver."""

from __future__ import annotations

import math
import sys
import tracemalloc
import unittest

import numpy as np

sys.dont_write_bytecode = True

from hoy_water_caustics.config import (
    ConfigValidationError,
    EmitterJetConfig,
    EmitterRainConfig,
    EmitterWakeConfig,
    EmitterWakeWaypoint,
    InitialSpectrumConfig,
    SimulationConfig,
    config_from_dict,
    config_to_dict,
    count_available_spectrum_modes,
)
from hoy_water_caustics.solver import (
    IncrementalWaveSimulator,
    WaveSolver,
    laplacian_9pt,
    simulate_height_frames,
)


def _make_grid(resolution: int, domain_size_m: float) -> tuple[np.ndarray, np.ndarray, float]:
    dx = domain_size_m / resolution
    idx = np.arange(resolution, dtype=np.float64)
    xs = -0.5 * domain_size_m + (idx + 0.5) * dx
    ys = 0.5 * domain_size_m - (idx + 0.5) * dx
    xg, yg = np.meshgrid(xs, ys)
    return xg, yg, dx


def _median_interior_step_rms(frames: list[np.ndarray]) -> float:
    steps = [
        float(np.sqrt(np.mean((frames[i + 1].astype(np.float64) - frames[i].astype(np.float64)) ** 2)))
        for i in range(len(frames) - 1)
    ]
    return float(np.median(steps))


class TestSolverAndConfig(unittest.TestCase):
    def test_spectrum_mode_capacity_and_config_guards(self) -> None:
        self.assertEqual(count_available_spectrum_modes(1, "bounded"), 2)
        self.assertEqual(count_available_spectrum_modes(4, "bounded"), 16)
        self.assertEqual(count_available_spectrum_modes(10, "bounded"), 89)
        self.assertEqual(count_available_spectrum_modes(1, "periodic"), 4)
        self.assertEqual(count_available_spectrum_modes(4, "periodic"), 48)
        self.assertEqual(count_available_spectrum_modes(10, "periodic"), 316)

        bad_spec = SimulationConfig(
            resolution=32,
            mode="bounded",
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=16, max_wavenumber=1),
        )
        with self.assertRaises(ConfigValidationError):
            bad_spec.validate()

        ok_spec = SimulationConfig(
            resolution=16,
            mode="bounded",
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=16, max_wavenumber=None),
        )
        ok_spec.validate()

        bad_ior = SimulationConfig(
            resolution=32,
            ior=1.0,
            dispersion=True,
            dispersion_delta=0.1,
        )
        with self.assertRaises(ConfigValidationError):
            bad_ior.validate()

        # Bool-as-number and unknown keys must be rejected by config_from_dict.
        d = config_to_dict(SimulationConfig(resolution=32))
        d["resolution"] = True
        with self.assertRaises(ConfigValidationError):
            config_from_dict(d)
        d2 = config_to_dict(SimulationConfig(resolution=32))
        d2["unknown_extra_field"] = 123
        with self.assertRaises(ConfigValidationError):
            config_from_dict(d2)

        # OverflowError on huge int (e.g., 10**400) must raise ConfigValidationError.
        d3 = config_to_dict(SimulationConfig(resolution=32))
        d3["fps"] = 10**400
        with self.assertRaises(ConfigValidationError):
            config_from_dict(d3)

        # Default preset (warmup_frames=72, 56f, 24 fps, damping=0.65) converges with zero warning.
        default_cfg = SimulationConfig(resolution=32)
        self.assertEqual(default_cfg.warmup_frames, 72)
        def_frames = list(simulate_height_frames(default_cfg))
        def_diag = def_frames[-1].loop_diagnostics
        self.assertIsNotNone(def_diag)
        assert def_diag is not None
        self.assertTrue(def_diag.forced_converged, f"Default preset did not converge: {def_diag}")
        self.assertIsNone(def_diag.warning)
        self.assertIsNotNone(def_diag.seam_step_ratio)
        assert def_diag.seam_step_ratio is not None
        self.assertGreaterEqual(def_diag.seam_step_ratio, 0.75)
        self.assertLessEqual(def_diag.seam_step_ratio, 1.30)

    def test_cfl_stability_128_by_600_frames(self) -> None:
        cfg = SimulationConfig(
            resolution=128,
            num_frames=600,
            fps=24.0,
            mode="periodic",
            domain_size_m=4.0,
            wave_speed_m_s=1.1,
            damping_per_s=0.65,
            loop=False,
            warmup_frames=12,
            seed=7,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=8, amplitude_m=0.015),
            rain=EmitterRainConfig(enabled=True, rate_hz=4.0, amplitude_m=0.18),
        )
        step = cfg.validate()
        self.assertLessEqual(step.courant, 0.65)
        max_abs = 0.0
        count = 0
        for fr in simulate_height_frames(cfg):
            self.assertTrue(np.all(np.isfinite(fr.height_m)))
            max_abs = max(max_abs, float(np.max(np.abs(fr.height_m))))
            count += 1
        self.assertEqual(count, 600)
        self.assertLess(max_abs, 2.0)

    def test_single_mode_pde_dispersion_and_damping(self) -> None:
        r = 64
        dom = 4.0
        c = 1.1
        gamma = 0.3
        fps = 48.0
        cfg = SimulationConfig(
            resolution=r,
            num_frames=48,
            fps=fps,
            mode="periodic",
            domain_size_m=dom,
            wave_speed_m_s=c,
            damping_per_s=gamma,
            substeps=8,
            auto_substep=True,
            loop=False,
            warmup_frames=0,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=False),
            jet=EmitterJetConfig(enabled=False),
            wake=EmitterWakeConfig(enabled=False),
        )
        solver = WaveSolver(cfg, zero_mean_projection=False, include_initial_spectrum=False)
        xg, _yg, dx = _make_grid(r, dom)
        kx = 2.0 * math.pi / dom
        mode_cos = np.cos(kx * xg)
        solver.height_m[...] = mode_cos
        solver.velocity_m_s[...] = 0.0

        # Measure discrete 9-pt Mehrstellen eigenvalue for exact discrete frequency comparison.
        lap = laplacian_9pt(mode_cos, dx, "periodic")
        eig_k = math.sqrt(-float(np.mean(lap * mode_cos) / np.mean(mode_cos * mode_cos)))
        omega_cont = c * kx
        omega_disc = c * eig_k
        self.assertLess(abs(omega_disc - omega_cont) / omega_cont, 0.005)

        dt_frame = 1.0 / fps
        amps = []
        times = []
        for k in range(cfg.num_frames):
            h = solver.step_frame(k).astype(np.float64)
            amps.append(float(np.mean(h * mode_cos) / np.mean(mode_cos * mode_cos)))
            times.append((k + 1) * dt_frame)

        amps_arr = np.asarray(amps, dtype=np.float64)
        t_arr = np.asarray(times, dtype=np.float64)
        alpha = 0.5 * gamma
        wd = math.sqrt(max(1e-12, omega_disc * omega_disc - alpha * alpha))
        analytic = np.exp(-alpha * t_arr) * (
            np.cos(wd * t_arr) + (alpha / wd) * np.sin(wd * t_arr)
        )
        max_err = float(np.max(np.abs(amps_arr - analytic)))
        self.assertLess(max_err, 0.02, f"Single-mode damped PDE diverged: max_err={max_err}")

    def test_laplacian_zero_sum_and_unprojected_nonzero_mean_conservation(self) -> None:
        rng = np.random.default_rng(123)
        h = rng.standard_normal((32, 32))
        dx = 4.0 / 32.0
        for mode in ("periodic", "bounded"):
            lap = laplacian_9pt(h, dx, mode)
            # Scale-aware tolerance for sum of 9-pt Laplacian divided by dx^2.
            scale = float(np.max(np.abs(lap))) * lap.size
            self.assertLess(abs(float(np.sum(lap))), 1e-11 * max(1.0, scale))

        cfg = SimulationConfig(
            resolution=32,
            num_frames=20,
            mode="bounded",
            domain_size_m=4.0,
            damping_per_s=0.1,
            loop=False,
            warmup_frames=0,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=False),
            jet=EmitterJetConfig(enabled=False),
            wake=EmitterWakeConfig(enabled=False),
        )
        solver = WaveSolver(cfg, zero_mean_projection=False, include_initial_spectrum=False)
        xg, yg, _dx = _make_grid(32, 4.0)
        pulse = 0.05 * np.exp(-((xg - 0.7) ** 2 + (yg + 0.3) ** 2) / (2.0 * 0.2 ** 2))
        pulse -= np.mean(pulse)
        solver.height_m[...] = 0.17 + pulse
        solver.velocity_m_s[...] = 0.0
        for k in range(20):
            h_f = solver.step_frame(k)
            self.assertLess(abs(float(np.mean(solver.height_m)) - 0.17), 1e-12)
            self.assertLess(abs(float(np.mean(h_f)) - 0.17), 1e-6)

    def test_bounded_neumann_reflection_symmetry(self) -> None:
        r = 64
        dom = 4.0
        sigma = 0.22
        offset = 1.15
        cfg_bnd = SimulationConfig(
            resolution=r,
            num_frames=40,
            fps=24.0,
            mode="bounded",
            domain_size_m=dom,
            wave_speed_m_s=1.1,
            damping_per_s=0.05,
            substeps=4,
            loop=False,
            warmup_frames=0,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=False),
            jet=EmitterJetConfig(enabled=False),
            wake=EmitterWakeConfig(enabled=False),
        )
        cfg_per = SimulationConfig(
            resolution=r,
            num_frames=40,
            fps=24.0,
            mode="periodic",
            domain_size_m=dom,
            wave_speed_m_s=1.1,
            damping_per_s=0.05,
            substeps=4,
            loop=False,
            warmup_frames=0,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=False),
            jet=EmitterJetConfig(enabled=False),
            wake=EmitterWakeConfig(enabled=False),
        )
        xg, yg, _dx = _make_grid(r, dom)
        s_bnd = WaveSolver(cfg_bnd, zero_mean_projection=False, include_initial_spectrum=False)
        s_per = WaveSolver(cfg_per, zero_mean_projection=False, include_initial_spectrum=False)

        # Analytical image-source initial condition on an enlarged periodic domain (2*L x 2*L).
        cfg_img = SimulationConfig(
            resolution=2 * r,
            num_frames=40,
            fps=24.0,
            mode="periodic",
            domain_size_m=2.0 * dom,
            wave_speed_m_s=1.1,
            damping_per_s=0.05,
            substeps=4,
            loop=False,
            warmup_frames=0,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=False),
            jet=EmitterJetConfig(enabled=False),
            wake=EmitterWakeConfig(enabled=False),
        )
        s_img = WaveSolver(cfg_img, zero_mean_projection=False, include_initial_spectrum=False)

        p_orig = 0.08 * np.exp(-((xg - offset) ** 2 + yg ** 2) / (2.0 * sigma ** 2))
        s_bnd.height_m[...] = p_orig
        s_per.height_m[...] = p_orig
        # Construct 2x2 mirrored image tile matching Neumann walls on the inner quadrant.
        s_img.height_m[:r, :r] = p_orig
        s_img.height_m[:r, r:] = np.fliplr(p_orig)
        s_img.height_m[r:, :r] = np.flipud(p_orig)
        s_img.height_m[r:, r:] = np.flipud(np.fliplr(p_orig))

        for k in range(36):
            h_bnd = s_bnd.step_frame(k).astype(np.float64)
            h_per = s_per.step_frame(k).astype(np.float64)
            h_img = s_img.step_frame(k)[:r, :r].astype(np.float64)

        def _corr(a: np.ndarray, b: np.ndarray) -> float:
            ac = a - np.mean(a)
            bc = b - np.mean(b)
            return float(
                np.sum(ac * bc) / math.sqrt(max(1e-30, float(np.sum(ac ** 2)) * float(np.sum(bc ** 2))))
            )

        corr_bnd = _corr(h_bnd, h_img)
        corr_per = _corr(h_per, h_img)
        self.assertGreater(corr_bnd, 0.98)
        # Periodic mode wraps instead of reflecting off the X wall, failing image-source parity.
        self.assertLess(corr_per, 0.80)

    def test_240f_walkthrough_rms_persistence(self) -> None:
        cfg = SimulationConfig(
            resolution=48,
            num_frames=240,
            fps=24.0,
            mode="periodic",
            domain_size_m=4.0,
            wave_speed_m_s=1.1,
            damping_per_s=0.65,
            loop=False,
            warmup_frames=24,
            seed=99,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=12, amplitude_m=0.015),
            rain=EmitterRainConfig(enabled=True, rate_hz=6.0, amplitude_m=0.18),
        )
        rms_list = [
            float(np.sqrt(np.mean(fr.height_m.astype(np.float64) ** 2)))
            for fr in simulate_height_frames(cfg)
        ]
        self.assertEqual(len(rms_list), 240)
        self.assertGreaterEqual(rms_list[-1], 0.75 * rms_list[0])

    def test_incremental_matches_simulate_height_frames_bitwise(self) -> None:
        cfg = SimulationConfig(
            resolution=32,
            num_frames=8,
            mode="periodic",
            loop=True,
            warmup_frames=6,
            seed=17,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=6, amplitude_m=0.012),
            rain=EmitterRainConfig(enabled=True, rate_hz=8.0, amplitude_m=0.15),
            jet=EmitterJetConfig(enabled=True, amplitude_m=0.12, freq_hz=2.0),
            wake=EmitterWakeConfig(
                enabled=True,
                amplitude_m=0.2,
                waypoints=(
                    EmitterWakeWaypoint(0.0, -0.6, 0.0),
                    EmitterWakeWaypoint(0.5, 0.6, 0.0),
                    EmitterWakeWaypoint(1.0, -0.6, 0.0),
                ),
            ),
        )
        sim = IncrementalWaveSimulator(cfg)
        inc_frames = []
        while sim.phase != "DONE":
            out = sim.step_unit()
            if out is not None:
                inc_frames.append(out)
        ref_frames = list(simulate_height_frames(cfg))
        self.assertEqual(len(inc_frames), len(ref_frames))
        for a, b in zip(inc_frames, ref_frames):
            self.assertEqual(a.frame_offset, b.frame_offset)
            self.assertTrue(np.array_equal(a.height_m, b.height_m))
        self.assertIsNotNone(sim.loop_diagnostics)
        self.assertIsNone(inc_frames[0].loop_diagnostics)
        self.assertIsNotNone(inc_frames[-1].loop_diagnostics)
        self.assertEqual(sim.loop_diagnostics, inc_frames[-1].loop_diagnostics)

    def test_half_period_mode_midpoint_rms_ratio(self) -> None:
        # Half-period (1, 0) mode at L=4, T=1.0 -> c = 2.0? No, for half-period over N=24@24fps:
        # omega = c * (2*pi/L) = pi / T -> c = L / (2*T). With specific c=0.8572008168092803
        # check the exact requested config passes midpoint RMS >= 0.95.
        cfg = SimulationConfig(
            resolution=32,
            num_frames=24,
            fps=24.0,
            mode="periodic",
            domain_size_m=4.0,
            wave_speed_m_s=0.8572008168092803,
            damping_per_s=0.65,
            loop=True,
            warmup_frames=12,
            seed=42,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=1, max_wavenumber=1, amplitude_m=0.02),
            rain=EmitterRainConfig(enabled=False),
            jet=EmitterJetConfig(enabled=False),
            wake=EmitterWakeConfig(enabled=False),
        )
        frames = list(simulate_height_frames(cfg))
        diag = frames[-1].loop_diagnostics
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertIsNotNone(diag.total_midpoint_rms_ratio)
        assert diag.total_midpoint_rms_ratio is not None
        self.assertGreaterEqual(diag.total_midpoint_rms_ratio, 0.95)

    def test_crossfade_direction_vs_reversed_negative_control(self) -> None:
        # Low damping & zero warmup forces a deliberate cycle-1 vs cycle-2 mismatch.
        cfg = SimulationConfig(
            resolution=32,
            num_frames=16,
            fps=24.0,
            mode="periodic",
            domain_size_m=4.0,
            wave_speed_m_s=1.1,
            damping_per_s=0.05,
            loop=True,
            warmup_frames=0,
            seed=21,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=True, rate_hz=12.0, amplitude_m=0.4),
            jet=EmitterJetConfig(enabled=False),
            wake=EmitterWakeConfig(enabled=False),
        )
        # Inspect cycle 1 and cycle 2 directly to compare proper vs reversed blend.
        s1 = WaveSolver(cfg, include_initial_spectrum=False)
        s2 = s1.clone()
        step = cfg.resolve_stepping()
        for q in range(step.cycle_substeps):
            s2.step_substep(q)
        n = cfg.num_frames
        c1_frames = [s1.step_frame(k).astype(np.float64) for k in range(n)]
        c2_frames = [s2.step_frame(n + k).astype(np.float64) for k in range(n)]
        good = []
        bad = []
        for k in range(n):
            u = k / n
            s = u * u * (3.0 - 2.0 * u)
            good.append((1.0 - s) * c2_frames[k] + s * c1_frames[k])
            bad.append((1.0 - s) * c1_frames[k] + s * c2_frames[k])
        med_good = _median_interior_step_rms(good)
        seam_good = float(np.sqrt(np.mean((good[0] - good[-1]) ** 2)))
        med_bad = _median_interior_step_rms(bad)
        seam_bad = float(np.sqrt(np.mean((bad[0] - bad[-1]) ** 2)))
        self.assertLess(seam_good / med_good, seam_bad / med_bad)
        self.assertGreater(seam_bad / max(1e-12, med_bad), 2.0)

        # Also verify production simulate_height_frames matches good blend closely and beats bad.
        sim_frames = list(simulate_height_frames(cfg))
        prod = [f.height_m.astype(np.float64) for f in sim_frames]
        max_prod_vs_good = max(float(np.max(np.abs(a - b))) for a, b in zip(prod, good))
        self.assertLess(max_prod_vs_good, 1e-4)
        diag = sim_frames[-1].loop_diagnostics
        self.assertIsNotNone(diag)
        assert diag is not None
        if not diag.forced_converged:
            self.assertIsInstance(diag.warning, str)
            self.assertTrue(len(diag.warning or "") > 0)

    def test_forced_emitters_midpoint_blend_diagnostics(self) -> None:
        cfg = SimulationConfig(
            resolution=32,
            num_frames=16,
            fps=24.0,
            mode="periodic",
            domain_size_m=4.0,
            wave_speed_m_s=1.1,
            damping_per_s=0.65,
            loop=True,
            warmup_frames=48,
            seed=11,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=True, rate_hz=8.0, amplitude_m=0.22),
            jet=EmitterJetConfig(enabled=True, radius_m=0.35, amplitude_m=0.25, freq_hz=3.0),
            wake=EmitterWakeConfig(enabled=False),
        )
        frames = list(simulate_height_frames(cfg))
        diag = frames[-1].loop_diagnostics
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertTrue(diag.enabled)
        self.assertIsNotNone(diag.forced_state_rel_diff)
        self.assertIsNotNone(diag.total_midpoint_rms_ratio)
        assert diag.total_midpoint_rms_ratio is not None
        self.assertGreater(diag.total_midpoint_rms_ratio, 0.5)
        self.assertLess(diag.total_midpoint_rms_ratio, 1.5)

    def test_velocity_only_mismatch_emits_warning(self) -> None:
        cfg = SimulationConfig(
            resolution=16,
            num_frames=8,
            fps=24.0,
            mode="periodic",
            domain_size_m=4.0,
            wave_speed_m_s=1.1,
            damping_per_s=0.02,
            loop=True,
            warmup_frames=0,
            seed=3,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=False),
            jet=EmitterJetConfig(enabled=True, radius_m=0.5, amplitude_m=3.0, freq_hz=3.0, phase_rad=0.0),
            wake=EmitterWakeConfig(enabled=False),
        )
        frames = list(simulate_height_frames(cfg))
        diag = frames[-1].loop_diagnostics
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertFalse(diag.forced_converged)
        self.assertIsNotNone(diag.warning)
        self.assertGreater(diag.forced_state_rel_diff or 0.0, 0.35)

    def test_short_clips_and_static_clip(self) -> None:
        for n in (1, 2, 3, 4):
            cfg = SimulationConfig(
                resolution=16,
                num_frames=n,
                loop=True,
                warmup_frames=2,
                initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=2, max_wavenumber=1, amplitude_m=0.01),
                rain=EmitterRainConfig(enabled=False),
            )
            frames = list(simulate_height_frames(cfg))
            self.assertEqual(len(frames), n)
            diag = frames[-1].loop_diagnostics
            self.assertIsNotNone(diag)
            assert diag is not None
            if n == 1:
                self.assertIsNone(diag.seam_step_ratio)
                self.assertIsNone(diag.total_midpoint_rms_ratio)

        # Static clip (all emitters disabled, zero amplitude) -> seam_step_ratio is None.
        static_cfg = SimulationConfig(
            resolution=16,
            num_frames=8,
            loop=True,
            warmup_frames=2,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=False),
            jet=EmitterJetConfig(enabled=False),
            wake=EmitterWakeConfig(enabled=False),
        )
        static_frames = list(simulate_height_frames(static_cfg))
        sdiag = static_frames[-1].loop_diagnostics
        self.assertIsNotNone(sdiag)
        assert sdiag is not None
        self.assertTrue(sdiag.forced_converged)
        self.assertIsNone(sdiag.seam_step_ratio)
        self.assertIsNone(sdiag.total_midpoint_rms_ratio)

    def test_periodic_tiled_input_height_seam(self) -> None:
        cfg = SimulationConfig(
            resolution=32,
            num_frames=10,
            mode="periodic",
            loop=True,
            warmup_frames=8,
            seed=42,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=8, amplitude_m=0.015),
            rain=EmitterRainConfig(enabled=True, rate_hz=4.0, amplitude_m=0.15),
        )
        last = list(simulate_height_frames(cfg))[-1].height_m.astype(np.float64)
        # Check Laplacian seam continuity between native R and 2x2 tiled periodic input.
        dx = cfg.domain_size_m / cfg.resolution
        lap_native = laplacian_9pt(last, dx, "periodic")
        tiled = np.tile(last, (2, 2))
        lap_tiled = laplacian_9pt(tiled, dx, "periodic")
        max_diff = float(np.max(np.abs(lap_native - lap_tiled[:32, :32])))
        self.assertLess(max_diff, 1e-5)

    def test_determinism_and_no_memory_leak(self) -> None:
        cfg = SimulationConfig(
            resolution=32,
            num_frames=12,
            mode="periodic",
            loop=True,
            warmup_frames=8,
            seed=12345,
        )
        run1 = [f.height_m for f in simulate_height_frames(cfg)]
        run2 = [f.height_m for f in simulate_height_frames(cfg)]
        for a, b in zip(run1, run2):
            self.assertTrue(np.array_equal(a, b))

        tracemalloc.start()
        for _ in simulate_height_frames(cfg):
            pass
        snap1 = tracemalloc.take_snapshot()
        for _ in simulate_height_frames(cfg):
            pass
        snap2 = tracemalloc.take_snapshot()
        tracemalloc.stop()
        growth = sum(s.size_diff for s in snap2.compare_to(snap1, "lineno") if s.size_diff > 0)
        # Allow modest interpreter variance; must not leak full frame histories across runs.
        self.assertLess(growth, 512 * 1024)


if __name__ == "__main__":
    unittest.main()
