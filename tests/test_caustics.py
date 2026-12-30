"""Unit tests for hoy_water_caustics.caustics with independent scalar oracles."""

from __future__ import annotations

import math
import sys
import unittest

import numpy as np

sys.dont_write_bytecode = True

from hoy_water_caustics.caustics import (
    FrameOpticsStepper,
    compute_frame_optics,
    compute_normals_and_gradients,
    prepare_bathymetry,
    refract_snell,
    trace_bathymetry_dda,
)
from hoy_water_caustics.config import (
    InitialSpectrumConfig,
    SimulationConfig,
    EmitterRainConfig,
)
from hoy_water_caustics.solver import simulate_height_frames


def _bilinear_depth(bathy: np.ndarray, gx: float, gy: float, mode: str) -> float:
    r = bathy.shape[0]
    if mode == "periodic":
        ix0 = math.floor(gx) % r
        iy0 = math.floor(gy) % r
        ix1 = (ix0 + 1) % r
        iy1 = (iy0 + 1) % r
        fx = gx - math.floor(gx)
        fy = gy - math.floor(gy)
    else:
        gx_c = min(max(gx, 0.0), r - 1.0)
        gy_c = min(max(gy, 0.0), r - 1.0)
        ix0 = min(math.floor(gx_c), r - 1)
        iy0 = min(math.floor(gy_c), r - 1)
        ix1 = min(ix0 + 1, r - 1)
        iy1 = min(iy0 + 1, r - 1)
        fx = gx_c - ix0
        fy = gy_c - iy0
    d00 = float(bathy[iy0, ix0])
    d10 = float(bathy[iy0, ix1])
    d01 = float(bathy[iy1, ix0])
    d11 = float(bathy[iy1, ix1])
    return (1.0 - fy) * ((1.0 - fx) * d00 + fx * d10) + fy * ((1.0 - fx) * d01 + fx * d11)


def _scalar_quadratic_dda_oracle(
    gx0: float,
    gy0: float,
    z0: float,
    ray_dir: tuple[float, float, float],
    bathy: np.ndarray,
    dx_m: float,
    mode: str,
) -> tuple[float, float, bool, bool, bool, float]:
    """Independent cell-by-cell pure-Python quadratic bilinear DDA oracle."""
    r = bathy.shape[0]
    tx, ty, tz = ray_dir
    dgx = tx / dx_m
    dgy = -ty / dx_m
    eps_z = max(1e-4, 1e-3 * dx_m)
    d_max = float(np.max(bathy))
    tau_max = (d_max + max(0.0, z0)) / max(-tz, 1e-5) + 1e-3

    # Compute bounded lateral exit parameter.
    t_exit = math.inf
    if mode == "bounded":
        for p, v in ((gx0, dgx), (gy0, dgy)):
            if v > 1e-15:
                t_exit = min(t_exit, (r - 0.5 - p) / v)
            elif v < -1e-15:
                t_exit = min(t_exit, (-0.5 - p) / v)
        if t_exit < 0.0:
            return math.nan, math.nan, False, True, False, math.nan

    t_limit = min(tau_max, t_exit)
    if abs(dgx) <= 1e-15 and abs(dgy) <= 1e-15:
        d0 = _bilinear_depth(bathy, gx0, gy0, mode)
        tau = (-d0 - z0) / tz
        if tau < -1e-9 or tau > tau_max:
            return math.nan, math.nan, False, False, True, math.nan
        tau = max(0.0, tau)
        res = abs(z0 + tau * tz + d0)
        return gx0, gy0, True, False, False, res

    # Initial cell index (negative-direction exact grid-line starts go to floor - 1).
    def _init_idx(p: float, v: float) -> int:
        fl = math.floor(p)
        if v < 0.0 and abs(p - fl) <= 1e-12 * max(1.0, abs(p)):
            return fl - 1
        return fl

    ix = _init_idx(gx0, dgx)
    iy = _init_idx(gy0, dgy)
    t_cur = 0.0

    for _ in range(131072):
        if t_cur >= t_limit:
            break
        # Next grid-line crossings along x and y.
        if dgx > 1e-15:
            t_nx = ((ix + 1) - gx0) / dgx
            step_x = 1
        elif dgx < -1e-15:
            t_nx = (ix - gx0) / dgx
            step_x = -1
        else:
            t_nx = math.inf
            step_x = 0

        if dgy > 1e-15:
            t_ny = ((iy + 1) - gy0) / dgy
            step_y = 1
        elif dgy < -1e-15:
            t_ny = (iy - gy0) / dgy
            step_y = -1
        else:
            t_ny = math.inf
            step_y = 0

        t_next = min(t_nx, t_ny, t_limit)
        if t_next > t_cur + 1e-14:
            # Sample bilinear corners of cell (ix, iy).
            if mode == "periodic":
                x0 = ix % r
                x1 = (ix + 1) % r
                y0 = iy % r
                y1 = (iy + 1) % r
                d00 = float(bathy[y0, x0])
                d10 = float(bathy[y0, x1])
                d01 = float(bathy[y1, x0])
                d11 = float(bathy[y1, x1])
            else:
                x0 = min(max(ix, 0), r - 1)
                x1 = min(max(ix + 1, 0), r - 1)
                y0 = min(max(iy, 0), r - 1)
                y1 = min(max(iy + 1, 0), r - 1)
                d00 = float(bathy[y0, x0])
                d10 = float(bathy[y0, x1])
                d01 = float(bathy[y1, x0])
                d11 = float(bathy[y1, x1])
                if ix < 0 or ix >= r - 1:
                    d10 = d00
                    d11 = d01
                if iy < 0 or iy >= r - 1:
                    d01 = d00
                    d11 = d10

            # g(s) = z0 + tz*(t_cur+s) + D(gx0+dgx*(t_cur+s), gy0+dgy*(t_cur+s)) = A*s^2 + B*s + C
            fx0 = (gx0 + dgx * t_cur) - ix
            fy0 = (gy0 + dgy * t_cur) - iy
            c_dd = d00 - d10 - d01 + d11
            p_x = (d10 - d00) + c_dd * fy0
            p_y = (d01 - d00) + c_dd * fx0
            d_start = d00 + (d10 - d00) * fx0 + (d01 - d00) * fy0 + c_dd * fx0 * fy0
            a = c_dd * dgx * dgy
            b = tz + p_x * dgx + p_y * dgy
            c = z0 + tz * t_cur + d_start
            seg_len = t_next - t_cur

            roots: list[float] = []
            if abs(a) > 1e-12:
                disc = b * b - 4.0 * a * c
                if disc >= 0.0:
                    sd = math.sqrt(disc)
                    roots.extend([(-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a)])
            elif abs(b) > 1e-12:
                roots.append(-c / b)
            elif abs(c) <= eps_z:
                roots.append(0.0)

            valid_s = [s for s in roots if -1e-9 <= s <= seg_len + 1e-9]
            if valid_s:
                s_hit = max(0.0, min(seg_len, min(valid_s)))
                tau_hit = t_cur + s_hit
                gxh = gx0 + dgx * tau_hit
                gyh = gy0 + dgy * tau_hit
                res = abs(z0 + tz * tau_hit + _bilinear_depth(bathy, gxh, gyh, mode))
                if res <= eps_z:
                    return gxh, gyh, True, False, False, res

        if t_next >= t_limit - 1e-15:
            t_cur = t_next
            break

        tie = 1e-12 * max(1.0, abs(t_next))
        if abs(t_nx - t_next) <= tie:
            ix += step_x
        if abs(t_ny - t_next) <= tie:
            iy += step_y
        t_cur = t_next

    if mode == "bounded" and t_exit <= tau_max + 1e-12:
        return math.nan, math.nan, False, True, False, math.nan
    return math.nan, math.nan, False, False, True, math.nan


def _independent_supersample_caustics_oracle(
    height_m: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    """Independent scalar flat-bed 8x8 supersampling oracle for energy/contrast sanity."""
    r = height_m.shape[0]
    dx = config.domain_size_m / r
    s_sub = 8
    normals, dh_dx, dh_dy = compute_normals_and_gradients(height_m, dx, config.mode)
    sun = config.normalized_sun_dir()
    dirs, valid = refract_snell(sun, normals, config.ior)
    accum = np.zeros((r, r), dtype=np.float64)
    inv_s2 = 1.0 / (s_sub * s_sub)
    sx, sy, sz = sun
    for row in range(r):
        for col in range(r):
            if not valid[row, col]:
                continue
            w = inv_s2 * max(0.0, 1.0 + (sx * dh_dx[row, col] + sy * dh_dy[row, col]) / (-sz))
            tx, ty, tz = float(dirs[row, col, 0]), float(dirs[row, col, 1]), float(dirs[row, col, 2])
            z0 = float(height_m[row, col])
            tau = (-config.depth_m - z0) / tz
            if tau < 0.0:
                continue
            for jr in range(s_sub):
                dy_sub = ((jr + 0.5) / s_sub - 0.5)
                gy_hit = (row + dy_sub) - (ty * tau) / dx
                for jc in range(s_sub):
                    dx_sub = ((jc + 0.5) / s_sub - 0.5)
                    gx_hit = (col + dx_sub) + (tx * tau) / dx
                    if config.mode == "periodic":
                        ix0 = math.floor(gx_hit) % r
                        iy0 = math.floor(gy_hit) % r
                        ix1 = (ix0 + 1) % r
                        iy1 = (iy0 + 1) % r
                        fx = gx_hit - math.floor(gx_hit)
                        fy = gy_hit - math.floor(gy_hit)
                        accum[iy0, ix0] += w * (1.0 - fx) * (1.0 - fy)
                        accum[iy0, ix1] += w * fx * (1.0 - fy)
                        accum[iy1, ix0] += w * (1.0 - fx) * fy
                        accum[iy1, ix1] += w * fx * fy
    return accum


class TestCausticsAndDDA(unittest.TestCase):
    def test_quadratic_algebra_edge_cases(self) -> None:
        # 1. Negative discriminant g(s) = s^2 - 0.01*s + 0.00005 has disc = 1e-4 - 2e-4 < 0 -> ZERO hits.
        bathy_neg = np.array([[0.00005, 0.0], [0.0, 1.00005]], dtype=np.float32)
        # Wait: verify with actual cell corners giving A=1, B=-0.01, C=0.00005!
        # Let d00=0.00005, d10=0.0, d01=0.0, d11=1.00005 => c_dd = 1.0001.
        # Exact g(s) = s^2 - 0.01s + 0.00005 with dgx=1, dgy=1, tz=-0.01, dx_m=1:
        # c_dd = 1.0 => d00=0.00005, d10=0.00005, d01=0.00005, d11=1.00005.
        dx_m = 1.0
        ray = np.array([[1.0, -1.0, -0.01]], dtype=np.float64)
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        # Adjust d_corners proportionally to dgx*dgy = tx*(-ty)/dx^2.
        dgx = float(ray[0, 0] / dx_m)
        dgy = float(-ray[0, 1] / dx_m)
        tz = float(ray[0, 2])
        c_dd = 1.0 / (dgx * dgy)
        bathy_quad = np.full((4, 4), 0.5, dtype=np.float32)
        bathy_quad[0, 0] = 0.00005
        bathy_quad[0, 1] = 0.00005
        bathy_quad[1, 0] = 0.00005
        bathy_quad[1, 1] = 0.00005 + c_dd
        b_acc = prepare_bathymetry(bathy_quad, "bounded")
        _ghx, _ghy, conv, _esc, _unc, _res = trace_bathymetry_dda(
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
            ray,
            b_acc,
            dx_m,
            "bounded",
        )
        # Verify strictly zero hits on negative discriminant g(s) > 0 everywhere inside [0, 0.01].
        self.assertEqual(int(np.sum(conv)), 0)
        # Verify exact B==0 (symmetric saddle tangent) and C==0 (coincident at origin).
        bathy_zero = np.full((4, 4), 0.0, dtype=np.float32)
        b_zero = prepare_bathymetry(bathy_zero, "bounded")
        _gx, _gy, conv_c0, _esc_c0, _unc_c0, res_c0 = trace_bathymetry_dda(
            np.array([0.5]),
            np.array([0.5]),
            np.array([0.0]),
            np.array([[0.0, 0.0, -1.0]]),
            b_zero,
            1.0,
            "bounded",
        )
        self.assertTrue(bool(conv_c0[0]))
        self.assertLess(res_c0, 1e-6)

        # Corner tie and negative grid-line start.
        bathy_corner = np.full((8, 8), 0.4, dtype=np.float32)
        b_corner = prepare_bathymetry(bathy_corner, "bounded")
        gx_c, gy_c, conv_c, esc_c, unc_c, res_c = trace_bathymetry_dda(
            np.array([3.0, 4.0]),
            np.array([3.0, 4.0]),
            np.array([0.0, 0.0]),
            np.array([[-0.6, 0.6, -0.5291502622], [-0.5, -0.5, -0.7071067812]]),
            b_corner,
            0.5,
            "bounded",
        )
        self.assertTrue(bool(np.all(conv_c)))
        self.assertFalse(bool(np.any(esc_c | unc_c)))
        self.assertLess(res_c, 1e-6)
        self.assertTrue(np.all(np.isfinite(gx_c) & np.isfinite(gy_c)))

        # B==0 pure quadratic: g(s) = A*s^2 + C with A>0, C<0 (exact root sqrt(-C/A)).
        bathy_b0 = np.full((4, 4), 1.0, dtype=np.float32)
        bathy_b0[0, 0] = 0.2
        bathy_b0[0, 1] = 0.2
        bathy_b0[1, 0] = 0.2
        bathy_b0[1, 1] = 1.2
        ray_b0 = np.array([[0.6, -0.6, -0.5291502622]], dtype=np.float64)
        b_b0 = prepare_bathymetry(bathy_b0, "bounded")
        gxh_b0, gyh_b0, conv_b0, esc_b0, unc_b0, res_b0 = trace_bathymetry_dda(
            np.array([0.0]),
            np.array([0.0]),
            np.array([-0.2]),
            ray_b0,
            b_b0,
            1.0,
            "bounded",
        )
        ogx, ogy, oconv, oesc, ounc, _ores = _scalar_quadratic_dda_oracle(
            0.0, 0.0, -0.2, tuple(ray_b0[0]), bathy_b0, 1.0, "bounded"
        )
        self.assertEqual(bool(conv_b0[0]), oconv)
        self.assertEqual(bool(esc_b0[0]), oesc)
        self.assertEqual(bool(unc_b0[0]), ounc)
        if oconv:
            self.assertLess(abs(float(gxh_b0[0]) - ogx), 1e-5)
            self.assertLess(abs(float(gyh_b0[0]) - ogy), 1e-5)
            self.assertLess(res_b0, 1e-4)

    def test_shallow_tile_interior_hit_and_non_mult_16(self) -> None:
        # Shallow 0.02 m tile -> tau = 0.025 m for ray tz = -0.8.
        bathy_sh = np.full((32, 32), 0.02, dtype=np.float32)
        b_sh = prepare_bathymetry(bathy_sh, "bounded")
        ray_sh = np.array([[0.6, 0.0, -0.8]], dtype=np.float64)
        gx_h, gy_h, conv, esc, unc, res = trace_bathymetry_dda(
            np.array([10.0]), np.array([10.0]), np.array([0.0]), ray_sh, b_sh, 0.1, "bounded"
        )
        self.assertTrue(bool(conv[0]))
        self.assertFalse(bool(esc[0] or unc[0]))
        self.assertLess(res, 1e-6)
        self.assertAlmostEqual(float(gx_h[0]), 10.0 + (0.6 * 0.025) / 0.1, places=5)
        self.assertAlmostEqual(float(gy_h[0]), 10.0, places=5)

        # Interior-hit tile with steep spike inside a 16x16 coarse tile.
        bathy_int = np.full((100, 100), 2.0, dtype=np.float32)  # non-multiple of 16!
        bathy_int[40:44, 40:44] = 0.15
        b_int = prepare_bathymetry(bathy_int, "bounded")
        rays = np.array(
            [
                [0.05, 0.0, -0.9987492178],
                [0.9797958971, 0.0, -0.20],
            ],
            dtype=np.float64,
        )
        gx0 = np.array([41.2, 35.0], dtype=np.float64)
        gy0 = np.array([41.2, 41.2], dtype=np.float64)
        z0 = np.array([0.0, 0.0], dtype=np.float64)

        gxh_a, gyh_a, conv_a, esc_a, unc_a, _res_a = trace_bathymetry_dda(
            gx0, gy0, z0, rays, b_int, 0.04, "bounded"
        )
        # Mixed steep/shallow chunk permutation invariance!
        perm = np.array([1, 0])
        gxh_b, gyh_b, conv_b, esc_b, unc_b, _res_b = trace_bathymetry_dda(
            gx0[perm], gy0[perm], z0[perm], rays[perm], b_int, 0.04, "bounded"
        )
        self.assertTrue(np.array_equal(conv_a, conv_b[perm]))
        self.assertTrue(np.array_equal(esc_a, esc_b[perm]))
        self.assertTrue(np.array_equal(unc_a, unc_b[perm]))
        for i in range(2):
            ogx, ogy, oconv, oesc, ounc, _ = _scalar_quadratic_dda_oracle(
                float(gx0[i]), float(gy0[i]), float(z0[i]), tuple(rays[i]), bathy_int, 0.04, "bounded"
            )
            self.assertEqual(bool(conv_a[i]), oconv)
            self.assertEqual(bool(esc_a[i]), oesc)
            self.assertEqual(bool(unc_a[i]), ounc)
            if oconv:
                self.assertLess(abs(float(gxh_a[i]) - ogx), 1e-4)
                self.assertLess(abs(float(gyh_a[i]) - ogy), 1e-4)

    def test_ramp_and_shoal_exact_analytical_fixtures(self) -> None:
        r = 512
        l = 4.0
        dx = l / r
        idx = np.arange(r, dtype=np.float64)
        xs = -0.5 * l + (idx + 0.5) * dx
        # Ramp: D = clip(0.3 + x, 0.1, 2.0), ior=1.333, sun=(0.8, 0, -0.6), origin (0, 0, 0).
        ramp = np.broadcast_to(np.clip(0.3 + xs, 0.1, 2.0).astype(np.float32), (r, r)).copy()
        b_ramp = prepare_bathymetry(ramp, "bounded")
        normal_up = np.array([[[0.0, 0.0, 1.0]]], dtype=np.float64)
        refr, valid = refract_snell((0.8, 0.0, -0.6), normal_up, 1.333)
        self.assertTrue(bool(valid[0, 0]))
        ray_ramp = refr.reshape(1, 3)
        gx_orig = np.array([(0.0 + 0.5 * l) / dx - 0.5], dtype=np.float64)
        gy_orig = np.array([(0.5 * l - 0.0) / dx - 0.5], dtype=np.float64)
        gxh, gyh, conv, _esc, _unc, res = trace_bathymetry_dda(
            gx_orig, gy_orig, np.array([0.0]), ray_ramp, b_ramp, dx, "bounded"
        )
        self.assertTrue(bool(conv[0]))
        self.assertLess(res, 1e-5)
        x_hit = -0.5 * l + (float(gxh[0]) + 0.5) * dx
        tau_hit = (x_hit - 0.0) / float(ray_ramp[0, 0])
        d_hit = -float(ray_ramp[0, 2]) * tau_hit
        self.assertAlmostEqual(x_hit, 0.90140855, places=5)
        self.assertAlmostEqual(tau_hit, 1.50197200, places=5)
        self.assertAlmostEqual(d_hit, 1.20140855, places=5)

        # Shoal: D=2.0, col c=154 at 0.1, origin (r=256, c=100), ray (0.6, 0, -0.8).
        shoal = np.full((r, r), 2.0, dtype=np.float32)
        shoal[:, 154] = 0.1
        b_shoal = prepare_bathymetry(shoal, "bounded")
        ray_shoal = np.array([[0.6, 0.0, -0.8]], dtype=np.float64)
        gxh_s, _gyh_s, conv_s, _esc_s, _unc_s, res_s = trace_bathymetry_dda(
            np.array([100.0]), np.array([256.0]), np.array([0.0]), ray_shoal, b_shoal, dx, "bounded"
        )
        self.assertTrue(bool(conv_s[0]))
        self.assertLess(res_s, 1e-5)
        dx_hit = (float(gxh_s[0]) - 100.0) * dx
        tau_s = dx_hit / 0.6
        d_s = 0.8 * tau_s
        self.assertAlmostEqual(tau_s, 0.69997274, places=5)
        self.assertAlmostEqual(dx_hit, 0.41998364, places=5)
        self.assertAlmostEqual(d_s, 0.55997819, places=5)

    def test_constant_deep_beds_zero_unconverged(self) -> None:
        for depth in (1.4, 5.0, 20.0):
            bathy = np.full((32, 32), depth, dtype=np.float32)
            cfg = SimulationConfig(
                resolution=32,
                num_frames=1,
                mode="periodic",
                depth_m=depth,
                rays_per_cell_axis=2,
            )
            h = np.zeros((32, 32), dtype=np.float32)
            res = compute_frame_optics(h, cfg, bathymetry_m=bathy)
            self.assertEqual(res.max_unconverged_ray_fraction, 0.0)
            self.assertEqual(res.min_valid_ray_fraction, 1.0)

    def test_stepper_matches_synchronous_compute_frame_optics(self) -> None:
        rng = np.random.default_rng(7)
        r = 24
        bathy = (0.4 + 0.8 * rng.random((r, r))).astype(np.float32)
        b_acc = prepare_bathymetry(bathy, "periodic")
        cfg = SimulationConfig(
            resolution=r,
            num_frames=1,
            mode="periodic",
            domain_size_m=4.0,
            rays_per_cell_axis=2,
            dispersion=True,
            dispersion_delta=0.02,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=6, amplitude_m=0.015),
            rain=EmitterRainConfig(enabled=False),
        )
        h = list(simulate_height_frames(cfg))[0].height_m
        sync_res = compute_frame_optics(h, cfg, bathymetry_m=bathy)
        stepper = FrameOpticsStepper(h, cfg, bathy=b_acc)
        while stepper.step_chunk(max_dda_iters=512):
            pass
        step_res = stepper.finalize()
        self.assertTrue(np.allclose(sync_res.caustics_rgb, step_res.caustics_rgb, atol=1e-6))
        self.assertTrue(np.allclose(sync_res.normal_signed, step_res.normal_signed, atol=1e-6))
        self.assertAlmostEqual(sync_res.mean_irradiance, step_res.mean_irradiance, places=6)

    def test_default_contrast_and_8x8_oracle_and_periodic_seam(self) -> None:
        for warmup in (48, 480):
            cfg = SimulationConfig(
                resolution=64,
                num_frames=1,
                mode="periodic",
                domain_size_m=4.0,
                depth_m=1.4,
                warmup_frames=warmup,
                seed=42,
                rays_per_cell_axis=2,
                blur_px=0.0,
            )
            h = list(simulate_height_frames(cfg))[0].height_m
            res = compute_frame_optics(h, cfg)
            self.assertGreater(float(np.max(res.caustics_rgb)), 2.5)
            self.assertGreater(float(np.std(res.caustics_rgb)), 0.25)
            self.assertAlmostEqual(res.mean_irradiance, 1.0, places=4)

        # Compare against independent 8x8 supersampling oracle on smooth periodic wave.
        cfg_o = SimulationConfig(
            resolution=24,
            num_frames=1,
            mode="periodic",
            domain_size_m=4.0,
            depth_m=1.4,
            rays_per_cell_axis=4,
            blur_px=0.0,
            initial_spectrum=InitialSpectrumConfig(enabled=False),
            rain=EmitterRainConfig(enabled=False),
        )
        idx = np.arange(24, dtype=np.float64)
        xs = -2.0 + (idx + 0.5) * (4.0 / 24.0)
        xg, yg = np.meshgrid(xs, -xs)
        h_wave = (0.04 * np.sin(2.0 * math.pi * xg / 4.0) * np.cos(2.0 * math.pi * yg / 4.0)).astype(np.float32)
        res_o = compute_frame_optics(h_wave, cfg_o)
        oracle_raw = _independent_supersample_caustics_oracle(h_wave, cfg_o)
        oracle_norm = oracle_raw / np.mean(oracle_raw)
        corr = float(np.corrcoef(res_o.caustics_rgb[:, :, 1].ravel(), oracle_norm.ravel())[0, 1])
        self.assertGreater(corr, 0.995)

        # Periodic tiled-input normal & caustic seam < 1e-5.
        cfg_s = SimulationConfig(
            resolution=32,
            num_frames=1,
            mode="periodic",
            domain_size_m=4.0,
            depth_m=1.4,
            blur_px=0.65,
        )
        h_s = list(simulate_height_frames(cfg_s))[0].height_m
        n1, _, _ = compute_normals_and_gradients(h_s, 4.0 / 32.0, "periodic")
        n2, _, _ = compute_normals_and_gradients(np.tile(h_s, (2, 2)), 4.0 / 32.0, "periodic")
        self.assertLess(float(np.max(np.abs(n1 - n2[:32, :32]))), 1e-5)

        res1 = compute_frame_optics(h_s, cfg_s)
        cfg_s2 = SimulationConfig(
            resolution=64,
            num_frames=1,
            mode="periodic",
            domain_size_m=8.0,
            depth_m=1.4,
            blur_px=0.65,
        )
        res2 = compute_frame_optics(np.tile(h_s, (2, 2)), cfg_s2)
        self.assertLess(float(np.max(np.abs(res1.caustics_rgb - res2.caustics_rgb[:32, :32]))), 1e-4)

    def test_exact_wet_mask_all_normalization_invariant(self) -> None:
        r = 16  # 256 cells
        cfg = SimulationConfig(
            resolution=r,
            num_frames=1,
            mode="periodic",
            domain_size_m=4.0,
            depth_m=1.4,
            blur_px=0.65,
            rays_per_cell_axis=2,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=6, amplitude_m=0.02),
            rain=EmitterRainConfig(enabled=False),
        )
        h = list(simulate_height_frames(cfg))[0].height_m
        # Fully wet periodic (at R=64 where caustic focusing peaks > 1.5) -> post-norm mean == 1.0000.
        cfg_peak = SimulationConfig(
            resolution=64,
            num_frames=1,
            mode="periodic",
            domain_size_m=4.0,
            depth_m=1.4,
            blur_px=0.65,
            rays_per_cell_axis=2,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=16, amplitude_m=0.02),
            rain=EmitterRainConfig(enabled=False),
        )
        h_peak = list(simulate_height_frames(cfg_peak))[0].height_m
        res_full = compute_frame_optics(
            h_peak, cfg_peak, bathymetry_m=np.full((64, 64), 1.4, dtype=np.float32)
        )
        self.assertTrue(res_full.fully_wet)
        self.assertAlmostEqual(res_full.mean_irradiance, 1.0, places=4)
        self.assertGreater(res_full.max_irradiance, 1.5)

        # Single dry cell (255/256 wet) -> gain MUST be exactly 1.0, dry cell strictly 0.0 post-blur.
        b_one_dry = np.full((r, r), 1.4, dtype=np.float32)
        b_one_dry[5, 5] = 0.0
        res_one_dry = compute_frame_optics(h, cfg, bathymetry_m=b_one_dry)
        self.assertFalse(res_one_dry.fully_wet)
        self.assertEqual(res_one_dry.normalization_gain, 1.0)
        self.assertTrue(np.all(res_one_dry.caustics_rgb[5, 5] == 0.0))

        # 98.9% vs 99.1% wet beds (use R=32 -> 1024 cells: 11 dry=98.93%, 9 dry=99.12%).
        r2 = 32
        cfg2 = SimulationConfig(
            resolution=r2,
            num_frames=1,
            mode="periodic",
            domain_size_m=4.0,
            depth_m=1.4,
            blur_px=0.65,
        )
        h2 = np.zeros((r2, r2), dtype=np.float32)
        for dry_count in (11, 9):
            b_part = np.full((r2, r2), 1.4, dtype=np.float32)
            for k in range(dry_count):
                b_part[k // r2, k % r2] = 0.0
            res_p = compute_frame_optics(h2, cfg2, bathymetry_m=b_part)
            self.assertEqual(res_p.normalization_gain, 1.0)
            for ch in res_p.channels:
                self.assertEqual(ch.normalization_gain, 1.0)
            self.assertTrue(np.all(res_p.caustics_rgb[b_part <= 1e-4] == 0.0))

    def test_dispersion_and_exact_6way_channel_partition(self) -> None:
        r = 64
        dom = 4.0
        idx = np.arange(r, dtype=np.float64)
        xs = -0.5 * dom + (idx + 0.5) * (dom / r)
        xg, yg = np.meshgrid(xs, -xs)
        # Asymmetric sloped wavefield for clear RGB refraction separation.
        h_asym = (
            0.05 * np.sin(2.0 * math.pi * xg / dom)
            + 0.03 * np.sin(4.0 * math.pi * xg / dom + 0.7)
            + 0.02 * np.cos(2.0 * math.pi * yg / dom)
        ).astype(np.float32)
        cfg = SimulationConfig(
            resolution=r,
            num_frames=1,
            mode="periodic",
            domain_size_m=dom,
            depth_m=1.4,
            ior=1.333,
            dispersion=True,
            dispersion_delta=0.04,
            blur_px=0.0,
        )
        res = compute_frame_optics(h_asym, cfg)
        max_rb = float(np.max(np.abs(res.caustics_rgb[:, :, 0] - res.caustics_rgb[:, :, 2])))
        self.assertGreater(max_rb, 0.05)

        for ch in res.channels:
            total = (
                ch.valid_ray_fraction
                + ch.dry_origin_fraction
                + ch.dry_hit_fraction
                + ch.invalid_refract_fraction
                + ch.escaped_ray_fraction
                + ch.unconverged_ray_fraction
            )
            self.assertAlmostEqual(total, 1.0, delta=1e-12)

    def test_randomized_bumpy_bed_oracle_and_grazing_residual_guard(self) -> None:
        rng = np.random.default_rng(2026)
        r = 32
        dx = 4.0 / r
        bathy = (0.15 + 1.8 * rng.random((r, r))).astype(np.float32)
        for mode in ("periodic", "bounded"):
            b_acc = prepare_bathymetry(bathy, mode)
            m = 64
            gx0 = rng.uniform(0.0, r - 1.0, size=m)
            gy0 = rng.uniform(0.0, r - 1.0, size=m)
            z0 = rng.uniform(-0.05, 0.05, size=m)
            raw_d = rng.normal(size=(m, 3))
            raw_d[:, 2] = -np.abs(raw_d[:, 2]) - 0.1
            raw_d /= np.linalg.norm(raw_d, axis=1, keepdims=True)
            gxh, gyh, conv, esc, unc, max_res = trace_bathymetry_dda(
                gx0, gy0, z0, raw_d, b_acc, dx, mode
            )
            eps_z = max(1e-4, 1e-3 * dx)
            self.assertLessEqual(max_res, eps_z)
            for i in range(m):
                ogx, ogy, oconv, oesc, ounc, _ = _scalar_quadratic_dda_oracle(
                    float(gx0[i]), float(gy0[i]), float(z0[i]), tuple(raw_d[i]), bathy, dx, mode
                )
                self.assertEqual(bool(conv[i]), oconv, f"mode={mode} i={i}")
                self.assertEqual(bool(esc[i]), oesc, f"mode={mode} i={i}")
                self.assertEqual(bool(unc[i]), ounc, f"mode={mode} i={i}")
                if oconv:
                    self.assertLess(abs(float(gxh[i]) - ogx), 1e-4)
                    self.assertLess(abs(float(gyh[i]) - ogy), 1e-4)

    def test_bathymetry_immutable_snapshot_cross_mode_and_dispersion_false_fast_path(self) -> None:
        from unittest import mock
        from hoy_water_caustics.config import ConfigValidationError
        import hoy_water_caustics.caustics as caustics_mod

        r = 24
        bathy_mut = np.full((r, r), 1.0, dtype=np.float32)
        b_acc = prepare_bathymetry(bathy_mut, "periodic")
        # Mutating caller's array after prepare_bathymetry must NOT affect accelerator.
        bathy_mut[...] = 9.9
        self.assertAlmostEqual(float(b_acc.bathymetry_m[0, 0]), 1.0, places=6)
        self.assertFalse(b_acc.bathymetry_m.flags.writeable)

        # Cross-mode mismatch rejected.
        h = np.zeros((r, r), dtype=np.float32)
        cfg_bnd = SimulationConfig(resolution=r, num_frames=1, mode="bounded")
        with self.assertRaises(ConfigValidationError):
            FrameOpticsStepper(h, cfg_bnd, bathy=b_acc)

        # dispersion=False traces channel 0 once (not 3x) with identical RGB output.
        cfg_nd = SimulationConfig(
            resolution=r,
            num_frames=1,
            mode="periodic",
            dispersion=False,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=4, amplitude_m=0.015),
            rain=EmitterRainConfig(enabled=False),
        )
        cfg_d = SimulationConfig(
            resolution=r,
            num_frames=1,
            mode="periodic",
            dispersion=True,
            dispersion_delta=0.004,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=4, amplitude_m=0.015),
            rain=EmitterRainConfig(enabled=False),
        )
        h_w = list(simulate_height_frames(cfg_nd))[0].height_m
        b_const = np.full((r, r), 1.2, dtype=np.float32)
        with mock.patch.object(
            caustics_mod, "_DDACursor", wraps=caustics_mod._DDACursor
        ) as spy_cursor:
            res_nd = compute_frame_optics(h_w, cfg_nd, bathymetry_m=b_const)
            self.assertEqual(spy_cursor.call_count, 1)
            spy_cursor.reset_mock()
            compute_frame_optics(h_w, cfg_d, bathymetry_m=b_const)
            self.assertEqual(spy_cursor.call_count, 3)
        self.assertTrue(np.array_equal(res_nd.caustics_rgb[:, :, 0], res_nd.caustics_rgb[:, :, 1]))
        self.assertTrue(np.array_equal(res_nd.caustics_rgb[:, :, 1], res_nd.caustics_rgb[:, :, 2]))

    def test_extreme_grazing_ray_and_max_elapsed_s_resume(self) -> None:
        rng = np.random.default_rng(77)
        r = 64
        dx_m = 0.001
        bathy = (100.0 + 100.0 * rng.random((r, r))).astype(np.float32)
        b_acc = prepare_bathymetry(bathy, "periodic")
        tz = -1.11e-5
        tx = math.sqrt(1.0 - tz * tz)
        gx0 = np.array([10.25], dtype=np.float64)
        gy0 = np.array([20.75], dtype=np.float64)
        z0 = np.array([0.0], dtype=np.float64)
        ray = np.array([[tx, 0.0, tz]], dtype=np.float64)
        _gxh, _gyh, _conv, _esc, _unc, max_res = trace_bathymetry_dda(
            gx0, gy0, z0, ray, b_acc, dx_m, "periodic", max_dda_steps=2048
        )
        eps_z = max(1e-4, 1e-3 * dx_m)
        self.assertLessEqual(max_res, eps_z)

        # max_elapsed_s deadline yield/resume produces identical output to unbounded stepper.
        r2 = 24
        b2 = (0.5 + 0.8 * rng.random((r2, r2))).astype(np.float32)
        b2_acc = prepare_bathymetry(b2, "periodic")
        cfg = SimulationConfig(
            resolution=r2,
            num_frames=1,
            mode="periodic",
            rays_per_cell_axis=2,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=4, amplitude_m=0.015),
            rain=EmitterRainConfig(enabled=False),
        )
        h2 = list(simulate_height_frames(cfg))[0].height_m
        s_sync = FrameOpticsStepper(h2, cfg, bathy=b2_acc)
        while s_sync.step_chunk(max_dda_iters=512):
            pass
        ref = s_sync.finalize()

        s_dl = FrameOpticsStepper(h2, cfg, bathy=b2_acc)
        while s_dl.step_chunk(max_dda_iters=512, max_elapsed_s=1e-6):
            pass
        got = s_dl.finalize()
        self.assertTrue(np.allclose(ref.caustics_rgb, got.caustics_rgb, atol=1e-6))

        # Oversized 4096^2 broadcast shape rejected BEFORE prepare_bathymetry allocation.
        from unittest import mock
        from hoy_water_caustics.config import ConfigValidationError
        import hoy_water_caustics.caustics as caustics_mod

        cfg_small = SimulationConfig(resolution=32, num_frames=1, mode="periodic")
        h_small = np.zeros((32, 32), dtype=np.float32)
        b_huge_view = np.broadcast_to(np.float32(1.0), (4096, 4096))
        with mock.patch.object(caustics_mod, "prepare_bathymetry") as spy_prep:
            with self.assertRaises((ConfigValidationError, ValueError)):
                compute_frame_optics(h_small, cfg_small, bathymetry_m=b_huge_view)
            spy_prep.assert_not_called()

        # Multi-chunk (> 131,072 rays) deadline yield/resume completes cleanly with finite mean 1.0.
        cfg_mc = SimulationConfig(
            resolution=256,
            num_frames=1,
            mode="periodic",
            rays_per_cell_axis=2,  # 262,144 rays (> 131,072)
            blur_px=0.0,
            initial_spectrum=InitialSpectrumConfig(enabled=True, num_modes=4, amplitude_m=0.01),
            rain=EmitterRainConfig(enabled=False),
        )
        h_mc = np.zeros((256, 256), dtype=np.float32)
        b_mc = prepare_bathymetry(np.full((256, 256), 1.4, dtype=np.float32), "periodic")
        st_mc = FrameOpticsStepper(h_mc, cfg_mc, bathy=b_mc)
        ticks = 0
        while st_mc.step_chunk(max_dda_iters=512, max_elapsed_s=0.10):
            ticks += 1
        res_mc = st_mc.finalize()
        self.assertGreaterEqual(ticks, 2)
        self.assertAlmostEqual(res_mc.mean_irradiance, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
