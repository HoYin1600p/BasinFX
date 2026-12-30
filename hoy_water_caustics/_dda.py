"""Resumable 2D hierarchical DDA tracer for bilinear bathymetry heightfields."""

from __future__ import annotations

import math
import time

import numpy as np

from ._splat import bilinear_sample_2d
from .config import MAX_DDA_STEPS

__all__ = ["_DDACursor"]

_TILE_CLEARANCE_EPS: float = 1e-4
_VERTICAL_EPS: float = 1e-15
_MIN_NEG_TZ: float = 1e-5
_PARAM_WINDOW_EPS: float = 1e-12


def _solve_cell_segment_roots(
    qa: np.ndarray,
    qb: np.ndarray,
    qc: np.ndarray,
    seg_len: np.ndarray,
    eps_z: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve g(w) = qa*w^2 + qb*w + qc == 0 on w in [0, 1] with strict branch split.

    - Quadratic branch: genuinely negative discriminant yields ZERO roots (no linear fallback).
    - Linear branch: solves -qc/qb when |qb| is non-negligible.
    - Constant branch: accepts w=0 only when |qc| <= eps_z (coincident segment).
    Returns (hit_mask, hit_s) where hit_s = w * seg_len.
    """
    n = qa.shape[0]
    hit_mask = np.zeros(n, dtype=bool)
    hit_w = np.full(n, np.inf, dtype=np.float64)

    qscale = np.maximum(np.maximum(np.abs(qa), np.abs(qb)), np.maximum(np.abs(qc), 1e-30))
    is_quad = np.abs(qa) > (1e-14 * qscale)

    # ---- Quadratic branch (no linear fallback on negative discriminant) ----
    if np.any(is_quad):
        idx_q = np.nonzero(is_quad)[0]
        a = qa[idx_q]
        b = qb[idx_q]
        c = qc[idx_q]
        disc = b * b - 4.0 * a * c
        pos_disc = disc >= 0.0
        if np.any(pos_disc):
            sub = idx_q[pos_disc]
            a_p = a[pos_disc]
            b_p = b[pos_disc]
            c_p = c[pos_disc]
            sq = np.sqrt(disc[pos_disc])
            q_val = np.where(b_p >= 0.0, -0.5 * (b_p + sq), -0.5 * (b_p - sq))
            w1 = np.where(a_p != 0.0, q_val / a_p, np.inf)
            w2 = np.where(q_val != 0.0, c_p / q_val, np.inf)

            best_w = np.full(sub.shape[0], np.inf, dtype=np.float64)
            for cand in (w1, w2):
                in_win = np.isfinite(cand) & (cand >= -_PARAM_WINDOW_EPS) & (cand <= 1.0 + _PARAM_WINDOW_EPS)
                if np.any(in_win):
                    w_clamped = np.clip(cand[in_win], 0.0, 1.0)
                    res = np.abs((a_p[in_win] * w_clamped + b_p[in_win]) * w_clamped + c_p[in_win])
                    ok = res <= eps_z
                    if np.any(ok):
                        loc = np.nonzero(in_win)[0][ok]
                        w_ok = w_clamped[ok]
                        best_w[loc] = np.minimum(best_w[loc], w_ok)

            found = np.isfinite(best_w)
            if np.any(found):
                hit_idx = sub[found]
                hit_mask[hit_idx] = True
                hit_w[hit_idx] = best_w[found]

    # ---- Linear & constant branches ----
    not_quad = ~is_quad
    if np.any(not_quad):
        idx_l = np.nonzero(not_quad)[0]
        b = qb[idx_l]
        c = qc[idx_l]
        scale_l = qscale[idx_l]
        is_lin = np.abs(b) > (1e-14 * scale_l)

        if np.any(is_lin):
            sub_l = idx_l[is_lin]
            b_l = b[is_lin]
            c_l = c[is_lin]
            w_lin = -c_l / b_l
            in_win = np.isfinite(w_lin) & (w_lin >= -_PARAM_WINDOW_EPS) & (w_lin <= 1.0 + _PARAM_WINDOW_EPS)
            if np.any(in_win):
                loc = np.nonzero(in_win)[0]
                w_clamped = np.clip(w_lin[loc], 0.0, 1.0)
                res = np.abs(b_l[loc] * w_clamped + c_l[loc])
                ok = res <= eps_z
                if np.any(ok):
                    hit_idx = sub_l[loc[ok]]
                    hit_mask[hit_idx] = True
                    hit_w[hit_idx] = w_clamped[ok]

        is_const = ~is_lin
        if np.any(is_const):
            sub_c = idx_l[is_const]
            ok_c = np.abs(c[is_const]) <= eps_z
            if np.any(ok_c):
                hit_idx = sub_c[ok_c]
                hit_mask[hit_idx] = True
                hit_w[hit_idx] = 0.0

    hit_s = np.where(hit_mask, hit_w * seg_len, np.nan)
    return hit_mask, hit_s


def _init_cell_and_next_t(
    gx: np.ndarray,
    gy: np.ndarray,
    tau_cur: np.ndarray,
    gxd: np.ndarray,
    gyd: np.ndarray,
    step_x: np.ndarray,
    step_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute fine integer cell indices (i, j) and next X/Y grid-line tau values.

    Handles exact grid-line starts moving negatively: i = floor(gx) - 1.
    """
    fx = np.floor(gx)
    fy = np.floor(gy)
    i = fx.astype(np.int64)
    j = fy.astype(np.int64)

    on_line_x = (gxd < 0.0) & (gx == fx)
    on_line_y = (gyd < 0.0) & (gy == fy)
    i = np.where(on_line_x, i - 1, i)
    j = np.where(on_line_y, j - 1, j)

    t_next_x = np.full(gx.shape[0], np.inf, dtype=np.float64)
    t_next_y = np.full(gy.shape[0], np.inf, dtype=np.float64)

    px = gxd > 0.0
    nx = gxd < 0.0
    t_next_x = np.where(px, tau_cur + ((i.astype(np.float64) + 1.0) - gx) / np.where(px, gxd, 1.0), t_next_x)
    t_next_x = np.where(nx, tau_cur + (i.astype(np.float64) - gx) / np.where(nx, gxd, -1.0), t_next_x)

    py = gyd > 0.0
    ny = gyd < 0.0
    t_next_y = np.where(py, tau_cur + ((j.astype(np.float64) + 1.0) - gy) / np.where(py, gyd, 1.0), t_next_y)
    t_next_y = np.where(ny, tau_cur + (j.astype(np.float64) - gy) / np.where(ny, gyd, -1.0), t_next_y)

    # Guard against tiny negative roundoff keeping monotonicity.
    t_next_x = np.where(np.isfinite(t_next_x), np.maximum(t_next_x, tau_cur), np.inf)
    t_next_y = np.where(np.isfinite(t_next_y), np.maximum(t_next_y, tau_cur), np.inf)
    return i, j, t_next_x, t_next_y


def _compute_domain_exit(
    gx0: np.ndarray,
    gy0: np.ndarray,
    gxd: np.ndarray,
    gyd: np.ndarray,
    r: int,
    mode: str,
) -> np.ndarray:
    if mode == "periodic":
        return np.full(gx0.shape[0], np.inf, dtype=np.float64)

    lo = -0.5
    hi = float(r) - 0.5
    tx_exit = np.full(gx0.shape[0], np.inf, dtype=np.float64)
    ty_exit = np.full(gx0.shape[0], np.inf, dtype=np.float64)

    px = gxd > 0.0
    nx = gxd < 0.0
    tx_exit = np.where(px, (hi - gx0) / np.where(px, gxd, 1.0), tx_exit)
    tx_exit = np.where(nx, (lo - gx0) / np.where(nx, gxd, -1.0), tx_exit)

    py = gyd > 0.0
    ny = gyd < 0.0
    ty_exit = np.where(py, (hi - gy0) / np.where(py, gyd, 1.0), ty_exit)
    ty_exit = np.where(ny, (lo - gy0) / np.where(ny, gyd, -1.0), ty_exit)

    return np.maximum(0.0, np.minimum(tx_exit, ty_exit))


def _tile_bounds_and_index(
    gx: np.ndarray,
    gy: np.ndarray,
    gxd: np.ndarray,
    gyd: np.ndarray,
    r: int,
    tile_size: int,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (tx_idx, ty_idx, x_lo, x_hi, y_lo, y_hi) in unwrapped grid coordinates."""
    fx = np.floor(gx)
    fy = np.floor(gy)
    i = fx.astype(np.int64)
    j = fy.astype(np.int64)
    i = np.where((gxd < 0.0) & (gx == fx), i - 1, i)
    j = np.where((gyd < 0.0) & (gy == fy), j - 1, j)

    if mode == "periodic":
        i_w = i % r
        j_w = j % r
        i_base = i - i_w
        j_base = j - j_w
        tx = i_w // tile_size
        ty = j_w // tile_size
        x_lo = (i_base + tx * tile_size).astype(np.float64)
        x_hi = (i_base + np.minimum((tx + 1) * tile_size, r)).astype(np.float64)
        y_lo = (j_base + ty * tile_size).astype(np.float64)
        y_hi = (j_base + np.minimum((ty + 1) * tile_size, r)).astype(np.float64)
    else:
        max_tx = (r - 1) // tile_size
        max_ty = (r - 1) // tile_size
        tx = np.clip(i // tile_size, 0, max_tx)
        ty = np.clip(j // tile_size, 0, max_ty)
        # Expand outer bounded tiles to include the [-0.5, 0) and [R-1, R-0.5] half-pixel strip.
        x_lo = np.where(tx == 0, -0.5, (tx * tile_size).astype(np.float64))
        x_hi = np.where(tx == max_tx, float(r) - 0.5, ((tx + 1) * tile_size).astype(np.float64))
        y_lo = np.where(ty == 0, -0.5, (ty * tile_size).astype(np.float64))
        y_hi = np.where(ty == max_ty, float(r) - 0.5, ((ty + 1) * tile_size).astype(np.float64))
    return tx, ty, x_lo, x_hi, y_lo, y_hi


class _DDACursor:
    """Shared resumable cursor driving both trace_bathymetry_dda and FrameOpticsStepper."""

    def __init__(
        self,
        gx0: np.ndarray,
        gy0: np.ndarray,
        z0: np.ndarray,
        ray_dir: np.ndarray,
        bathymetry_m: np.ndarray,
        tile_min_depth_m: np.ndarray,
        tile_size: int,
        min_depth_m: float,
        max_depth_m: float,
        dx_m: float,
        mode: str,
        *,
        max_dda_steps: int = MAX_DDA_STEPS,
        use_acceleration: bool = True,
    ) -> None:
        m = gx0.shape[0]
        self._m = m
        self._r = int(bathymetry_m.shape[0])
        self._depth = bathymetry_m
        self._tile_min = tile_min_depth_m
        self._tile_size = int(tile_size)
        self._max_tx = int(tile_min_depth_m.shape[1]) - 1
        self._max_ty = int(tile_min_depth_m.shape[0]) - 1
        self._min_depth = float(min_depth_m)
        self._max_depth = float(max_depth_m)
        self._dx = float(dx_m)
        self._mode = mode
        self._max_dda_steps = int(max_dda_steps)
        self._use_accel = bool(use_acceleration)
        self._eps_z = max(1e-4, 1e-3 * self._dx)

        self.gx0 = np.asarray(gx0, dtype=np.float64)
        self.gy0 = np.asarray(gy0, dtype=np.float64)
        self.z0 = np.asarray(z0, dtype=np.float64)
        self.ray_dir = np.asarray(ray_dir, dtype=np.float64)

        self.gx_hit = np.full(m, np.nan, dtype=np.float64)
        self.gy_hit = np.full(m, np.nan, dtype=np.float64)
        self.converged_mask = np.zeros(m, dtype=bool)
        self.escaped_mask = np.zeros(m, dtype=bool)
        self.unconverged_mask = np.zeros(m, dtype=bool)
        self._max_residual_m = 0.0

        self.coarse_steps = np.zeros(m, dtype=np.int64)
        self.fine_steps = np.zeros(m, dtype=np.int64)

        if m == 0:
            self._active = np.empty(0, dtype=np.int64)
            self._done = True
            return

        tx = self.ray_dir[:, 0]
        ty = self.ray_dir[:, 1]
        tz = self.ray_dir[:, 2]
        self._tz = tz
        self._gxd = tx / self._dx
        self._gyd = -ty / self._dx

        # Per-ray geometric vertical termination ceiling (never chunk-coupled).
        self._tau_max_ray = (self._max_depth + np.maximum(0.0, self.z0)) / np.maximum(-tz, _MIN_NEG_TZ) + 1e-3
        self._tau_domain_exit = _compute_domain_exit(self.gx0, self.gy0, self._gxd, self._gyd, self._r, mode)

        # Solve vertical rays directly in closed form.
        is_vert = (np.abs(self._gxd) <= _VERTICAL_EPS) & (np.abs(self._gyd) <= _VERTICAL_EPS)
        if np.any(is_vert):
            v_idx = np.nonzero(is_vert)[0]
            d_orig = bilinear_sample_2d(self._depth, self.gx0[v_idx], self.gy0[v_idx], self._mode)
            tau_v = (-d_orig - self.z0[v_idx]) / tz[v_idx]
            tau_v = np.where((tau_v < 0.0) & (tau_v >= -1e-12), 0.0, tau_v)
            res_v = np.abs(self.z0[v_idx] + tau_v * tz[v_idx] + d_orig)
            ok_v = (tau_v >= 0.0) & (tau_v <= self._tau_max_ray[v_idx]) & (res_v <= self._eps_z)
            if np.any(ok_v):
                hit_v = v_idx[ok_v]
                self.gx_hit[hit_v] = self.gx0[hit_v]
                self.gy_hit[hit_v] = self.gy0[hit_v]
                self.converged_mask[hit_v] = True
                self._max_residual_m = max(self._max_residual_m, float(np.max(res_v[ok_v])))
            bad_v = v_idx[~ok_v]
            if bad_v.size > 0:
                self.unconverged_mask[bad_v] = True

        # Initialize remaining non-vertical rays.
        non_vert = np.nonzero(~is_vert)[0]
        self._active = non_vert
        if non_vert.size == 0:
            self._done = True
            return

        self._step_x = np.where(self._gxd > 0.0, 1, np.where(self._gxd < 0.0, -1, 0)).astype(np.int64)
        self._step_y = np.where(self._gyd > 0.0, 1, np.where(self._gyd < 0.0, -1, 0)).astype(np.int64)
        self._t_delta_x = np.where(self._gxd != 0.0, 1.0 / np.abs(np.where(self._gxd != 0.0, self._gxd, 1.0)), np.inf)
        self._t_delta_y = np.where(self._gyd != 0.0, 1.0 / np.abs(np.where(self._gyd != 0.0, self._gyd, 1.0)), np.inf)

        self._tau_cur = np.zeros(m, dtype=np.float64)
        if self._use_accel and self._min_depth >= 0.05:
            tau_fast = np.maximum(0.0, (-self._min_depth - self.z0[non_vert]) / tz[non_vert] - 1e-6)
            tau_fast = np.minimum(tau_fast, self._tau_domain_exit[non_vert])
            tau_fast = np.minimum(tau_fast, self._tau_max_ray[non_vert])
            self._tau_cur[non_vert] = tau_fast

        self._in_coarse = np.zeros(m, dtype=bool)
        if self._use_accel:
            self._in_coarse[non_vert] = True

        self._cell_i = np.zeros(m, dtype=np.int64)
        self._cell_j = np.zeros(m, dtype=np.int64)
        self._t_next_x = np.full(m, np.inf, dtype=np.float64)
        self._t_next_y = np.full(m, np.inf, dtype=np.float64)
        self._fine_x_lo = np.full(m, -np.inf, dtype=np.float64)
        self._fine_x_hi = np.full(m, np.inf, dtype=np.float64)
        self._fine_y_lo = np.full(m, -np.inf, dtype=np.float64)
        self._fine_y_hi = np.full(m, np.inf, dtype=np.float64)

        if not self._use_accel:
            self._enter_fine(non_vert)

        self._done = False

    def _enter_fine(self, idx: np.ndarray) -> None:
        if idx.size == 0:
            return
        tau_c = self._tau_cur[idx]
        gxd = self._gxd[idx]
        gyd = self._gyd[idx]
        gx = self.gx0[idx] + tau_c * gxd
        gy = self.gy0[idx] + tau_c * gyd
        ci, cj, tnx, tny = _init_cell_and_next_t(
            gx, gy, tau_c, gxd, gyd, self._step_x[idx], self._step_y[idx]
        )
        self._cell_i[idx] = ci
        self._cell_j[idx] = cj
        self._t_next_x[idx] = tnx
        self._t_next_y[idx] = tny
        self._in_coarse[idx] = False
        if self._use_accel:
            _tx, _ty, x_lo, x_hi, y_lo, y_hi = _tile_bounds_and_index(
                gx, gy, gxd, gyd, self._r, self._tile_size, self._mode
            )
            self._fine_x_lo[idx] = np.floor(x_lo)
            self._fine_x_hi[idx] = x_hi
            self._fine_y_lo[idx] = np.floor(y_lo)
            self._fine_y_hi[idx] = y_hi

    def _sample_cell_corners(
        self,
        ci: np.ndarray,
        cj: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r = self._r
        if self._mode == "periodic":
            i0 = ci % r
            i1 = (ci + 1) % r
            j0 = cj % r
            j1 = (cj + 1) % r
        else:
            i0 = np.clip(ci, 0, r - 1)
            i1 = np.clip(ci + 1, 0, r - 1)
            j0 = np.clip(cj, 0, r - 1)
            j1 = np.clip(cj + 1, 0, r - 1)
        d00 = self._depth[j0, i0].astype(np.float64, copy=False)
        d10 = self._depth[j0, i1].astype(np.float64, copy=False)
        d01 = self._depth[j1, i0].astype(np.float64, copy=False)
        d11 = self._depth[j1, i1].astype(np.float64, copy=False)
        return d00, d10, d01, d11

    @property
    def done(self) -> bool:
        return self._done

    def step(self, max_iters: int, *, deadline: float | None = None) -> bool:
        """Advance up to max_iters DDA iterations (optionally yielding at deadline).

        Returns True while work remains.
        """
        if self._done:
            return False
        budget = max(1, int(max_iters))

        for _ in range(budget):
            act = self._active
            if act.size == 0:
                self._done = True
                return False

            # First retire rays already past domain exit, tau_max_ray, or step budget.
            tau_c = self._tau_cur[act]
            total_steps = self.coarse_steps[act] + self.fine_steps[act]
            if self._mode == "bounded":
                esc = tau_c >= self._tau_domain_exit[act]
                if np.any(esc):
                    self.escaped_mask[act[esc]] = True
                    act = act[~esc]
                    if act.size == 0:
                        self._active = act
                        self._done = True
                        return False
                    tau_c = self._tau_cur[act]
                    total_steps = self.coarse_steps[act] + self.fine_steps[act]

            over = (tau_c > self._tau_max_ray[act]) | (total_steps >= self._max_dda_steps)
            if np.any(over):
                self.unconverged_mask[act[over]] = True
                act = act[~over]
                if act.size == 0:
                    self._active = act
                    self._done = True
                    return False

            # ---- Coarse 16x16 tile skipping ----
            in_c = self._in_coarse[act]
            if np.any(in_c):
                c_idx = act[in_c]
                c_tau = self._tau_cur[c_idx]
                c_gxd = self._gxd[c_idx]
                c_gyd = self._gyd[c_idx]
                c_gx = self.gx0[c_idx] + c_tau * c_gxd
                c_gy = self.gy0[c_idx] + c_tau * c_gyd

                tx, ty, x_lo, x_hi, y_lo, y_hi = _tile_bounds_and_index(
                    c_gx, c_gy, c_gxd, c_gyd, self._r, self._tile_size, self._mode
                )
                tx_c = np.clip(tx, 0, self._max_tx)
                ty_c = np.clip(ty, 0, self._max_ty)

                t_ex_x = np.full(c_idx.shape[0], np.inf, dtype=np.float64)
                t_ex_y = np.full(c_idx.shape[0], np.inf, dtype=np.float64)
                px = c_gxd > 0.0
                nx = c_gxd < 0.0
                t_ex_x = np.where(px, c_tau + (x_hi - c_gx) / np.where(px, c_gxd, 1.0), t_ex_x)
                t_ex_x = np.where(nx, c_tau + (x_lo - c_gx) / np.where(nx, c_gxd, -1.0), t_ex_x)
                py = c_gyd > 0.0
                ny = c_gyd < 0.0
                t_ex_y = np.where(py, c_tau + (y_hi - c_gy) / np.where(py, c_gyd, 1.0), t_ex_y)
                t_ex_y = np.where(ny, c_tau + (y_lo - c_gy) / np.where(ny, c_gyd, -1.0), t_ex_y)

                tau_tile_exit = np.maximum(c_tau, np.minimum(t_ex_x, t_ex_y))
                tau_exit_clamped = np.minimum(
                    tau_tile_exit,
                    np.minimum(self._tau_max_ray[c_idx], self._tau_domain_exit[c_idx]),
                )
                tile_min = self._tile_min[ty_c, tx_c].astype(np.float64, copy=False)
                clearance = self.z0[c_idx] + tau_exit_clamped * self._tz[c_idx] + tile_min
                can_skip = clearance > _TILE_CLEARANCE_EPS

                if np.any(can_skip):
                    skip_idx = c_idx[can_skip]
                    skip_exit = tau_tile_exit[can_skip]
                    self.coarse_steps[skip_idx] += 1
                    self._tau_cur[skip_idx] = skip_exit
                    # Advance epsilon past exact boundary only if moving into next tile;
                    # _tile_bounds_and_index already picks next tile on exact negative line.
                    # Handle rays that stopped at finite tile exit on positive line cleanly.
                    still_same = skip_exit == c_tau[can_skip]
                    if np.any(still_same):
                        # Cannot make zero-length coarse skip; descend to fine mode instead.
                        self._enter_fine(skip_idx[still_same])

                descend = ~can_skip
                if np.any(descend):
                    self._enter_fine(c_idx[descend])

            # ---- Fine 1x1 cell quadratic DDA ----
            f_idx = act[~self._in_coarse[act]]
            if f_idx.size > 0:
                tau_a = self._tau_cur[f_idx]
                tnx = self._t_next_x[f_idx]
                tny = self._t_next_y[f_idx]

                eps_tie = 1e-12 * np.maximum(1.0, np.maximum(np.abs(tnx), np.abs(tny)))
                is_tie = np.abs(tnx - tny) <= eps_tie
                adv_x = is_tie | (tnx < tny)
                adv_y = is_tie | (tny < tnx)
                tau_exit = np.where(is_tie, np.minimum(tnx, tny), np.where(tnx < tny, tnx, tny))
                seg_end = np.minimum(tau_exit, np.minimum(self._tau_max_ray[f_idx], self._tau_domain_exit[f_idx]))
                seg_len = np.maximum(0.0, seg_end - tau_a)

                gxd = self._gxd[f_idx]
                gyd = self._gyd[f_idx]
                tz = self._tz[f_idx]
                ci = self._cell_i[f_idx]
                cj = self._cell_j[f_idx]

                d00, d10, d01, d11 = self._sample_cell_corners(ci, cj)
                u0 = self.gx0[f_idx] + tau_a * gxd - ci.astype(np.float64)
                v0 = self.gy0[f_idx] + tau_a * gyd - cj.astype(np.float64)

                a00 = d00
                a10 = d10 - d00
                a01 = d01 - d00
                a11 = d00 - d10 - d01 + d11

                qa = (a11 * gxd * gyd) * (seg_len * seg_len)
                qb = (tz + a10 * gxd + a01 * gyd + a11 * (u0 * gyd + v0 * gxd)) * seg_len
                qc = (self.z0[f_idx] + tau_a * tz) + a00 + a10 * u0 + a01 * v0 + a11 * u0 * v0

                hit_local, hit_s = _solve_cell_segment_roots(qa, qb, qc, seg_len, self._eps_z)

                accepted_local = np.zeros(f_idx.shape[0], dtype=bool)
                if np.any(hit_local):
                    cand_pos = np.nonzero(hit_local)[0]
                    h_idx_cand = f_idx[cand_pos]
                    tau_h_cand = tau_a[cand_pos] + hit_s[cand_pos]
                    gx_h_cand = self.gx0[h_idx_cand] + tau_h_cand * self._gxd[h_idx_cand]
                    gy_h_cand = self.gy0[h_idx_cand] + tau_h_cand * self._gyd[h_idx_cand]
                    d_hit = bilinear_sample_2d(self._depth, gx_h_cand, gy_h_cand, self._mode)
                    res_true = np.abs(self.z0[h_idx_cand] + tau_h_cand * self._tz[h_idx_cand] + d_hit)
                    ok_true = np.isfinite(res_true) & (res_true <= self._eps_z)
                    if np.any(ok_true):
                        ok_pos = cand_pos[ok_true]
                        accepted_local[ok_pos] = True
                        h_idx = h_idx_cand[ok_true]
                        self.gx_hit[h_idx] = gx_h_cand[ok_true]
                        self.gy_hit[h_idx] = gy_h_cand[ok_true]
                        self.converged_mask[h_idx] = True
                        self._max_residual_m = max(self._max_residual_m, float(np.max(res_true[ok_true])))

                miss_local = ~accepted_local
                if np.any(miss_local):
                    m_idx = f_idx[miss_local]
                    m_exit = tau_exit[miss_local]
                    self.fine_steps[m_idx] += 1
                    self._tau_cur[m_idx] = m_exit

                    m_ax = adv_x[miss_local]
                    m_ay = adv_y[miss_local]
                    new_ci = np.where(m_ax, self._cell_i[m_idx] + self._step_x[m_idx], self._cell_i[m_idx])
                    new_cj = np.where(m_ay, self._cell_j[m_idx] + self._step_y[m_idx], self._cell_j[m_idx])
                    self._cell_i[m_idx] = new_ci
                    self._cell_j[m_idx] = new_cj
                    self._t_next_x[m_idx] = np.where(
                        m_ax, self._t_next_x[m_idx] + self._t_delta_x[m_idx], self._t_next_x[m_idx]
                    )
                    self._t_next_y[m_idx] = np.where(
                        m_ay, self._t_next_y[m_idx] + self._t_delta_y[m_idx], self._t_next_y[m_idx]
                    )

                    if self._use_accel:
                        out_tile = (
                            (new_ci < self._fine_x_lo[m_idx])
                            | (new_ci >= self._fine_x_hi[m_idx])
                            | (new_cj < self._fine_y_lo[m_idx])
                            | (new_cj >= self._fine_y_hi[m_idx])
                        )
                        if np.any(out_tile):
                            self._in_coarse[m_idx[out_tile]] = True

            # Keep only unresolved rays in active set.
            unresolved = ~(
                self.converged_mask[act]
                | self.escaped_mask[act]
                | self.unconverged_mask[act]
            )
            self._active = act[unresolved]
            if deadline is not None and self._active.size > 0 and time.perf_counter() >= deadline:
                return True

        if self._active.size == 0:
            self._done = True
            return False
        return True

    def results(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        return (
            self.gx_hit,
            self.gy_hit,
            self.converged_mask,
            self.escaped_mask,
            self.unconverged_mask,
            self._max_residual_m,
        )
