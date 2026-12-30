"""Unit and CLI tests for non-planar water surface reference support."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

import numpy as np

from hoy_water_caustics import (
    ConfigValidationError,
    ExrIOError,
    OutputDirectoryUnsafeError,
    SimulationConfig,
    compute_frame_optics,
    decode_opengl_normal,
)
from hoy_water_caustics import cli
from hoy_water_caustics._manifest import (
    SURFACE_HEIGHT_FILENAME,
    derive_canonical_sequence_files,
    read_and_validate_manifest_file,
    validate_existing_manifest,
    write_json_atomic,
)
from hoy_water_caustics.exr_io import (
    BakeSession,
    load_surface_height_exr,
    read_exr,
    write_exr,
)


def _grid_xy(resolution: int, domain_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel-center world (x, y) coordinates matching grid convention."""
    dx = domain_size_m / float(resolution)
    xs = -0.5 * domain_size_m + (np.arange(resolution, dtype=np.float64) + 0.5) * dx
    ys = 0.5 * domain_size_m - (np.arange(resolution, dtype=np.float64) + 0.5) * dx
    xx, yy = np.meshgrid(xs, ys)
    return xx, yy


class TestNonPlanarSurface(unittest.TestCase):
    def test_sloped_plane_normal_and_snell_shift(self) -> None:
        res = 64
        domain_l = 4.0
        depth = 1.4
        slope = 0.25
        ior = 1.333
        xx, _yy = _grid_xy(res, domain_l)
        z_surf = (slope * xx).astype(np.float32)
        eta = np.zeros((res, res), dtype=np.float32)

        cfg = SimulationConfig(
            resolution=res,
            num_frames=1,
            mode="bounded",
            domain_size_m=domain_l,
            depth_m=depth,
            ior=ior,
            rays_per_cell_axis=2,
            dispersion=False,
            sun_dir=(0.0, 0.0, -1.0),
            blur_px=0.5,
        )
        result = compute_frame_optics(eta, cfg, surface_height_m=z_surf)

        self.assertTrue(bool(np.all(np.isfinite(result.normal_exr))))
        self.assertTrue(bool(np.all(np.isfinite(result.caustics_rgb))))

        # Both interior AND bounded border unit normals must match exact full slope.
        inv_len = 1.0 / math.sqrt(1.0 + slope * slope)
        expected_n = np.array([-slope * inv_len, 0.0, inv_len], dtype=np.float64)
        decoded = decode_opengl_normal(result.normal_exr)
        max_err = float(np.max(np.abs(decoded.astype(np.float64) - expected_n)))
        self.assertLess(max_err, 1e-4, f"Sloped normal max error (incl. borders)={max_err}")

        # Verify analytic Snell horizontal refraction shift for vertical sun onto sloped plane.
        # Normal n = (-s, 0, 1)/L, incident i = (0, 0, -1).
        # cos_i = 1 / L, eta_r = 1 / ior.
        n_x, n_z = expected_n[0], expected_n[2]
        cos_i = n_z
        eta_r = 1.0 / ior
        k = 1.0 - eta_r * eta_r * (1.0 - cos_i * cos_i)
        coeff = eta_r * cos_i - math.sqrt(k)
        tx = coeff * n_x
        tz = -eta_r + coeff * n_z
        self.assertLess(tz, 0.0)
        # At center x=0 (z_surf=0), ray travels distance depth down to z=-depth, shifting by dx_hit.
        dx_hit_center = (depth / (-tz)) * tx
        self.assertGreater(abs(dx_hit_center), 0.05)

        # Check edge shadow/shift and direct isolated-bump peak shift against analytic Snell law.
        dx_m = domain_l / float(res)
        green = result.caustics_rgb[:, :, 1].astype(np.float64)
        # Left edge loses refracted rays toward +X while right edge stays lit (or vice versa).
        left_edge = float(np.mean(green[8:-8, :2]))
        right_edge = float(np.mean(green[8:-8, -2:]))
        if dx_hit_center > 0.0:
            self.assertLess(left_edge, right_edge - 0.1)
        else:
            self.assertGreater(left_edge, right_edge + 0.1)

        # Direct ray-offset check using an isolated bright bump at center (x=0).
        bump = (0.015 * np.exp(-((xx - 0.0) ** 2 + (_yy - 0.0) ** 2) / (0.25 ** 2))).astype(np.float32)
        res_slope = compute_frame_optics(bump, cfg, surface_height_m=z_surf)
        res_flat = compute_frame_optics(bump, cfg)
        diff_s = res_slope.caustics_rgb[:, :, 1].astype(np.float64) - green
        diff_f = res_flat.caustics_rgb[:, :, 1].astype(np.float64) - 1.0
        peak_s = float(xx[np.unravel_index(int(np.argmax(diff_s)), diff_s.shape)])
        peak_f = float(xx[np.unravel_index(int(np.argmax(diff_f)), diff_f.shape)])
        measured_shift = peak_s - peak_f
        self.assertAlmostEqual(measured_shift, dx_hit_center, delta=2.5 * dx_m)

    def test_curved_periodic_swell_focuses_with_zero_ripples(self) -> None:
        res = 64
        domain_l = 4.0
        xx, _yy = _grid_xy(res, domain_l)
        z_surf = (0.08 * np.cos(4.0 * math.pi * xx / domain_l)).astype(np.float32)
        eta = np.zeros((res, res), dtype=np.float32)

        cfg = SimulationConfig(
            resolution=res,
            num_frames=1,
            mode="periodic",
            domain_size_m=domain_l,
            depth_m=1.4,
            ior=1.333,
            rays_per_cell_axis=2,
            dispersion=False,
            sun_dir=(0.0, 0.0, -1.0),
            blur_px=0.5,
        )
        result = compute_frame_optics(eta, cfg, surface_height_m=z_surf)
        green = result.caustics_rgb[:, :, 1].astype(np.float64)

        self.assertTrue(bool(np.all(np.isfinite(green))))
        self.assertGreater(float(np.max(green)), 1.3)
        self.assertAlmostEqual(float(np.mean(green)), 1.0, delta=0.01)

        # Verify periodic seam continuity on both X and Y borders.
        dx_m = domain_l / float(res)
        # Adjacent cells across periodic seam differ by at most 1 cell step (not wrap discontinuity).
        seam_y = float(np.max(np.abs(green[0, :] - green[-1, :])))
        self.assertLess(seam_y, 1e-5, f"Y periodic seam={seam_y}")
        # X wave is cosine-periodic and symmetric across x = -L/2, so cols 0 and -1 match directly.
        seam_x_wrap = float(np.max(np.abs(green[:, 0] - green[:, -1])))
        self.assertLess(seam_x_wrap, 1e-4, f"X periodic seam={seam_x_wrap}")

    def test_sloped_river_with_matching_bathymetry_and_dry_bank(self) -> None:
        res = 64
        domain_l = 4.0
        xx, yy = _grid_xy(res, domain_l)
        # Sloped water surface descending along +X.
        z_surf = (-0.15 * xx).astype(np.float32)
        # Matching river bed keeping column depth ~1.0 m for y <= 0.8 m, rising dry bank for y > 0.8 m.
        bathy_wet = 1.0 - z_surf.astype(np.float64)
        bank = np.maximum(0.0, (yy - 0.8) * 2.0)
        bathy = np.maximum(0.0, bathy_wet - bank).astype(np.float32)
        eta = np.zeros((res, res), dtype=np.float32)

        cfg = SimulationConfig(
            resolution=res,
            num_frames=1,
            mode="bounded",
            domain_size_m=domain_l,
            depth_m=1.4,
            ior=1.333,
            rays_per_cell_axis=2,
            dispersion=False,
            sun_dir=(0.0, 0.0, -1.0),
            blur_px=0.5,
        )
        result = compute_frame_optics(eta, cfg, bathymetry_m=bathy, surface_height_m=z_surf)

        self.assertFalse(result.fully_wet)
        self.assertLess(result.bathymetry_max_residual_m, 1e-3)
        self.assertEqual(result.max_unconverged_ray_fraction, 0.0)
        self.assertTrue(bool(np.all(np.isfinite(result.caustics_rgb))))

        col_depth = bathy.astype(np.float64) + z_surf.astype(np.float64)
        dry_mask = col_depth <= 1e-4
        wet_mask = col_depth > 0.2
        self.assertTrue(bool(np.any(dry_mask)))
        self.assertTrue(bool(np.any(wet_mask)))
        self.assertEqual(float(np.max(result.caustics_rgb[dry_mask])), 0.0)
        self.assertGreater(float(np.mean(result.caustics_rgb[wet_mask])), 0.5)

    def test_cli_manifest_overwrite_and_validation(self) -> None:
        res = 32
        domain_l = 4.0
        xx, _yy = _grid_xy(res, domain_l)
        surf_slope = (0.12 * xx).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            surf_path = tdir / "slope_surf.exr"
            write_exr(surf_path, surf_slope, bit_depth="float32", compression="zips")
            loaded = load_surface_height_exr(surf_path, res)
            self.assertEqual(loaded.shape, (res, res))
            self.assertTrue(bool(np.allclose(loaded, surf_slope, atol=1e-6)))

            # Invalid input checks.
            bad_res_path = tdir / "bad_res.exr"
            write_exr(bad_res_path, np.zeros((16, 16), dtype=np.float32))
            with self.assertRaises(ExrIOError):
                load_surface_height_exr(bad_res_path, res)

            not_exr = tdir / "not_exr.txt"
            not_exr.write_text("hello", encoding="utf-8")
            with self.assertRaises(ExrIOError):
                load_surface_height_exr(not_exr, res)

            bad_arr = np.zeros((res, res), dtype=np.float32)
            bad_arr[0, 0] = float("nan")
            with self.assertRaises(ExrIOError):
                compute_frame_optics(
                    np.zeros((res, res), dtype=np.float32),
                    SimulationConfig(resolution=res, num_frames=1),
                    surface_height_m=bad_arr,
                )

            with self.assertRaises(ConfigValidationError):
                compute_frame_optics(
                    np.zeros((res, res), dtype=np.float32),
                    SimulationConfig(resolution=res, num_frames=1),
                    surface_height_m=np.zeros((16, 16), dtype=np.float32),
                )

            # Bake via CLI with --surface-height (bounded).
            out_dir = tdir / "baked_non_planar"
            rc = cli.main(
                [
                    "bake",
                    "--out",
                    str(out_dir),
                    "--mode",
                    "bounded",
                    "--resolution",
                    str(res),
                    "--num-frames",
                    "2",
                    "--warmup-frames",
                    "0",
                    "--rays-per-cell",
                    "1",
                    "--surface-height",
                    str(surf_path),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)

            manifest_p = out_dir / "manifest.json"
            manifest = read_and_validate_manifest_file(manifest_p)
            files = manifest["files"]
            self.assertTrue(files["surface_height_used"])
            self.assertEqual(files["surface_height_file"], SURFACE_HEIGHT_FILENAME)
            self.assertAlmostEqual(files["surface_height_min_m"], float(np.min(surf_slope)), places=5)
            self.assertAlmostEqual(files["surface_height_max_m"], float(np.max(surf_slope)), places=5)

            persisted_path = out_dir / SURFACE_HEIGHT_FILENAME
            self.assertTrue(persisted_path.is_file())
            persisted_arr, persisted_meta = read_exr(persisted_path)
            self.assertEqual(persisted_meta.get("hoy:generation_id"), manifest["generation_id"])
            self.assertEqual(persisted_meta.get("hoy:channel_kind"), "surface_height")
            self.assertTrue(bool(np.allclose(persisted_arr, surf_slope, atol=1e-6)))

            gen_id, expected_exrs = validate_existing_manifest(manifest_p)
            self.assertEqual(gen_id, manifest["generation_id"])
            self.assertIn(SURFACE_HEIGHT_FILENAME, expected_exrs)
            self.assertEqual(
                expected_exrs,
                derive_canonical_sequence_files(
                    files["start_frame"], files["num_frames"], include_surface_height=True
                ),
            )

            # Reject path alias conflict (surface_height inside out_dir).
            alias_session = BakeSession(
                SimulationConfig(resolution=res, num_frames=1, mode="bounded", warmup_frames=0),
                out_dir,
                overwrite=True,
                surface_height_path=persisted_path,
            )
            with self.assertRaises(OutputDirectoryUnsafeError):
                alias_session.run_all()

            # Overwrite with a new --surface-height bake succeeds cleanly.
            rc2 = cli.main(
                [
                    "bake",
                    "--out",
                    str(out_dir),
                    "--overwrite",
                    "--mode",
                    "bounded",
                    "--resolution",
                    str(res),
                    "--num-frames",
                    "2",
                    "--warmup-frames",
                    "0",
                    "--rays-per-cell",
                    "1",
                    "--surface-height",
                    str(surf_path),
                    "--quiet",
                ]
            )
            self.assertEqual(rc2, 0)
            manifest2 = read_and_validate_manifest_file(manifest_p)
            self.assertNotEqual(manifest2["generation_id"], manifest["generation_id"])
            self.assertTrue(manifest2["files"]["surface_height_used"])

            # Overwrite back to planar (no --surface-height) removes surface_height.exr cleanly.
            rc3 = cli.main(
                [
                    "bake",
                    "--out",
                    str(out_dir),
                    "--overwrite",
                    "--mode",
                    "bounded",
                    "--resolution",
                    str(res),
                    "--num-frames",
                    "2",
                    "--warmup-frames",
                    "0",
                    "--rays-per-cell",
                    "1",
                    "--quiet",
                ]
            )
            self.assertEqual(rc3, 0)
            manifest3 = read_and_validate_manifest_file(manifest_p)
            self.assertFalse(manifest3["files"]["surface_height_used"])
            self.assertIsNone(manifest3["files"]["surface_height_file"])
            self.assertFalse(persisted_path.exists())

            # Periodic mode with non-wrapping slope emits a warning (also printed to stderr by CLI).
            per_dir = tdir / "baked_periodic_slope"
            session = BakeSession(
                SimulationConfig(
                    resolution=res,
                    num_frames=1,
                    mode="periodic",
                    warmup_frames=0,
                    rays_per_cell_axis=1,
                ),
                per_dir,
                surface_height_path=surf_path,
            )
            try:
                self.assertTrue(
                    any("seam jump" in w.lower() for w in session.warnings),
                    f"Expected periodic seam warning, got: {session.warnings}",
                )
            finally:
                session.close()

            # Resource estimate accounts for surface_height.exr and enforces max_disk_bytes.
            base_cfg = SimulationConfig(resolution=res, num_frames=2, mode="bounded", warmup_frames=0)
            est_no_sh = base_cfg.estimate_resources(uses_surface_height=False)
            est_with_sh = base_cfg.estimate_resources(uses_surface_height=True)
            self.assertGreater(est_with_sh.estimated_disk_bytes, est_no_sh.estimated_disk_bytes)
            tight_cfg = SimulationConfig(
                resolution=res,
                num_frames=2,
                mode="bounded",
                warmup_frames=0,
                max_disk_bytes=est_no_sh.estimated_disk_bytes,
            )
            with self.assertRaises(ConfigValidationError):
                tight_cfg.validate(uses_surface_height=True)

            # Recovery _verify_target_matches_new rejects foreign-generation EXR headers.
            from hoy_water_caustics._recovery import _verify_target_matches_new

            foreign_dir = tdir / "foreign_new_target"
            rc_f = cli.main(
                [
                    "bake",
                    "--out",
                    str(foreign_dir),
                    "--mode",
                    "bounded",
                    "--resolution",
                    str(res),
                    "--num-frames",
                    "1",
                    "--warmup-frames",
                    "0",
                    "--rays-per-cell",
                    "1",
                    "--quiet",
                ]
            )
            self.assertEqual(rc_f, 0)
            mf = read_and_validate_manifest_file(foreign_dir / "manifest.json")
            # Tamper one EXR's hoy:generation_id to simulate a mismatched replacement.
            tampered_p = foreign_dir / "height_0001.exr"
            t_arr, _t_meta = read_exr(tampered_p)
            write_exr(
                tampered_p,
                t_arr,
                extra_attribs={"hoy:generator": "hoy-water-caustics", "hoy:generation_id": "0" * 32},
            )
            with self.assertRaises(OutputDirectoryUnsafeError):
                _verify_target_matches_new(foreign_dir, mf["generation_id"], validate_existing_manifest)

            # Interrupted recovery with BOTH surface_height.exr and foam_####.exr plus foreign intermediate foam EXR.
            from hoy_water_caustics._recovery import reconcile_recovery_state
            from hoy_water_caustics.output_tx import TX_JOURNAL_SUFFIX
            rec_root = tdir / "rec_both"
            rec_root.mkdir(parents=True, exist_ok=True)
            sh_p = rec_root / "sh_input.exr"
            write_exr(sh_p, np.linspace(-0.1, 0.1, res * res, dtype=np.float32).reshape(res, res))
            live_dir = rec_root / "seq"
            rc_old = cli.main([
                "bake", "--out", str(live_dir), "--mode", "bounded",
                "--resolution", str(res), "--num-frames", "3", "--warmup-frames", "0",
                "--rays-per-cell", "1", "--foam", "--surface-height", str(sh_p), "--quiet",
            ])
            self.assertEqual(rc_old, 0)
            mf_old = read_and_validate_manifest_file(live_dir / "manifest.json")
            old_gen = mf_old["generation_id"]
            # Create backup holding old valid generation, live holding "new" generation with tampered foam_0002.exr.
            new_gen = "c" * 32
            backup_dir = rec_root / f".seq.backup.{old_gen}"
            trash_dir = rec_root / f".seq.trash.{old_gen}"
            stage_dir = rec_root / f".seq.stage.{new_gen}"
            shutil.copytree(live_dir, backup_dir)
            tamper_mf = dict(mf_old, generation_id=new_gen)
            write_json_atomic(live_dir / "manifest.json", tamper_mf)
            for p in live_dir.glob("*.exr"):
                arr_e, meta_e = read_exr(p)
                ch_kind = meta_e.get("hoy:channel_kind", "height")
                attrs_e = {"hoy:generator": "hoy-water-caustics", "hoy:generation_id": new_gen, "hoy:channel_kind": ch_kind}
                if "hoy:frame" in meta_e:
                    attrs_e["hoy:frame"] = int(meta_e["hoy:frame"])
                if p.name == "foam_0002.exr":
                    attrs_e["hoy:generation_id"] = "d" * 32  # foreign intermediate foam frame
                write_exr(p, arr_e, extra_attribs=attrs_e)
            write_json_atomic(
                rec_root / f".seq{TX_JOURNAL_SUFFIX}",
                {
                    "tx_id": "2" * 32,
                    "canonical_target": str(live_dir.resolve()),
                    "orig_target_kind": "OWNED",
                    "prev_generation_id": old_gen,
                    "new_generation_id": new_gen,
                    "stage_dir_name": stage_dir.name,
                    "backup_dir_name": backup_dir.name,
                    "trash_dir_name": trash_dir.name,
                    "phase": "SWAP_LIVE",
                },
            )
            with self.assertRaises(OutputDirectoryUnsafeError) as rec_ctx:
                reconcile_recovery_state(live_dir, rec_root / f".seq{TX_JOURNAL_SUFFIX}", validate_existing_manifest, [])
            self.assertIn("foam_0002.exr", str(rec_ctx.exception))
            self.assertTrue(backup_dir.is_dir(), "Backup was destroyed despite foreign intermediate foam EXR!")

            # Untampered SWAP_LIVE control must succeed and retire the backup cleanly.
            f2_p = live_dir / "foam_0002.exr"
            f2_arr, f2_meta = read_exr(f2_p)
            write_exr(
                f2_p,
                f2_arr,
                extra_attribs={
                    "hoy:generator": "hoy-water-caustics",
                    "hoy:generation_id": new_gen,
                    "hoy:channel_kind": "foam",
                    "hoy:frame": int(f2_meta.get("hoy:frame", 2)),
                },
            )
            ok_rec = reconcile_recovery_state(live_dir, rec_root / f".seq{TX_JOURNAL_SUFFIX}", validate_existing_manifest, [])
            self.assertTrue(ok_rec)
            self.assertFalse(backup_dir.exists(), "Untampered SWAP_LIVE recovery failed to retire backup!")

            # Direct OutputTransaction.commit() rejects a tampered staged EXR generation ID before swap.
            from hoy_water_caustics.output_tx import OutputTransaction
            tx_dir = rec_root / "tx_tamper"
            tx = OutputTransaction(
                tx_dir,
                overwrite=False,
                required_disk_bytes=1024 * 1024,
                manifest_validator=validate_existing_manifest,
            )
            with tx:
                while tx.step_preflight():
                    pass
                cfg_tx = SimulationConfig(resolution=res, num_frames=1, mode="bounded", warmup_frames=0, rays_per_cell_axis=1)
                h_p = tx.stage_dir / "height_0001.exr"
                n_p = tx.stage_dir / "normal_0001.exr"
                c_p = tx.stage_dir / "caustics_0001.exr"
                z2 = np.zeros((res, res), dtype=np.float32)
                z3 = np.zeros((res, res, 3), dtype=np.float32)
                write_exr(h_p, z2, extra_attribs={"hoy:generator": "hoy-water-caustics", "hoy:generation_id": "e" * 32, "hoy:channel_kind": "height", "hoy:frame": 1})
                write_exr(n_p, z3, extra_attribs={"hoy:generator": "hoy-water-caustics", "hoy:generation_id": tx.generation_id, "hoy:channel_kind": "normal", "hoy:frame": 1})
                write_exr(c_p, z3, extra_attribs={"hoy:generator": "hoy-water-caustics", "hoy:generation_id": tx.generation_id, "hoy:channel_kind": "caustics", "hoy:frame": 1})
                write_json_atomic(
                    tx.stage_dir / "manifest.json",
                    {
                        "schema_version": "1.0",
                        "generator": "hoy-water-caustics",
                        "generation_id": tx.generation_id,
                        "config": {"resolution": res, "num_frames": 1, "start_frame": 1, "fps": 24.0, "mode": "bounded", "domain_size_m": 4.0, "depth_m": 1.4, "loop": False},
                        "files": {
                            "start_frame": 1,
                            "num_frames": 1,
                            "end_frame": 1,
                            "height_pattern": "height_%04d.exr",
                            "normal_pattern": "normal_%04d.exr",
                            "caustics_pattern": "caustics_%04d.exr",
                            "bathymetry_used": False,
                            "surface_height_used": False,
                            "foam_used": False,
                        },
                    },
                )
                # Confirm fabricated manifest itself passes manifest validation before EXR check.
                self.assertEqual(validate_existing_manifest(tx.stage_dir / "manifest.json")[0], tx.generation_id)
                with self.assertRaises(OutputDirectoryUnsafeError) as tx_ctx:
                    tx.commit({"manifest.json", "height_0001.exr", "normal_0001.exr", "caustics_0001.exr"})
                self.assertIn("Staged EXR ownership mismatch", str(tx_ctx.exception))
                self.assertIn("height_0001.exr", str(tx_ctx.exception))
                self.assertFalse(tx_dir.exists(), "Tampered commit must not publish live target!")

            # Untampered OutputTransaction.commit() control succeeds and publishes cleanly.
            tx_ok_dir = rec_root / "tx_clean"
            tx_ok = OutputTransaction(
                tx_ok_dir,
                overwrite=False,
                required_disk_bytes=1024 * 1024,
                manifest_validator=validate_existing_manifest,
            )
            with tx_ok:
                while tx_ok.step_preflight():
                    pass
                z2 = np.zeros((res, res), dtype=np.float32)
                z3 = np.zeros((res, res, 3), dtype=np.float32)
                write_exr(tx_ok.stage_dir / "height_0001.exr", z2, extra_attribs={"hoy:generator": "hoy-water-caustics", "hoy:generation_id": tx_ok.generation_id, "hoy:channel_kind": "height", "hoy:frame": 1})
                write_exr(tx_ok.stage_dir / "normal_0001.exr", z3, extra_attribs={"hoy:generator": "hoy-water-caustics", "hoy:generation_id": tx_ok.generation_id, "hoy:channel_kind": "normal", "hoy:frame": 1})
                write_exr(tx_ok.stage_dir / "caustics_0001.exr", z3, extra_attribs={"hoy:generator": "hoy-water-caustics", "hoy:generation_id": tx_ok.generation_id, "hoy:channel_kind": "caustics", "hoy:frame": 1})
                write_json_atomic(
                    tx_ok.stage_dir / "manifest.json",
                    {
                        "schema_version": "1.0",
                        "generator": "hoy-water-caustics",
                        "generation_id": tx_ok.generation_id,
                        "config": {"resolution": res, "num_frames": 1, "start_frame": 1, "fps": 24.0, "mode": "bounded", "domain_size_m": 4.0, "depth_m": 1.4, "loop": False},
                        "files": {
                            "start_frame": 1,
                            "num_frames": 1,
                            "end_frame": 1,
                            "height_pattern": "height_%04d.exr",
                            "normal_pattern": "normal_%04d.exr",
                            "caustics_pattern": "caustics_%04d.exr",
                            "bathymetry_used": False,
                            "surface_height_used": False,
                            "foam_used": False,
                        },
                    },
                )
                tx_ok.commit({"manifest.json", "height_0001.exr", "normal_0001.exr", "caustics_0001.exr"})
            self.assertTrue((tx_ok_dir / "manifest.json").is_file(), "Clean commit failed to publish!")

    def test_direct_constructor_surface_height_budget_and_bicubic_upsample(self) -> None:
        # Direct constructors enforce uses_surface_height=True disk budget.
        cfg_tight = SimulationConfig(
            resolution=32,
            num_frames=1,
            mode="bounded",
            warmup_frames=0,
            max_disk_bytes=SimulationConfig(resolution=32, num_frames=1, mode="bounded", warmup_frames=0)
            .estimate_resources(uses_surface_height=False)
            .estimated_disk_bytes,
        )
        eta = np.zeros((32, 32), dtype=np.float32)
        surf = np.zeros((32, 32), dtype=np.float32)
        with self.assertRaises(ConfigValidationError):
            compute_frame_optics(eta, cfg_tight, surface_height_m=surf)

        # Bicubic upsampling with linear edge extrapolation preserves affine borders at 512/1024.
        import importlib.util
        import types
        fake_bpy = types.ModuleType("bpy")
        fake_mathutils = types.ModuleType("mathutils")
        fake_mathutils.Matrix = object  # type: ignore[attr-defined]
        fake_mathutils.Vector = object  # type: ignore[attr-defined]
        fake_bvh = types.ModuleType("mathutils.bvhtree")
        fake_bvh.BVHTree = object  # type: ignore[attr-defined]
        ext_pkg = Path(__file__).resolve().parents[1] / "blender_ext" / "hoy_water_caustics_ext"
        fake_pkg = types.ModuleType("hoy_water_caustics_ext_test")
        fake_pkg.__path__ = [str(ext_pkg)]  # type: ignore[attr-defined]
        orig_mods = {
            k: sys.modules.get(k)
            for k in (
                "bpy",
                "mathutils",
                "mathutils.bvhtree",
                "hoy_water_caustics_ext_test",
                "hoy_water_caustics_ext_test._light_linking",
                "hoy_water_caustics_ext_test._rig_ownership",
                "hoy_water_caustics_ext_test.shader_nodes",
            )
        }
        try:
            sys.modules["bpy"] = fake_bpy
            sys.modules["mathutils"] = fake_mathutils
            sys.modules["mathutils.bvhtree"] = fake_bvh
            sys.modules["hoy_water_caustics_ext_test"] = fake_pkg
            for sub in ("_light_linking", "_rig_ownership", "shader_nodes"):
                spec = importlib.util.spec_from_file_location(
                    f"hoy_water_caustics_ext_test.{sub}", ext_pkg / f"{sub}.py"
                )
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
            bicubic = sys.modules["hoy_water_caustics_ext_test.shader_nodes"]._bicubic_upsample_2d
        finally:
            for k, v in orig_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        domain_l = 4.0
        xx_c, yy_c = _grid_xy(256, domain_l)
        slope_x, slope_y = 0.25, 0.125
        plane_c = (slope_x * xx_c + slope_y * yy_c).astype(np.float32)
        inv_l = 1.0 / math.sqrt(1.0 + slope_x * slope_x + slope_y * slope_y)
        exp_n = np.array([-slope_x * inv_l, -slope_y * inv_l, inv_l], dtype=np.float64)

        for target_r in (512, 1024):
            up_plane = bicubic(plane_c, target_r, mode="bounded")
            opt_p = compute_frame_optics(
                np.zeros((target_r, target_r), dtype=np.float32),
                SimulationConfig(
                    resolution=target_r,
                    num_frames=1,
                    mode="bounded",
                    domain_size_m=domain_l,
                    rays_per_cell_axis=1,
                    sun_dir=(0.0, 0.0, -1.0),
                ),
                surface_height_m=up_plane,
            )
            dec = decode_opengl_normal(opt_p.normal_exr).astype(np.float64)
            err = float(np.max(np.abs(dec - exp_n)))
            self.assertLess(err, 1e-4, f"Bicubic border normal error at {target_r}: {err}")

        # Curved cosine swell upsampled 256 -> 512 and 256 -> 1024 matches native caustics
        # in BOTH periodic and bounded modes (including outermost border pixels).
        swell_c = (0.08 * np.cos(4.0 * math.pi * xx_c / domain_l)).astype(np.float32)
        for mode in ("periodic", "bounded"):
            for target_r in (512, 1024):
                up_swell = bicubic(swell_c, target_r, mode=mode)
                xx_t, _ = _grid_xy(target_r, domain_l)
                native_swell = (0.08 * np.cos(4.0 * math.pi * xx_t / domain_l)).astype(np.float32)
                cfg_sw = SimulationConfig(
                    resolution=target_r,
                    num_frames=1,
                    mode=mode,
                    domain_size_m=domain_l,
                    rays_per_cell_axis=1,
                    sun_dir=(0.0, 0.0, -1.0),
                )
                c_up = compute_frame_optics(np.zeros((target_r, target_r), dtype=np.float32), cfg_sw, surface_height_m=up_swell).caustics_rgb[..., 1]
                c_nat = compute_frame_optics(np.zeros((target_r, target_r), dtype=np.float32), cfg_sw, surface_height_m=native_swell).caustics_rgb[..., 1]
                max_err = float(np.max(np.abs(c_up - c_nat)))
                self.assertLess(max_err, 0.04, f"Curved swell caustic error mode={mode} r={target_r}: {max_err}")

        # Confirm continuous C1 bicubic upsample stays smooth (bounded step check records finiteness).
        step_c = np.where(xx_c >= 0.0, 0.30, 0.0).astype(np.float32)
        up_step = bicubic(step_c, 512, mode="bounded")
        self.assertTrue(bool(np.all(np.isfinite(up_step))))
        # Discontinuous step exhibits small Gibbs ringing (~2 cm) rather than C0 crest-flattening kinks.
        self.assertGreaterEqual(float(np.min(up_step)), -0.05)
        self.assertLessEqual(float(np.max(up_step)), 0.35)

        # Phase-shifted smooth cosine swells (crests at 0.5, 1.5, 2.0 coarse cells) must stay quadratic!
        dx_c = domain_l / 256.0
        for shift_cells in (0.5, 1.5, 2.0):
            shift_x = shift_cells * dx_c
            sw_sh_c = (0.08 * np.cos(4.0 * math.pi * (xx_c - shift_x) / domain_l)).astype(np.float32)
            for target_r in (512, 1024):
                up_sh = bicubic(sw_sh_c, target_r, mode="bounded")
                xx_t, _ = _grid_xy(target_r, domain_l)
                nat_sh = (0.08 * np.cos(4.0 * math.pi * (xx_t - shift_x) / domain_l)).astype(np.float32)
                cfg_sh = SimulationConfig(
                    resolution=target_r,
                    num_frames=1,
                    mode="bounded",
                    domain_size_m=domain_l,
                    rays_per_cell_axis=1,
                    sun_dir=(0.0, 0.0, -1.0),
                )
                c_up = compute_frame_optics(np.zeros((target_r, target_r), dtype=np.float32), cfg_sh, surface_height_m=up_sh).caustics_rgb[..., 1]
                c_nat = compute_frame_optics(np.zeros((target_r, target_r), dtype=np.float32), cfg_sh, surface_height_m=nat_sh).caustics_rgb[..., 1]
                err_sh = float(np.max(np.abs(c_up - c_nat)))
                self.assertLess(err_sh, 0.04, f"Shifted swell (shift={shift_cells}) error r={target_r}: {err_sh}")

        # First-column edge steps (flat plateau 0/0.30/0.30, sloped 0/0.30/0.34,
        # and narrow 2-column edge ridge 0/0.30/0.30/0) must NOT manufacture deep dry
        # borders on a 0.10 m shallow pool.
        for label, c1, c2, c3 in (
            ("flat_step", 0.30, 0.30, 0.30),
            ("sloped_step", 0.30, 0.34, 0.34),
            ("narrow_ridge", 0.30, 0.30, 0.0),
        ):
            edge_step = np.zeros((256, 256), dtype=np.float32)
            edge_step[:, 1] = c1
            edge_step[:, 2] = c2
            edge_step[:, 3:] = c3
            for target_r in (512, 1024):
                up_edge = bicubic(edge_step, target_r, mode="bounded")
                self.assertGreaterEqual(
                    float(np.min(up_edge)), -0.025, f"{label} overshoot manufactured dry border at {target_r}: {np.min(up_edge)}"
                )
                opt_edge = compute_frame_optics(
                    np.zeros((target_r, target_r), dtype=np.float32),
                    SimulationConfig(
                        resolution=target_r,
                        num_frames=1,
                        mode="bounded",
                        domain_size_m=domain_l,
                        depth_m=0.10,
                        rays_per_cell_axis=1,
                        sun_dir=(0.0, 0.0, -1.0),
                    ),
                    surface_height_m=up_edge,
                )
                self.assertTrue(opt_edge.fully_wet, f"{label} falsely turned shallow pool dry at {target_r}!")


if __name__ == "__main__":
    unittest.main()
