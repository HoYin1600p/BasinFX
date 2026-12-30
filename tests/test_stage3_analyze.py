"""Unit tests for tools/stage3_analyze.py and tools/verify_stage3_gpu.py guards."""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import stage3_analyze
import verify_stage3_gpu


class TestStage3Analyze(unittest.TestCase):
    def test_sigma_mc_pair_exact_single_div3_formula(self) -> None:
        # Constant arrays differing by exact offsets: (0, 1, 3).
        # Pairwise squared diffs: (0-1)^2 + (1-3)^2 + (3-0)^2 = 1 + 4 + 9 = 14.
        # Exact single-/3 formula: sqrt(14 / 3) = 2.160246899469287.
        y1 = np.full((8, 8), 0.0)
        y2 = np.full((8, 8), 1.0)
        y3 = np.full((8, 8), 3.0)
        got = stage3_analyze.compute_sigma_mc_pair(y1, y2, y3)
        self.assertAlmostEqual(got, math.sqrt(14.0 / 3.0), places=12)

        # ROI mask restricts computation cleanly.
        mask = np.zeros((8, 8), dtype=bool)
        mask[0, 0] = True
        y3_mod = y3.copy()
        y3_mod[4, 4] = 999.0
        self.assertAlmostEqual(
            stage3_analyze.compute_sigma_mc_pair(y1, y2, y3_mod, roi_mask=mask),
            math.sqrt(14.0 / 3.0),
            places=12,
        )

        # NaN or Inf inside seed images (even OUTSIDE ROI mask!) must raise ValueError.
        y_nan = y1.copy()
        y_nan[2, 2] = float("nan")
        with self.assertRaises(ValueError):
            stage3_analyze.compute_sigma_mc_pair(y_nan, y2, y3, roi_mask=mask)
        y_inf = y2.copy()
        y_inf[1, 1] = float("inf")
        with self.assertRaises(ValueError):
            stage3_analyze.compute_sigma_mc_pair(y1, y_inf, y3, roi_mask=mask)

    def test_cycles_device_report_optix_vs_cpu_fallback_and_ambiguous(self) -> None:
        # Exact captured Blender 5.2.2 LTS single-device RTX 5080 OptiX format.
        optix_ok = (
            "00:01.812  cycles           | Full path tracing report:\n"
            "                            | \n"
            "                            | Path tracing on: NVIDIA GeForce RTX 5080 (OptiX) [CUDA_NVIDIA GeForce RTX 5080_0000:01:00_OptiX]\n"
            "                            |                      Hardware Ray-Tracing: Off\n"
            "                            | \n"
            "                            | Denoising on: NVIDIA GeForce RTX 5080 (OptiX) [CUDA_NVIDIA GeForce RTX 5080_0000:01:00_OptiX]\n"
            "                            |                   Hardware Ray-Tracing: Off\n"
            "                            | \n"
            "                            | Render Scheduler Summary\n"
            "                            | Time (in seconds):\n"
            "                            |                                        Wall              Average\n"
            "                            |           Path Tracing             0.002775             0.000087\n"
        )
        rep_ok = stage3_analyze.parse_cycles_device_report(optix_ok)
        self.assertTrue(rep_ok["ok"], rep_ok.get("reason"))
        self.assertFalse(rep_ok["has_cpu"])
        self.assertTrue(rep_ok["has_rtx5080_optix"])
        self.assertEqual(rep_ok["block_count"], 1)
        self.assertAlmostEqual(rep_ok["blocks"][0]["wall_seconds"], 0.002775, places=6)

        # Multiple OptiX blocks pass.
        self.assertTrue(stage3_analyze.parse_cycles_device_report(optix_ok + "\n" + optix_ok)["ok"])

        cpu_fallback = (
            "00:02.100  cycles           | Full path tracing report:\n"
            "                            | Path tracing on: CPU\n"
            "                            | Denoising on: CPU\n"
            "                            | Time (in seconds):\n"
            "                            |           Path Tracing             1.234000             0.038562\n"
        )
        rep_cpu = stage3_analyze.parse_cycles_device_report(cpu_fallback)
        self.assertFalse(rep_cpu["ok"])
        self.assertTrue(rep_cpu["has_cpu"])

        # Second block falling back to CPU fails even when first block is OptiX.
        self.assertFalse(stage3_analyze.parse_cycles_device_report(optix_ok + "\n" + cpu_fallback)["ok"])

        # Hybrid GPU path tracing + CPU denoising fails.
        hybrid_den = (
            "00:01.812  cycles           | Full path tracing report:\n"
            "                            | Path tracing on: NVIDIA GeForce RTX 5080 (OptiX) [CUDA_NVIDIA GeForce RTX 5080_0000:01:00_OptiX]\n"
            "                            | Denoising on: CPU\n"
            "                            | Time (in seconds):\n"
            "                            |           Path Tracing             0.012000             0.000375\n"
        )
        self.assertFalse(stage3_analyze.parse_cycles_device_report(hybrid_den)["ok"])

        # Ambiguous multi-device Path tracing on line fails.
        multi_pt = (
            "00:01.812  cycles           | Full path tracing report:\n"
            "                            | Path tracing on: NVIDIA GeForce RTX 5080 (OptiX) + CPU\n"
            "                            | Time (in seconds):\n"
            "                            |           Path Tracing             0.012000             0.000375\n"
        )
        self.assertFalse(stage3_analyze.parse_cycles_device_report(multi_pt)["ok"])

        # Non-positive wall time fails.
        zero_time = (
            "00:01.812  cycles           | Full path tracing report:\n"
            "                            | Path tracing on: NVIDIA GeForce RTX 5080 (OptiX) [CUDA_NVIDIA GeForce RTX 5080_0000:01:00_OptiX]\n"
            "                            | Time (in seconds):\n"
            "                            |           Path Tracing             0.000000             0.000000\n"
        )
        self.assertFalse(stage3_analyze.parse_cycles_device_report(zero_time)["ok"])

        # Missing or empty report fails closed.
        self.assertFalse(stage3_analyze.parse_cycles_device_report("random log line")["ok"])
        self.assertFalse(
            stage3_analyze.parse_cycles_device_report("Full path tracing report:\n")["ok"]
        )

    def test_gobo_mtf_deliberate_blur_and_phase_shift_fail(self) -> None:
        xs = np.linspace(0.0, 1.0, 256, endpoint=False)
        ideal = np.broadcast_to((1.0 + 0.5 * np.sin(2.0 * math.pi * 24.0 * xs))[None, :], (64, 256))
        self.assertTrue(stage3_analyze.analyze_gobo_contrast_transfer(ideal, ideal)["ok"])

        # Deliberate blur kills contrast transfer.
        blurred = 1.0 + 0.1 * (ideal - 1.0)
        res_blur = stage3_analyze.analyze_gobo_contrast_transfer(blurred, ideal)
        self.assertFalse(res_blur["ok"])
        self.assertLess(res_blur["mtf"], 0.70)

        # Phase-shifted pattern keeps MTF=1.0 but fails phase sensitivity!
        shifted = np.roll(ideal, shift=5, axis=1)
        res_shift = stage3_analyze.analyze_gobo_contrast_transfer(shifted, ideal)
        self.assertFalse(res_shift["ok"])
        self.assertLess(res_shift["phase_corr"], 0.70)

    def test_mirrored_l_marker_fails(self) -> None:
        l_img = np.full((64, 64), 0.1, dtype=np.float64)
        l_img[8:56, 10:20] = 2.0
        l_img[8:18, 10:48] = 2.0
        self.assertTrue(stage3_analyze.analyze_asymmetric_l_marker(l_img, l_img)["ok"])
        self.assertFalse(stage3_analyze.analyze_asymmetric_l_marker(np.fliplr(l_img), l_img)["ok"])
        self.assertFalse(stage3_analyze.analyze_asymmetric_l_marker(np.flipud(l_img), l_img)["ok"])

    def test_sequence_flicker_missing_frames_and_projection_checks(self) -> None:
        n = 56
        h, w = 32, 32
        xs = np.linspace(0.0, 2.0 * math.pi, w, endpoint=False)
        frames = []
        for t in range(n):
            phase = 2.0 * math.pi * t / n
            y = 0.5 + 0.15 * np.sin(xs[None, :] + phase)
            rgb = np.repeat(np.broadcast_to(y, (h, w))[..., None], 3, axis=2)
            frames.append(rgb)

        ok_rep = stage3_analyze.analyze_sequence_frames(
            frames,
            expected_count=56,
            sigma_mc_sunlit=0.001,
            shadow_bypass_on_mean=1.2,
            shadow_bypass_off_mean=0.4,
        )
        self.assertTrue(ok_rep["ok"])

        # Missing frame fails.
        miss_rep = stage3_analyze.analyze_sequence_frames(
            frames[:-1],
            expected_count=56,
            shadow_bypass_on_mean=1.2,
            shadow_bypass_off_mean=0.4,
        )
        self.assertFalse(miss_rep["ok"])

        # Missing shadow-bypass values fail closed!
        no_sb_rep = stage3_analyze.analyze_sequence_frames(
            frames,
            expected_count=56,
            sigma_mc_sunlit=0.001,
        )
        self.assertFalse(no_sb_rep["ok"])
        self.assertFalse(no_sb_rep["shadow_ok"])

        # Flicker spike at wrap frame fails 8x8 lit-tile wrap gate.
        flicker_frames = [f.copy() for f in frames]
        flicker_frames[0] += 0.25
        fl_rep = stage3_analyze.analyze_sequence_frames(
            flicker_frames,
            expected_count=56,
            sigma_mc_sunlit=0.001,
            shadow_bypass_on_mean=1.2,
            shadow_bypass_off_mean=0.4,
        )
        self.assertFalse(fl_rep["ok"])
        self.assertFalse(fl_rep["wrap_ok"])

        # HDR linearity check.
        levels = [0.25, 1.0, 4.0, 16.0, 32.0]
        hdr_ok = stage3_analyze.analyze_hdr_linearity(levels, levels)
        self.assertTrue(hdr_ok["ok"])
        self.assertFalse(stage3_analyze.analyze_hdr_linearity([0.25, 1.0, 3.0, 8.0, 12.0], levels)["ok"])

        # Projection checks.
        self.assertTrue(
            stage3_analyze.analyze_projection_checks(
                "GOBO_PLUS_ABSORPTION",
                flat_parity_ratio=1.01,
                shaded_diff_rms=0.001,
                sunlit_diff_rms=0.08,
                sigma_mc_shaded=0.001,
                sigma_mc_sunlit=0.001,
            )["ok"]
        )
        self.assertFalse(
            stage3_analyze.analyze_projection_checks(
                "LIGHT_GOBO",
                flat_parity_ratio=1.0,
                shaded_diff_rms=0.01,  # leaks into coping shadow!
                sunlit_diff_rms=0.08,
                sigma_mc_shaded=0.001,
                sigma_mc_sunlit=0.001,
            )["ok"]
        )
        self.assertTrue(
            stage3_analyze.analyze_projection_checks(
                "SHADER_PROJECTION",
                flat_parity_ratio=0.98,
                beer_lambert_rgb_depths=[(0.5, 0.7, 0.9), (0.3, 0.5, 0.75), (0.15, 0.35, 0.6)],
                dry_beach_value=1.0,
                hdr_linearity=hdr_ok,
            )["ok"]
        )

    def test_mask_erosion_and_vertical_x_strips(self) -> None:
        m = np.zeros((20, 20), dtype=bool)
        m[2:18, 2:18] = True
        er = stage3_analyze.erode_mask_margin(m, margin_px=4)
        self.assertTrue(bool(np.all(er[6:14, 6:14])))
        self.assertFalse(bool(np.any(er[:6, :])))
        self.assertFalse(bool(np.any(er[14:, :])))
        self.assertFalse(bool(np.any(er[:, :6])))
        self.assertFalse(bool(np.any(er[:, 14:])))

        # 4 vertical strips with distinct RGB values and noisy border seams.
        img = np.zeros((40, 80, 3), dtype=np.float64)
        vals = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.5, 0.5)]
        for idx, rgb in enumerate(vals):
            img[:, idx * 20 : (idx + 1) * 20, :] = rgb
        # Pollute seam pixels inside the excluded 20% margin.
        img[:, 19:21, :] = 99.0
        strips = stage3_analyze.sample_vertical_x_strips(img, num_strips=4, inner_margin_frac=0.20)
        self.assertEqual(len(strips), 4)
        for got, exp in zip(strips, vals):
            for c in range(3):
                self.assertAlmostEqual(got[c], exp[c], places=6)

    def test_global_step_full_frame_vs_motion_roi(self) -> None:
        # Small 4x4 ROI swings sharply (motion > 0.02), while full-frame mean stays stable (< 0.03 rel step).
        n = 56
        h, w = 32, 32
        roi = np.zeros((h, w), dtype=bool)
        roi[14:18, 14:18] = True  # 16 / 1024 pixels (~1.5%)
        frames = []
        for t in range(n):
            rgb = np.full((h, w, 3), 0.5, dtype=np.float64)
            val = 0.5 + 0.5 * math.sin(2.0 * math.pi * t / n)
            rgb[roi] = val
            frames.append(rgb)
        rep = stage3_analyze.analyze_sequence_frames(
            frames,
            expected_count=56,
            sigma_mc_sunlit=0.001,
            sunlit_mask=roi,
            shadow_bypass_on_mean=1.2,
            shadow_bypass_off_mean=0.4,
        )
        self.assertLess(rep["max_global_rel_step"], 0.03)
        self.assertGreater(rep["motion_rms"], 0.25)
        self.assertTrue(rep["motion_ok"])
        # ROI relative step exceeded 0.06 -> roi_step_ok MUST be False and overall ok False!
        self.assertGreater(rep["max_roi_rel_step"], 0.06)
        self.assertFalse(rep["roi_step_ok"])
        self.assertFalse(rep["ok"])

        # Exposure-independent relative step invariance: scaling all frames by 10x preserves rel steps.
        scaled_frames = [f * 10.0 for f in frames]
        rep_10x = stage3_analyze.analyze_sequence_frames(
            scaled_frames,
            expected_count=56,
            sigma_mc_sunlit=0.01,
            sunlit_mask=roi,
            shadow_bypass_on_mean=12.0,
            shadow_bypass_off_mean=4.0,
        )
        self.assertAlmostEqual(rep_10x["max_global_rel_step"], rep["max_global_rel_step"], places=6)
        self.assertAlmostEqual(rep_10x["max_roi_rel_step"], rep["max_roi_rel_step"], places=6)

    def test_analyze_stage3_dir_fail_closed_when_artifacts_missing(self) -> None:
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            rep = stage3_analyze.analyze_stage3_dir(
                tdir, expected_run_id="deadbeef", require_luxcore=True
            )
            self.assertFalse(rep["all_ok"])
            self.assertFalse(rep["meta"]["ok"])
            self.assertFalse(rep["hdr_linearity"]["ok"])
            self.assertFalse(rep["cycles_device"]["ok"])
            self.assertFalse(rep["fp32_patch"]["ok"])
            self.assertFalse(rep["gobo_mtf"]["ok"])
            self.assertFalse(rep["l_marker"]["ok"])
            self.assertFalse(rep["gobo_projection"]["ok"])
            self.assertFalse(rep["shader_projection"]["ok"])
            self.assertFalse(rep["sequence"]["ok"])
            self.assertFalse(rep["proof_video"]["ok"])
            self.assertFalse(rep["luxcore_calibration"]["ok"])

            # Missing expected_cycles_reports fails cycles_device even when log is valid.
            (tdir / "stage3_scene_meta.json").write_text(
                json.dumps({"run_id": "abc", "num_frames": 2}), encoding="utf-8"
            )
            (tdir / "blender_stage3.log").write_text(
                "00:01.0  cycles | Full path tracing report:\n"
                "                | Path tracing on: NVIDIA GeForce RTX 5080 (OptiX)\n"
                "                | Time (in seconds):\n"
                "                |   Path Tracing   0.1   0.01\n",
                encoding="utf-8",
            )
            # Non-contiguous PNG filenames fail proof_video even when count == 2.
            (tdir / "stage3_pool_56f.mp4").write_bytes(b"0" * 12000)
            (tdir / "frame_0001.png").write_bytes(b"p")
            (tdir / "frame_0003.png").write_bytes(b"p")
            rep2 = stage3_analyze.analyze_stage3_dir(
                tdir, expected_run_id="abc", require_luxcore=True
            )
            self.assertFalse(rep2["cycles_device"]["ok"])
            self.assertFalse(rep2["proof_video"]["ok"])
            self.assertFalse(rep2["proof_video"]["png_contiguous"])

            # Portable report fields: out_dir == tdir.name and missing log uses basename only.
            (tdir / "blender_stage3.log").unlink()
            rep_no_log = stage3_analyze.analyze_stage3_dir(
                tdir, expected_run_id="abc", require_luxcore=True
            )
            rep_saved = json.loads((tdir / "stage3_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_saved["out_dir"], tdir.name)
            self.assertNotIn(str(tdir), rep_saved["out_dir"])
            self.assertEqual(
                rep_no_log["cycles_device"]["reason"],
                "Missing log file: blender_stage3.log",
            )

            # Bad luxcore_calibration_params.json fails EVEN when a valid luxcore_calibration_ref.exr exists!
            import OpenImageIO as oiio

            ref_exr = tdir / "luxcore_calibration_ref.exr"
            out_exr = oiio.ImageOutput.create(str(ref_exr))
            spec = oiio.ImageSpec(4, 4, 3, oiio.FLOAT)
            out_exr.open(str(ref_exr), spec)
            out_exr.write_image(np.ones((4, 4, 3), dtype=np.float32))
            out_exr.close()
            for bad_lux in (
                {
                    "disposable_profile_dir": r"C:\Users\SyntheticUser\secret_lux",
                    "returncode": 1,
                    "timed_out": False,
                    "source_profile_unchanged": True,
                    "active_processes_after": 0,
                },
                {
                    "disposable_profile_dir": r"C:\Users\SyntheticUser\secret_lux",
                    "returncode": 0,
                    "timed_out": False,
                    "source_profile_unchanged": False,
                    "active_processes_after": 0,
                },
                {
                    "disposable_profile_dir": r"C:\Users\SyntheticUser\secret_lux",
                    "returncode": 0,
                    "timed_out": True,
                    "source_profile_unchanged": True,
                    "active_processes_after": 0,
                },
                {
                    "disposable_profile_dir": r"C:\Users\SyntheticUser\secret_lux",
                    "returncode": 0,
                    "timed_out": False,
                    "source_profile_unchanged": True,
                    "active_processes_after": 1,
                },
                {
                    "returncode": 0,
                    "timed_out": False,
                    "source_profile_unchanged": True,
                    # missing active_processes_after
                },
                {
                    "returncode": 0,
                    "timed_out": False,
                    "source_profile_unchanged": True,
                    "active_processes_after": False,  # bool rejected!
                },
                {
                    "returncode": 0,
                    "timed_out": False,
                    "source_profile_unchanged": True,
                    "active_processes_after": True,  # bool rejected!
                },
                {
                    "returncode": False,  # bool rejected!
                    "timed_out": False,
                    "source_profile_unchanged": True,
                    "active_processes_after": 0,
                },
                {
                    "returncode": True,  # bool rejected!
                    "timed_out": False,
                    "source_profile_unchanged": True,
                    "active_processes_after": 0,
                },
                {
                    "returncode": 0.0,  # float rejected!
                    "timed_out": False,
                    "source_profile_unchanged": True,
                    "active_processes_after": 0,
                },
                {
                    "returncode": 0,
                    "timed_out": False,
                    "source_profile_unchanged": True,
                    "active_processes_after": 0.0,  # float rejected!
                },
            ):
                (tdir / "luxcore_calibration_params.json").write_text(
                    json.dumps(bad_lux), encoding="utf-8"
                )
                rep_lux = stage3_analyze.analyze_stage3_dir(
                    tdir, expected_run_id="abc", require_luxcore=True
                )
                self.assertFalse(rep_lux["luxcore_calibration"]["ok"])
                raw_report = (tdir / "stage3_report.json").read_text(encoding="utf-8")
                self.assertNotIn("SyntheticUser", raw_report)
                self.assertNotIn("secret_lux", raw_report)

            # os.replace failure preserves existing valid stage3_report.json and removes .tmp file.
            rep_path = tdir / "stage3_report.json"
            rep_path.write_text('{"all_ok": true}', encoding="utf-8", newline="\n")
            from unittest import mock

            with (
                mock.patch.object(
                    stage3_analyze.os, "replace", side_effect=OSError("replace fail")
                ),
                self.assertRaises(OSError),
            ):
                stage3_analyze.analyze_stage3_dir(
                    tdir, expected_run_id="abc", require_luxcore=True
                )
            self.assertEqual(json.loads(rep_path.read_text(encoding="utf-8")), {"all_ok": True})
            self.assertEqual(list(tdir.glob(".stage3_report.json.*.tmp")), [])

    def test_exposure_invariant_mask_derivation_and_oblique_shift(self) -> None:
        # Mask derivation: (on28_y - off28_y) > 0.12 * p95(on28_y) must be identical at 0.25x, 1.0x, 4.0x.
        on_base = np.full((64, 64), 1.0, dtype=np.float64)
        off_base = np.full((64, 64), 0.2, dtype=np.float64)
        off_base[:20, :] = 0.95  # coping region unchanged by shadow bypass
        ref_masks = []
        for scale in (0.25, 1.0, 4.0):
            on_s = on_base * scale
            off_s = off_base * scale
            ref_scale = max(1e-9, float(np.percentile(on_s, 95)))
            ref_masks.append((on_s - off_s) > (0.12 * ref_scale))
        self.assertTrue(np.array_equal(ref_masks[0], ref_masks[1]))
        self.assertTrue(np.array_equal(ref_masks[1], ref_masks[2]))

        # Oblique shift check: shifted matches, unshifted fails.
        l_img = np.full((128, 128), 0.2, dtype=np.float64)
        l_img[20:100, 30:48] = 2.0
        l_img[20:38, 30:92] = 2.0
        dx_px, dy_px = -14, 6
        shifted = np.full_like(l_img, 0.2)
        shifted[20 + dy_px : 100 + dy_px, 30 + dx_px : 48 + dx_px] = 2.0
        shifted[20 + dy_px : 38 + dy_px, 30 + dx_px : 92 + dx_px] = 2.0
        self.assertTrue(
            stage3_analyze.analyze_oblique_shift(shifted, l_img, [dx_px, dy_px])["ok"]
        )
        self.assertFalse(
            stage3_analyze.analyze_oblique_shift(l_img, l_img, [dx_px, dy_px])["ok"]
        )
        # Non-finite pixel in BORDER outside overlap crop must still be rejected!
        shifted_nan_border = shifted.copy()
        shifted_nan_border[0, 0] = float("nan")
        self.assertFalse(
            stage3_analyze.analyze_oblique_shift(shifted_nan_border, l_img, [dx_px, dy_px])["ok"]
        )

    @unittest.skipUnless(os.name == "nt", "Stage 3 runner requires Windows (Win32 Job Objects)")
    def test_verify_stage3_refuses_blender_parent_pid(self) -> None:
        with mock.patch.object(
            verify_stage3_gpu, "_get_parent_image_name", return_value="blender.exe"
        ):
            rc = verify_stage3_gpu.main(["--out-dir", "C:\\nonexistent_stage3_test"])
            self.assertEqual(rc, 75)

    def test_luxcore_calib_runtime_validation(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        import numpy as np
        import OpenImageIO as oiio

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "luxcore_calibration_params.json").write_text(
                json.dumps(
                    {
                        "returncode": 0,
                        "active_processes_after": 0,
                        "timed_out": False,
                        "source_profile_unchanged": True,
                    }
                ),
                encoding="utf-8",
            )
            arr = np.full((8, 8, 3), 0.25, dtype=np.float32)
            out = oiio.ImageOutput.create(str(d / "luxcore_calibration_ref.exr"))
            spec = oiio.ImageSpec(8, 8, 3, oiio.FLOAT)
            out.open(str(d / "luxcore_calibration_ref.exr"), spec)
            out.write_image(arr)
            out.close()

            # Missing runtime JSON must fail when require_luxcore=True.
            rep_missing = stage3_analyze.analyze_stage3_dir(d, require_luxcore=True)
            self.assertFalse(rep_missing["luxcore_calibration"]["ok"])
            self.assertFalse(rep_missing["luxcore_calibration"]["runtime_verified"])

            # Non-numeric partition value fails cleanly without raising or leaking extra fields.
            (d / "luxcore_calib_runtime.json").write_text(
                json.dumps(
                    {
                        "device": "OCL",
                        "use_native_cpu": True,
                        "hybridbackforward_enable": True,
                        "hybridbackforward_lightpartition_opencl": None,
                        "pass_used": "DENOISED",  # nosec B105  # nosec B105
                        "secret_path": "/private/secret/location",  # nosec B105
                    }
                ),
                encoding="utf-8",
            )
            rep_null = stage3_analyze.analyze_stage3_dir(d, require_luxcore=True)
            self.assertFalse(rep_null["luxcore_calibration"]["ok"])
            self.assertNotIn("secret_path", rep_null["luxcore_calibration"].get("reason", ""))

            (d / "luxcore_calib_runtime.json").write_text(
                json.dumps(
                    {
                        "device": "OCL",
                        "use_native_cpu": False,
                        "hybridbackforward_enable": True,
                        "hybridbackforward_lightpartition_opencl": 100.0,
                        "pass_used": "DENOISED",  # nosec B105  # nosec B105
                    }
                ),
                encoding="utf-8",
            )
            rep_bad = stage3_analyze.analyze_stage3_dir(d, require_luxcore=True)
            self.assertFalse(rep_bad["luxcore_calibration"]["ok"])

            # L1: arbitrarily large JSON integer must fail cleanly without OverflowError.
            (d / "luxcore_calib_runtime.json").write_text(
                json.dumps(
                    {
                        "device": "OCL",
                        "use_native_cpu": True,
                        "hybridbackforward_enable": True,
                        "hybridbackforward_lightpartition_opencl": 10**400,
                        "pass_used": "DENOISED",  # nosec B105
                    }
                ),
                encoding="utf-8",
            )
            rep_big = stage3_analyze.analyze_stage3_dir(d, require_luxcore=True)
            self.assertFalse(rep_big["luxcore_calibration"]["ok"])

            # L2: filesystem read errors must not leak absolute paths into runtime_reason.
            orig_read_text = Path.read_text

            def _deny_runtime_read(self_path: Path, *args, **kwargs):
                if self_path.name == "luxcore_calib_runtime.json":
                    raise PermissionError(
                        13,
                        "Permission denied",
                        "C:\\Users\\PrivateLeak\\luxcore_calib_runtime.json",
                    )
                return orig_read_text(self_path, *args, **kwargs)

            with mock.patch.object(Path, "read_text", new=_deny_runtime_read):
                rep_perm = stage3_analyze.analyze_stage3_dir(d, require_luxcore=True)
            self.assertFalse(rep_perm["luxcore_calibration"]["ok"])
            reason_perm = rep_perm["luxcore_calibration"].get("reason", "")
            self.assertIn("PermissionError", reason_perm)
            self.assertNotIn("PrivateLeak", reason_perm)

            (d / "luxcore_calib_runtime.json").write_text(
                json.dumps(
                    {
                        "device": "OCL",
                        "use_native_cpu": True,
                        "hybridbackforward_enable": True,
                        "hybridbackforward_lightpartition_opencl": 100.0,
                        "pass_used": "DENOISED",  # nosec B105
                    }
                ),
                encoding="utf-8",
            )
            rep_ok = stage3_analyze.analyze_stage3_dir(d, require_luxcore=True)
            self.assertTrue(rep_ok["luxcore_calibration"]["ok"])
            self.assertTrue(rep_ok["luxcore_calibration"]["runtime_verified"])


if __name__ == "__main__":
    unittest.main()
