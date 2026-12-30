"""Unit, CLI, and CPU bake tests for named water presets."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np  # noqa: E402

from hoy_water_caustics import (  # noqa: E402
    ConfigValidationError,
    PRESET_NAMES,
    cli,
    config_from_dict,
    config_to_dict,
    get_preset,
    list_presets,
    preset_config_dict,
    preset_to_dict,
)
from hoy_water_caustics.exr_io import (  # noqa: E402
    bake_sequence_to_dir,
    dumps_strict_json,
    read_exr,
)


class TestWaterPresets(unittest.TestCase):
    def test_all_presets_valid_roundtrip_and_strict_json(self) -> None:
        presets = list_presets()
        self.assertGreaterEqual(len(presets), 8)
        self.assertEqual(tuple(p.name for p in presets), PRESET_NAMES)
        for preset in presets:
            stepping = preset.config.validate()
            self.assertLessEqual(stepping.courant, 0.65)
            est = preset.config.estimate_resources()
            self.assertGreater(est.estimated_ram_bytes, 0)
            self.assertGreater(est.estimated_disk_bytes, 0)

            rt = config_from_dict(config_to_dict(preset.config))
            self.assertEqual(rt, preset.config)

            pdict = preset_to_dict(preset.name)
            encoded = dumps_strict_json(pdict)
            self.assertEqual(json.loads(encoded)["name"], preset.name)

            ld = preset.lookdev
            self.assertIn(ld.projection_mode, ("GOBO_PLUS_ABSORPTION", "LIGHT_GOBO", "SHADER_PROJECTION"))
            self.assertGreaterEqual(ld.caustic_strength, 0.0)
            self.assertLessEqual(ld.caustic_strength, 1.0)
            self.assertEqual(len(ld.absorption_rgb), 3)
            self.assertGreaterEqual(ld.absorption_density, 0.0)
            self.assertGreaterEqual(ld.gobo_spread_deg, 0.25)

    def test_lookup_normalization_and_errors(self) -> None:
        self.assertEqual(get_preset("  TROPICAL_LAGOON ").name, "tropical_lagoon")
        self.assertEqual(preset_config_dict("calm_pool")["mode"], "periodic")
        with self.assertRaises(ConfigValidationError):
            get_preset("does_not_exist")
        with self.assertRaises(ConfigValidationError):
            get_preset(123)  # type: ignore[arg-type]

    def test_cli_list_dump_bake_and_mutual_exclusion(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main(["list-presets", "--names-only"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue()), list(PRESET_NAMES))

        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main(["list-presets"])
        self.assertEqual(rc, 0)
        full_list = json.loads(out.getvalue())
        self.assertEqual(len(full_list), len(PRESET_NAMES))
        self.assertIn("lookdev", full_list[0])

        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main(["dump-default-config", "--preset", "tropical_lagoon"])
        self.assertEqual(rc, 0)
        dumped = json.loads(out.getvalue())
        self.assertTrue(dumped["dispersion"])
        self.assertEqual(dumped["domain_size_m"], 8.0)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg_path = tdir / "base.json"
            cfg_path.write_text(dumps_strict_json(dumped), encoding="utf-8", newline="\n")

            # --preset and --config together must exit 2
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = cli.main(
                    ["bake", "--preset", "rainstorm", "--config", str(cfg_path), "--out", str(tdir / "bad")]
                )
            self.assertEqual(rc, 2)

            # Bake with --preset and CLI overrides
            bake_dir = tdir / "rain_bake"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = cli.main(
                    [
                        "bake",
                        "--preset",
                        "rainstorm",
                        "--resolution",
                        "32",
                        "--num-frames",
                        "2",
                        "--warmup-frames",
                        "2",
                        "--out",
                        str(bake_dir),
                        "--quiet",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((bake_dir / "manifest.json").is_file())
            manifest = json.loads((bake_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["config"]["rain"]["enabled"])
            self.assertEqual(manifest["config"]["resolution"], 32)

    def test_cpu_bakes_for_representative_presets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for name, expected_mode in (
                ("calm_pool", "periodic"),
                ("rainstorm", "periodic"),
                ("fountain_plunge", "bounded"),
                ("swimmer_wake", "periodic"),
            ):
                base = preset_config_dict(name)
                base["resolution"] = 32
                base["num_frames"] = 2
                base["warmup_frames"] = 2
                cfg = config_from_dict(base)
                out_dir = tdir / name
                manifest = bake_sequence_to_dir(cfg, out_dir)
                self.assertEqual(manifest["config"]["mode"], expected_mode)
                caustics, _meta = read_exr(out_dir / "caustics_0001.exr")
                self.assertTrue(bool(np.all(np.isfinite(caustics))))
                self.assertGreater(float(np.max(caustics)), 0.0)


if __name__ == "__main__":
    unittest.main()
