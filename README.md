# BasinFX (`hoy-water-caustics`)

Lightweight, **zero-external-dependency** Blender 5.2+ extension and CPU-only CLI baker for physically coupled **heightfield water ripples** and **unclipped linear FP32/FP16 HDR OpenEXR caustics**.

Designed for animated Cycles walkthroughs and short multi-shot clips (pools, plunge pools, hot tubs, fountains, shallow coves, rain ripples, and wakes) where path-traced caustics are slow or flickery and full 3D fluid solvers are overkill.

## Key Features

- **Zero External Dependencies:** Runs strictly on Blender 5.2+'s bundled Python 3.13 + `numpy` + `OpenImageIO` (`pip install`, Node.js, or browser runtimes are not required).
- **CPU-Only Periodic & Bounded Wave Solver:** `periodic` (seamless wrap tiling) and `bounded` (reflective Neumann walls) 2D heightfield solver with CFL-checked auto-substepping, deterministic seeds, ambient spectrum, rain, oscillating jets, moving wake paths, and optional seamless `--loop` mode.
- **Unclipped HDR OpenEXR Caustics:** Vectorized bilinear ray splatting producing `height_####.exr` (1-ch `Y`), `normal_####.exr` (3-ch), and `caustics_####.exr` (3-ch linear HDR irradiance multiplier; mean ≈ `1.0` for fully wet periodic cases with sufficient energy, unclipped peaks can exceed `1.0`), plus optional 3-channel RGB IOR-offset dispersion (`--dispersion`).
- **8 Built-In Presets:** `calm_pool`, `tropical_lagoon`, `rainstorm`, `fountain_plunge`, `hot_tub`, `swimmer_wake`, `shallow_cove`, and `murky_pond`.
- **Non-Planar Water Surfaces & Bathymetry:** Supports signed elevation offsets (`--surface-height` EXR or automatic top-surface raycast sampling from the Blender water mesh) and variable-depth floor maps (`--bathymetry`: square, resolution-matched, finite float EXR, downward depth `D >= 0` in meters).
- **Breaking-Wave Foam & GN Spray:** Opt-in `--foam` pass (`foam_####.exr`: R crest foam, G shoreline foam, B splash mask) paired with Cycles whitewater shading and an interactive ballistic Geometry Nodes spray modifier (`hoy_water.build_gn_spray_rig`).
- **3 Cycles Projection Modes:** `GOBO_PLUS_ABSORPTION` (collimated `AREA` light gobo with floor-only Light Linking + Beer-Lambert floor), `LIGHT_GOBO` (gobo only), and `SHADER_PROJECTION` (direct floor-shader Snell projection; auto-selected on variable bathymetry or non-planar water). Clamps `AREA` spread to `>= 0.25°` when `gobo_auto_sharpness=True` (warns in manual mode) and applies `LightPath.Is Shadow Ray` water bypass.
- **Live Viewport Ripple Rig:** Standalone Geometry Nodes Simulation Zone modifier (`hoy_water.build_gn_ripple_rig`).
- **Configurable Fountain Stream, Impact Contact & Physika Adapter Rigs:** Non-destructive Geometry Nodes and shader rigs for arc-length fountain breakup with persistent droplets, water-surface impact ripples/craters/ragged foam/splash crowns, and optional fitting against imported 3D liquid meshes.

## Installation (Blender 5.2+)

### From a Release ZIP (Recommended)

1. Download `hoy_water_caustics_ext-0.1.0.zip` from [GitHub Releases](https://github.com/HoYin1600p/BasinFX/releases) (or build it from source below).
2. Either **drag and drop** the `.zip` onto an open Blender 5.2+ window, or navigate to **`Edit → Preferences → Get Extensions → Install from Disk...`** and select the `.zip`.
3. Open the 3D Viewport sidebar (`N` → **HoY Water**).

For automated CLI installs into your normal Blender profile (do **not** combine `--factory-startup` with `-e`, or Blender saves factory preferences over your existing config):

```bash
blender -b --python-exit-code 1 --command extension install-file -r user_default -e hoy_water_caustics_ext-0.1.0.zip
```

For an **isolated** profile install (leaves your main Blender preferences untouched — create both directories first):

```bash
mkdir -p ./blender_isolated/config ./blender_isolated/extensions
BLENDER_USER_CONFIG="$PWD/blender_isolated/config" \
BLENDER_USER_EXTENSIONS="$PWD/blender_isolated/extensions" \
blender -b --python-exit-code 1 --command extension install-file -r user_default -e hoy_water_caustics_ext-0.1.0.zip
```

### Build the Extension ZIP from Source

The packager stages the extension, vendors `hoy_water_caustics/*.py` plus `LICENSE`, validates the manifest and archive with Blender, and checks that no bytecode is included:

```bash
python tools/build_extension.py --output-dir dist
```

It resolves Blender via `BLENDER_EXE` env var → `blender` on `PATH` → standard OS install location (pass `--blender-exe <path>` to override explicitly). Install the resulting `dist/hoy_water_caustics_ext-0.1.0.zip` as above.

## Headless CLI Quickstart

Run with **Blender's bundled Python** (denoted `BLENDER_PY` below; it already includes `numpy` and `OpenImageIO`), with `CUDA_VISIBLE_DEVICES=-1` and `PYTHONDONTWRITEBYTECODE=1` to keep bakes CPU-only and clean:

```bash
# Example: BLENDER_PY="/path/to/blender/5.2/python/bin/python3.13" (or python.exe on Windows)

# List built-in presets (JSON or names only)
CUDA_VISIBLE_DEVICES=-1 "$BLENDER_PY" -B -m hoy_water_caustics.cli list-presets --names-only

# Dump default or preset simulation config JSON
CUDA_VISIBLE_DEVICES=-1 "$BLENDER_PY" -B -m hoy_water_caustics.cli dump-default-config --preset calm_pool --out /tmp/config.json

# Validate a config JSON (CFL stability, bounds, emitter settings)
CUDA_VISIBLE_DEVICES=-1 "$BLENDER_PY" -B -m hoy_water_caustics.cli validate-config --config /tmp/config.json

# Bake a seamless 56-frame periodic pool sequence with rain and RGB IOR-offset dispersion
CUDA_VISIBLE_DEVICES=-1 "$BLENDER_PY" -B -m hoy_water_caustics.cli bake --out ./water_out \
  --mode periodic --resolution 512 --num-frames 56 --fps 24 --loop \
  --domain-size 4.0 --depth 1.4 --ior 1.333 --dispersion \
  --rain --rain-rate 6.0 --rain-radius 0.09 --rain-amp 0.18 \
  --sun-dir "0.25,-0.20,-0.947" --overwrite

# Bake from a preset with breaking-wave foam and splash mask
CUDA_VISIBLE_DEVICES=-1 "$BLENDER_PY" -B -m hoy_water_caustics.cli bake --out ./hot_tub_out --preset hot_tub --foam --overwrite

# Bounded non-planar river/pool with bathymetry and signed rest surface height EXRs
CUDA_VISIBLE_DEVICES=-1 "$BLENDER_PY" -B -m hoy_water_caustics.cli bake --out ./river_out \
  --mode bounded --surface-height river_surface.exr --bathymetry river_bed.exr --overwrite
```

Every bake writes `height_####.exr`, `normal_####.exr`, `caustics_####.exr`, optional `surface_height.exr`, optional `foam_####.exr`, and a strict JSON `manifest.json` recording seed, domain, optics, and energy/loop statistics.

## Blender Operators & Scriptable Rigs

All operators live under `hoy_water.*` and read/write `scene.hoy_water_caustics`:

- **Core baking & shading:**
  - `hoy_water.apply_water_preset` — apply a curated preset's simulation and Cycles lookdev defaults.
  - `hoy_water.bake_sequence` — run the CPU baker from the N-panel (auto-sampling non-planar water meshes when enabled; also updates `scene.render.fps` to match the baked sequence).
  - `hoy_water.apply_water_caustic_rig` — wire validated EXR sequences into Cycles shaders, gobo light, Light Linking, and Beer-Lambert floor absorption (auto-rehooks and re-clamps any active impact contact rig). **Note:** when `apply_h3_cycles_preset=True` (default), it switches the render engine to Cycles, disables reflective/refractive caustics, enables OpenImageDenoise (`FAST`), sets `AgX` view transform, disables texture cache, enables persistent data, and sets `compression=0`; `detach_water_caustic_rig` does **not** restore those scene render settings (set `apply_h3_cycles_preset=False` to leave them untouched). Existing floor shaders are left untouched only when the effective projection mode stays `LIGHT_GOBO` (variable bathymetry, non-planar water, or emergent geometry auto-switches to `SHADER_PROJECTION` unless `allow_planar_gobo_on_bathymetry=True`).
  - `hoy_water.detach_water_caustic_rig` — non-destructively restore original materials/Light Linking and remove managed modifiers (including any attached impact contact rig).
  - `hoy_water.build_gn_ripple_rig` — attach the standalone interactive Geometry Nodes Simulation Zone ripple modifier.
  - `hoy_water.build_gn_spray_rig` — attach the ballistic Geometry Nodes spray modifier driven by `foam_####.exr` channel B.
- **Configurable fountain stream, water impact & Physika adapter rigs** (`hoy_water_caustics/impact_spots.py`, `blender_ext/hoy_water_caustics_ext/fountain_rigs.py`):
  - `hoy_water.apply_impact_contact_rig` — non-destructive `Simple` Subsurf (`HoY_ImpactSubdiv`, clamped together with managed `HoY_Water_Subsurf` using the topology-aware face estimator (`sum(polygon.loop_total) * 4^(total_subsurf - 1)` for `total_subsurf > 0`, else `base_faces`, `<= 250,000`)), local-to-world evaluation / world-to-local displacement concentric ripples + plunge craters + ragged noise-warped `"impact_foam"` (`HoY_GN_WaterImpactRipples`, ordered after `SUBSURF` modifiers and before `HoY_GN_SplashSpray`), idempotent `HoY_ImpactFoamLayer` shader splice with shadow-ray bypass and drift driver, and persistent rebounding splash crowns launching from raycasted per-spot rest surface Z (fallback: `water_z`). Enforces safety caps (`<= 64` spots, `<= 50,000` weighted splash droplets).
  - `hoy_water.build_fountain_stream_rig` — exact ballistic arc-length breakup (`compute_fountain_arc_specs`, measuring only the visible above-water arc even for submerged nozzles), tip-safe varicose beading (`HoY_GN_TubeBeading`), optional center geyser/crown, persistent `1.0x`-gravity droplets (assumes approximately horizontal water `water_z`), and automatic `impact_spots_json` sync.
  - `hoy_water.fit_physika_breakup_rig` — attaches `HoY_GN_PhysikaBreakup` (overwrites `"velocity"` attribute with an analytic radial/vertical velocity field for Cycles motion blur + scrolling post-apex erosion) to an imported fluid mesh, fits persistent outer-branch droplets across sampled cache frames, clusters secondary landing spots (`<= 1.48 m` radius), restores `scene.frame_current`, and syncs `impact_spots_json` (skipped with a warning when all jets fall back). Current sampling windows are tuned for roughly `~1.15 m` peak / `~1 m` landing-radius horizontal-water fountains; any jet with zero usable samples emits a warning and falls back to default window coordinates.
  - `hoy_water.clear_fountain_contact_rigs` — safely removes positively owned fountain/contact/Physika helper objects, modifiers, and shader splices in two passes (never touches unrelated identically named modifiers or unowned backup materials), and restores saved Cycles motion-blur settings on every affected scene.

### Scripted Workflow: Apply Baked Sequence, Then Add Fountain & Impact Contact

```python
import bpy

props = bpy.context.scene.hoy_water_caustics
props.output_dir = "/abs/path/to/water_out"  # avoid "//..." in unsaved .blend files
props.last_manifest_path = ""                 # clear so output_dir/manifest.json is loaded
props.water_object = bpy.data.objects["Water"]  # match mesh size to domain_size_m
props.floor_object = bpy.data.objects["Floor"]  # distinct mesh required for GOBO modes
props.sun_object = None  # or assign a SUN whose rotation matches the baked --sun-dir
# Note: CLI bakes do not auto-sync scene.render.fps; match scene.render.fps to manifest fps.
# Note: GOBO_PLUS_ABSORPTION / SHADER_PROJECTION replace linked floor textures with constants;
#       LIGHT_GOBO keeps an existing floor shader only when effective mode stays LIGHT_GOBO
#       (bathymetry/non-planar/emergent water auto-switches to SHADER_PROJECTION unless allow_planar_gobo_on_bathymetry=True).
bpy.ops.hoy_water.apply_water_caustic_rig()

# Optional fountain stream breakup + impact contact (water must have a node-based material
# for HoY_ImpactFoamLayer, which apply_water_caustic_rig() creates; clear fountain_origin_object
# when specifying fountain_origin_xy directly).
props.fountain_origin_object = None
props.fountain_origin_xy = (0.0, 0.0)
props.fountain_jet_count = 8
props.fountain_breakup_arc_fraction = 0.56
bpy.ops.hoy_water.build_fountain_stream_rig()  # auto-syncs impact_spots_json

props.impact_foam_ramp_min = 0.12
props.impact_foam_peak_opacity = 0.62
props.impact_include_pedestal_ring = False
bpy.ops.hoy_water.apply_impact_contact_rig()
```

## Running Tests

Run the CPU and isolated headless Blender 5.2+ test suite using Blender's bundled Python (zero GPU required):

```bash
CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 "$BLENDER_PY" -B -m unittest discover -s tests -v
```

Set `BLENDER_EXE` if Blender 5.2+ is installed outside `PATH` or the default platform path. The optional live GPU verification harness (`tools/verify_stage3_gpu.py`) requires **Windows + Win32 Job Objects + an RTX 5080 OptiX device**, defaults to workstation lock/profile paths (pass `--allow-custom-lock-path` together with `--lock-path` or `HOY_GPU_LOCK_PATH` — standalone `--lock-path` is rejected — and `--luxcore-profile` to override), and does **not** expose `--force-gpu`.

## Why Not Wrap `jeantimex/webgpu-water` Directly?

An architectural review concluded that wrapping the browser demo via headless Chrome/Playwright/WebGPU introduces the wrong runtime, `rgba8unorm` LDR caustic clipping, hardcoded domain/IOR constants, non-deterministic `requestAnimationFrame` timing, and unverified `public/` media assets. This project re-implements the underlying wave/refraction concepts cleanly in pure Python + NumPy + OpenImageIO with zero browser or external asset dependencies.

## License & Third-Party Notices

- License: **[`LICENSE`](LICENSE)** (MIT, `Copyright (c) 2026 HoYin1600p`)
- Algorithmic references & excluded upstream assets: **[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)**
