"""HoY Water Caustics Blender 5.2 LTS Extension."""

import logging

import bpy
from bpy.app.handlers import persistent

from . import _core_bridge
from . import _rig_ownership as own_mod
from . import operators

_log = logging.getLogger(__name__)

_RECONCILE_TIMER_PENDING = False
_PRESET_ENUM_ITEMS: list[tuple[str, str, str]] = []


def _get_preset_enum_items(_self, _context):
    if not _PRESET_ENUM_ITEMS:
        presets_mod = _core_bridge.load_presets_module()
        _PRESET_ENUM_ITEMS.extend(
            (p.name, p.label, p.description) for p in presets_mod.list_presets()
        )
    return _PRESET_ENUM_ITEMS


def _deferred_reconcile():
    global _RECONCILE_TIMER_PENDING
    _RECONCILE_TIMER_PENDING = False
    try:
        own_mod.reconcile_orphaned_rigs()
    except Exception as exc:  # noqa: BLE001
        _log.debug("Deferred orphan reconcile failed: %s", exc)
    return None


def _schedule_deferred_reconcile() -> None:
    global _RECONCILE_TIMER_PENDING
    if _RECONCILE_TIMER_PENDING:
        return
    if not own_mod.has_orphaned_rigs():
        return
    _RECONCILE_TIMER_PENDING = True
    try:
        bpy.app.timers.register(_deferred_reconcile, first_interval=0.01)
    except Exception:  # noqa: BLE001
        _RECONCILE_TIMER_PENDING = False


@persistent
def _on_load_post(_dummy):
    _schedule_deferred_reconcile()


@persistent
def _on_depsgraph_update_post(_scene, _depsgraph):
    _schedule_deferred_reconcile()


class HoyWaterCausticsProperties(bpy.types.PropertyGroup):
    # Presets
    preset_name: bpy.props.EnumProperty(
        name="Preset",
        description="Built-in water simulation and lookdev preset",
        items=_get_preset_enum_items,
    )

    # Paths
    output_dir: bpy.props.StringProperty(
        name="Output Directory",
        subtype="DIR_PATH",
        default="//water_caustics",
    )
    overwrite: bpy.props.BoolProperty(
        name="Overwrite",
        default=False,
    )
    bathymetry_path: bpy.props.StringProperty(
        name="Bathymetry EXR",
        subtype="FILE_PATH",
        default="",
    )
    surface_height_path: bpy.props.StringProperty(
        name="Surface Height EXR",
        subtype="FILE_PATH",
        default="",
        description="Optional signed rest water surface elevation offset EXR (meters relative to nominal plane)",
    )
    auto_sample_water_surface: bpy.props.BoolProperty(
        name="Auto-Sample Water Mesh Surface",
        default=True,
        description="Automatically sample non-planar Water Object Z offsets into surface_height EXR during bake when no external Surface Height EXR is set",
    )

    # Simulation core
    resolution: bpy.props.IntProperty(name="Resolution", default=512, min=16, max=4096)
    num_frames: bpy.props.IntProperty(name="Frames", default=56, min=1, max=10000)
    start_frame: bpy.props.IntProperty(name="Start Frame", default=1, min=0, max=1000000)
    fps: bpy.props.FloatProperty(name="FPS", default=24.0, min=0.01, max=240.0)
    mode: bpy.props.EnumProperty(
        name="Boundary Mode",
        items=[
            ("periodic", "Periodic", "Seamless tiling water domain"),
            ("bounded", "Bounded", "Reflecting Neumann boundary walls"),
        ],
        default="periodic",
    )
    domain_size_m: bpy.props.FloatProperty(name="Domain Size (m)", default=4.0, min=0.05, max=1000.0)
    depth_m: bpy.props.FloatProperty(name="Depth (m)", default=1.4, min=0.01, max=200.0)
    wave_speed_m_s: bpy.props.FloatProperty(name="Wave Speed (m/s)", default=1.1, min=0.01, max=100.0)
    damping_per_s: bpy.props.FloatProperty(name="Damping (1/s)", default=0.65, min=0.0, max=50.0)
    substeps: bpy.props.IntProperty(name="Substeps", default=2, min=1, max=256)
    auto_substep: bpy.props.BoolProperty(name="Auto Substep (CFL)", default=True)
    loop: bpy.props.BoolProperty(name="Seamless Loop", default=True)
    warmup_frames: bpy.props.IntProperty(name="Warmup Frames", default=72, min=0, max=2000)
    seed_str: bpy.props.StringProperty(name="Seed", default="42", maxlen=20)
    max_ram_mb: bpy.props.IntProperty(name="Max RAM Budget (MB)", default=4096, min=64, max=65536)

    # Optics & EXR encoding
    ior: bpy.props.FloatProperty(name="IOR", default=1.333, min=1.0, max=2.5)
    rays_per_cell_axis: bpy.props.IntProperty(name="Rays / Cell Axis", default=2, min=1, max=4)
    dispersion: bpy.props.BoolProperty(name="Dispersion", default=False)
    dispersion_delta: bpy.props.FloatProperty(name="Dispersion Delta", default=0.004, min=0.0001, max=0.1)
    blur_px: bpy.props.FloatProperty(name="Blur (px)", default=0.65, min=0.0, max=16.0)
    caustics_max_peak: bpy.props.FloatProperty(
        name="Caustics Max Peak",
        default=0.0,
        min=0.0,
        max=10000.0,
        description="Soft-knee HDR peak cap during bake (0.0 disables; enabled values must be >= 1.5)",
    )
    grazing_blur_scale: bpy.props.BoolProperty(
        name="Grazing Blur Scale",
        default=False,
        description="Scale caustics Gaussian blur radius at grazing sun elevations",
    )
    sun_object: bpy.props.PointerProperty(
        name="Sun Object",
        type=bpy.types.Object,
        poll=lambda _self, obj: obj.type == "LIGHT" and obj.data.type == "SUN",
    )
    sun_dir: bpy.props.FloatVectorProperty(
        name="Sun Direction",
        size=3,
        default=(0.25, -0.20, -0.947),
    )
    gobo_sun_energy: bpy.props.FloatProperty(name="Gobo Sun Energy", default=5.0, min=0.0)
    gobo_spread_deg: bpy.props.FloatProperty(name="Gobo Spread (deg)", default=0.25, min=0.0, max=5.0)
    gobo_auto_sharpness: bpy.props.BoolProperty(name="Auto Gobo Sharpness", default=True)
    bit_depth: bpy.props.EnumProperty(
        name="Bit Depth",
        items=[
            ("float32", "Float32", "Full 32-bit linear OpenEXR"),
            ("float16", "Float16", "Half 16-bit linear OpenEXR"),
        ],
        default="float32",
    )
    compression: bpy.props.EnumProperty(
        name="Compression",
        items=[
            ("zips", "ZIPS", "Single-scanline lossless ZIP"),
            ("zip", "ZIP", "16-scanline lossless ZIP"),
        ],
        default="zips",
    )

    # Emitters
    spectrum_enabled: bpy.props.BoolProperty(name="Ambient Spectrum", default=True)
    spectrum_num_modes: bpy.props.IntProperty(name="Spectrum Modes", default=16, min=1, max=128)
    spectrum_max_k: bpy.props.IntProperty(name="Max Wavenumber (0=Auto)", default=0, min=0, max=1024)
    spectrum_amp_m: bpy.props.FloatProperty(name="Spectrum Amp (m)", default=0.015, min=0.0, max=0.5)

    rain_enabled: bpy.props.BoolProperty(name="Rain", default=True)
    rain_rate_hz: bpy.props.FloatProperty(name="Rain Rate (Hz)", default=6.0, min=0.0, max=500.0)
    rain_radius_m: bpy.props.FloatProperty(name="Rain Radius (m)", default=0.09, min=0.001, max=500.0)
    rain_amp_m: bpy.props.FloatProperty(name="Rain Amp (m/s)", default=0.18, min=0.0, max=2.0)

    jet_enabled: bpy.props.BoolProperty(name="Jet", default=False)
    jet_x_m: bpy.props.FloatProperty(name="Jet X (m)", default=0.0)
    jet_y_m: bpy.props.FloatProperty(name="Jet Y (m)", default=0.0)
    jet_radius_m: bpy.props.FloatProperty(name="Jet Radius (m)", default=0.14, min=0.001, max=500.0)
    jet_amp_m: bpy.props.FloatProperty(name="Jet Amp (m/s^2)", default=0.15, min=0.0, max=10.0)
    jet_freq_hz: bpy.props.FloatProperty(name="Jet Freq (Hz)", default=2.0, min=0.001, max=60.0)
    jet_phase_rad: bpy.props.FloatProperty(name="Jet Phase (rad)", default=0.0)

    wake_enabled: bpy.props.BoolProperty(name="Wake", default=False)
    wake_radius_m: bpy.props.FloatProperty(name="Wake Radius (m)", default=0.20, min=0.001, max=500.0)
    wake_amp_m: bpy.props.FloatProperty(name="Wake Amp", default=0.25, min=0.0, max=10.0)
    wake_waypoints_json: bpy.props.StringProperty(
        name="Wake Waypoints JSON",
        default="[[0.0,-0.8,0.0],[0.5,0.8,0.0],[1.0,-0.8,0.0]]",
    )

    # Foam & Splash
    foam_enabled: bpy.props.BoolProperty(name="Bake Foam & Splash Mask", default=False)
    foam_steepness_threshold: bpy.props.FloatProperty(
        name="Steepness Threshold", default=0.25, min=0.001, max=10.0
    )
    foam_curvature_threshold: bpy.props.FloatProperty(
        name="Curvature Threshold", default=8.0, min=0.001, max=1000.0
    )
    foam_decay_per_s: bpy.props.FloatProperty(
        name="Foam Decay (1/s)", default=1.4, min=0.01, max=50.0
    )
    foam_shore_depth_m: bpy.props.FloatProperty(
        name="Shore Depth (m)", default=0.18, min=0.0, max=50.0
    )
    foam_splash_threshold: bpy.props.FloatProperty(
        name="Splash Threshold", default=0.45, min=0.001, max=10.0
    )
    foam_advect_strength: bpy.props.FloatProperty(
        name="Advect Strength", default=0.25, min=0.0, max=5.0
    )
    foam_strength: bpy.props.FloatProperty(name="Crest Foam Strength", default=0.85, min=0.0, max=2.0)
    shore_foam_strength: bpy.props.FloatProperty(name="Shore Foam Strength", default=0.85, min=0.0, max=2.0)
    foam_color: bpy.props.FloatVectorProperty(
        name="Foam Color", subtype="COLOR", size=3, default=(0.94, 0.96, 0.98), min=0.0, max=1.0
    )
    foam_roughness: bpy.props.FloatProperty(name="Foam Roughness", default=0.45, min=0.0, max=1.0)
    spray_density: bpy.props.FloatProperty(
        name="Spray Density (per m²/s)", default=2400.0, min=0.0, max=100000.0
    )
    spray_threshold: bpy.props.FloatProperty(name="Spray Mask Threshold", default=0.15, min=0.001, max=1.0)
    spray_launch_speed: bpy.props.FloatProperty(name="Spray Launch Speed (m/s)", default=1.6, min=0.0, max=30.0)
    spray_droplet_radius: bpy.props.FloatProperty(name="Droplet Radius (m)", default=0.015, min=0.001, max=1.0)

    # Rig & lookdev
    water_object: bpy.props.PointerProperty(
        name="Water Object",
        type=bpy.types.Object,
        poll=lambda _self, obj: obj.type == "MESH",
    )
    floor_object: bpy.props.PointerProperty(
        name="Floor Object",
        type=bpy.types.Object,
        poll=lambda _self, obj: obj.type == "MESH",
    )
    projection_mode: bpy.props.EnumProperty(
        name="Projection Mode",
        items=[
            ("GOBO_PLUS_ABSORPTION", "Gobo + Absorption", "AREA gobo caustics plus Beer-Lambert floor"),
            ("LIGHT_GOBO", "Light Gobo Only", "AREA gobo caustics; floor material untouched"),
            ("SHADER_PROJECTION", "Shader Projection", "Direct floor shader caustics and Beer-Lambert"),
        ],
        default="GOBO_PLUS_ABSORPTION",
    )
    allow_planar_gobo_on_bathymetry: bpy.props.BoolProperty(
        name="Allow Planar Gobo on Bathymetry",
        default=False,
    )
    use_true_displacement: bpy.props.BoolProperty(name="True Displacement", default=False)
    caustic_strength: bpy.props.FloatProperty(name="Caustic Strength", default=1.0, min=0.0, max=1.0)
    absorption_rgb: bpy.props.FloatVectorProperty(
        name="Absorption RGB",
        size=3,
        default=(0.22, 0.055, 0.035),
        min=0.0,
        max=20.0,
    )
    absorption_density: bpy.props.FloatProperty(name="Absorption Density", default=1.0, min=0.0, max=50.0)
    apply_h3_cycles_preset: bpy.props.BoolProperty(name="Apply H3 Cycles Preset", default=True)

    # Domain / Horizon (F3)
    use_custom_center_xy: bpy.props.BoolProperty(
        name="Use Custom Center XY",
        default=False,
        description="Override the world domain center XY during bake, apply, and GN spray",
    )
    domain_center_xy: bpy.props.FloatVectorProperty(
        name="Domain Center XY",
        size=2,
        default=(0.0, 0.0),
        description="World XY center used when Use Custom Center XY is enabled",
    )
    tile_world_xy: bpy.props.BoolProperty(
        name="Tile World XY",
        default=False,
        description="Force REPEAT world-XY tiling for caustics, water, and spray",
    )
    offshore_fade_start_m: bpy.props.FloatProperty(
        name="Offshore Fade Start (m)",
        default=0.0,
        min=0.0,
        description="Radius from domain center where offshore fade begins",
    )
    offshore_fade_end_m: bpy.props.FloatProperty(
        name="Offshore Fade End (m)",
        default=0.0,
        min=0.0,
        description="Radius from domain center where caustics, waves, and foam fade to zero (0 disables)",
    )

    # Splices & Receivers (F2, F3, F4, F10)
    splice_into_existing_material: bpy.props.BoolProperty(
        name="Splice Into Floor Material",
        default=False,
        description="Non-destructively splice Beer-Lambert and caustics into existing floor material",
    )
    splice_apply_absorption: bpy.props.BoolProperty(
        name="Splice Apply Absorption",
        default=True,
        description="Include Beer-Lambert absorption when splicing caustics into existing materials",
    )
    splice_into_existing_water: bpy.props.BoolProperty(
        name="Splice Into Water Material",
        default=False,
        description="Clone and splice BasinFX normals, displacement, foam, and shadow bypass into existing water material",
    )
    water_normal_blend: bpy.props.FloatProperty(
        name="Water Normal Blend",
        default=0.85,
        min=0.0,
        max=1.0,
        description="Blend factor between existing water normal and BasinFX wave normal when splicing",
    )
    receiver_collection: bpy.props.PointerProperty(
        name="Receiver Collection",
        type=bpy.types.Collection,
        description="Optional collection of underwater receiver meshes to splice caustics into",
    )
    caustic_contrast: bpy.props.FloatProperty(
        name="Caustic Contrast",
        default=1.0,
        min=0.1,
        max=4.0,
        description="Gamma contrast exponent applied to caustics inside splice node groups",
    )
    caustic_camera_max_peak: bpy.props.FloatProperty(
        name="Camera Max Peak",
        default=0.0,
        min=0.0,
        max=1000.0,
        description="Camera-ray HDR peak cap (0.0 is uncapped; values in (0, 1) are clamped up to 1.0)",
    )

    # Multi-Lighting & Secondary Bake (F5)
    secondary_output_dir: bpy.props.StringProperty(
        name="Secondary Output Dir",
        subtype="DIR_PATH",
        default="",
        description="Optional second baked sequence directory for blending golden-hour caustics",
    )
    caustic_golden_mix: bpy.props.FloatProperty(
        name="Golden Mix",
        default=0.0,
        min=0.0,
        max=1.0,
        description="Blend factor between primary (0) and secondary/golden (1) caustic sequences",
    )
    lighting_preset_mode: bpy.props.EnumProperty(
        name="Lighting Preset",
        items=[
            ("AUTO", "Auto", "Detect DAY/GOLDEN/NIGHT from sun object or world sky"),
            ("DAY", "Day", "Full daytime caustic strength"),
            ("GOLDEN", "Golden", "Golden-hour caustic blend"),
            ("NIGHT", "Night", "Disable caustic strength and gobo energy"),
        ],
        default="AUTO",
    )

    # Water Surface Style & Normals (F9)
    water_shader_style: bpy.props.EnumProperty(
        name="Water Shader Style",
        items=[
            ("GLASS", "Glass", "Glass BSDF water surface"),
            ("REFRACTION", "Refraction", "Refraction BSDF water surface"),
        ],
        default="GLASS",
    )
    auto_fix_open_water_normals: bpy.props.BoolProperty(
        name="Auto-Fix Open Water Normals",
        default=False,
        description="Automatically flip downward-facing open-sheet water components to +Z world normal on apply",
    )

    # Impact Contact Rig (Ripples, Foam, Splashes)
    impact_spots_json: bpy.props.StringProperty(
        name="Impact Spots JSON",
        description="JSON array of [x, y], [x, y, weight], or {'x','y','weight'} world XY landing points",
        default="[]",
    )
    impact_auto_subdivide: bpy.props.BoolProperty(name="Auto Subdivide Low-Poly Water", default=True)
    impact_subdiv_level: bpy.props.IntProperty(name="Subdiv Level", default=7, min=0, max=8)
    impact_ripple_amplitude_m: bpy.props.FloatProperty(name="Ripple Amp (m)", default=0.014, min=0.0, max=0.5)
    impact_crater_depth_m: bpy.props.FloatProperty(name="Crater Depth (m)", default=0.0085, min=0.0, max=0.5)
    impact_ripple_wavelength_scale: bpy.props.FloatProperty(name="Wavelength Scale", default=1.0, min=0.1, max=10.0)
    impact_ripple_pulse_scale: bpy.props.FloatProperty(name="Pulse Rate Scale", default=1.0, min=0.0, max=10.0)
    impact_foam_radius_m: bpy.props.FloatProperty(name="Foam Radius (m)", default=0.115, min=0.01, max=2.0)
    impact_foam_strength: bpy.props.FloatProperty(name="Foam Strength", default=0.72, min=0.0, max=5.0)
    impact_foam_warp_strength: bpy.props.FloatProperty(name="Foam Warp", default=0.060, min=0.0, max=0.5)
    impact_foam_ramp_min: bpy.props.FloatProperty(name="Foam Ramp Min", default=0.12, min=0.0, max=1.0)
    impact_foam_ramp_max: bpy.props.FloatProperty(name="Foam Ramp Max", default=0.58, min=0.01, max=2.0)
    impact_foam_peak_opacity: bpy.props.FloatProperty(name="Foam Peak Opacity", default=0.62, min=0.0, max=1.0)
    impact_foam_noise_scale: bpy.props.FloatProperty(name="Foam Noise Scale", default=28.0, min=0.5, max=200.0)
    impact_foam_drift_speed: bpy.props.FloatProperty(name="Foam Drift / Frame", default=0.008, min=0.0, max=0.2)
    impact_include_pedestal_ring: bpy.props.BoolProperty(name="Include Center Ring", default=False)
    impact_pedestal_radius_m: bpy.props.FloatProperty(name="Center Ring Radius (m)", default=0.27, min=0.02, max=10.0)
    impact_build_splashes: bpy.props.BoolProperty(name="Build Splash Crowns", default=True)
    impact_droplets_per_spot: bpy.props.IntProperty(name="Droplets / Spot", default=120, min=1, max=2000)
    impact_splash_vz_min: bpy.props.FloatProperty(name="Splash Vz Min (m/s)", default=1.05, min=0.1, max=20.0)
    impact_splash_vz_max: bpy.props.FloatProperty(name="Splash Vz Max (m/s)", default=2.35, min=0.1, max=20.0)
    impact_splash_vr_min: bpy.props.FloatProperty(name="Splash Vr Min (m/s)", default=0.25, min=0.0, max=15.0)
    impact_splash_vr_max: bpy.props.FloatProperty(name="Splash Vr Max (m/s)", default=1.15, min=0.0, max=15.0)
    impact_splash_radius_min: bpy.props.FloatProperty(name="Splash Radius Min (m)", default=0.0028, min=0.0005, max=0.1)
    impact_splash_radius_max: bpy.props.FloatProperty(name="Splash Radius Max (m)", default=0.0095, min=0.0005, max=0.1)
    impact_splash_jitter_m: bpy.props.FloatProperty(name="Splash Jitter (m)", default=0.11, min=0.0, max=1.0)
    impact_center_ring_count: bpy.props.IntProperty(name="Center Ring Droplets", default=160, min=0, max=2000)
    impact_seed: bpy.props.IntProperty(name="Impact Seed", default=20261233, min=0)

    # Procedural Fountain Stream & Breakup Rig
    fountain_origin_object: bpy.props.PointerProperty(
        name="Fountain Origin Object",
        type=bpy.types.Object,
        description="Optional nozzle/empty providing world XY origin (overrides Fountain Origin XY)",
    )
    fountain_origin_xy: bpy.props.FloatVectorProperty(name="Origin XY", size=2, default=(0.0, 0.0))
    fountain_nozzle_z_offset: bpy.props.FloatProperty(name="Nozzle Z Offset (m)", default=0.22, min=-5.0, max=50.0)
    fountain_nozzle_radius_m: bpy.props.FloatProperty(name="Nozzle Radius (m)", default=0.115, min=0.0, max=5.0)
    fountain_jet_count: bpy.props.IntProperty(name="Jet Count", default=8, min=1, max=32)
    fountain_peak_height_m: bpy.props.FloatProperty(name="Peak Height (m)", default=1.15, min=0.1, max=30.0)
    fountain_peak_variation_m: bpy.props.FloatProperty(name="Peak Variation (m)", default=0.10, min=0.0, max=10.0)
    fountain_landing_radius_m: bpy.props.FloatProperty(name="Landing Radius (m)", default=0.96, min=0.1, max=30.0)
    fountain_landing_variation_m: bpy.props.FloatProperty(name="Landing Variation (m)", default=0.10, min=0.0, max=10.0)
    fountain_breakup_arc_fraction: bpy.props.FloatProperty(name="Breakup Arc Fraction", default=0.56, min=0.25, max=0.90)
    fountain_breakup_variation: bpy.props.FloatProperty(name="Breakup Variation", default=0.03, min=0.0, max=0.25)
    fountain_tube_radius_m: bpy.props.FloatProperty(name="Tube Radius (m)", default=0.020, min=0.002, max=0.5)
    fountain_beading_amplitude: bpy.props.FloatProperty(name="Beading Amplitude", default=0.24, min=0.0, max=0.8)
    fountain_droplets_per_arc: bpy.props.IntProperty(name="Droplets / Arc", default=260, min=10, max=2000)
    fountain_droplet_spread_m: bpy.props.FloatProperty(name="Droplet Spread (m)", default=0.14, min=0.0, max=1.0)
    fountain_pierce_depth_m: bpy.props.FloatProperty(name="Pierce Depth (m)", default=0.42, min=0.05, max=2.0)
    fountain_underwater_cutoff_m: bpy.props.FloatProperty(name="Underwater Cutoff (m)", default=0.055, min=0.01, max=0.5)
    fountain_include_center_geyser: bpy.props.BoolProperty(name="Include Center Geyser", default=True)
    fountain_center_geyser_height_m: bpy.props.FloatProperty(name="Geyser Height (m)", default=1.42, min=0.2, max=30.0)
    fountain_auto_sync_impact_spots: bpy.props.BoolProperty(name="Auto-Sync Impact Spots", default=True)
    fountain_apply_crisp_shutter: bpy.props.BoolProperty(name="Apply Crisp Shutter", default=False)
    fountain_shutter: bpy.props.FloatProperty(name="Shutter", default=0.18, min=0.01, max=1.0)

    # Physika Liquid Breakup & Impact Fitting Adapter
    physika_liquid_object: bpy.props.PointerProperty(
        name="Physika Liquid Object",
        type=bpy.types.Object,
        poll=lambda _self, obj: obj.type == "MESH",
    )
    physika_jet_count: bpy.props.IntProperty(name="Physika Jet Count", default=8, min=1, max=32)
    physika_erode_r_min_m: bpy.props.FloatProperty(name="Erode R Min (m)", default=0.44, min=0.0, max=20.0)
    physika_erode_r_max_m: bpy.props.FloatProperty(name="Erode R Max (m)", default=0.78, min=0.05, max=20.0)
    physika_erode_z_top_m: bpy.props.FloatProperty(name="Erode Z Top (m)", default=1.12, min=0.0, max=20.0)
    physika_erode_z_bot_m: bpy.props.FloatProperty(name="Erode Z Bottom (m)", default=0.60, min=0.0, max=20.0)
    physika_erode_threshold: bpy.props.FloatProperty(name="Erode Threshold", default=0.88, min=0.0, max=2.0)
    physika_fit_frame_start: bpy.props.IntProperty(name="Fit Frame Start", default=57, min=0)
    physika_fit_frame_end: bpy.props.IntProperty(name="Fit Frame End", default=112, min=0)
    physika_fit_frame_samples: bpy.props.IntProperty(name="Fit Frame Samples", default=5, min=1, max=24)
    physika_outer_snap_r_min_m: bpy.props.FloatProperty(name="Outer Snap R Min (m)", default=0.46, min=0.0, max=20.0)
    physika_vr_min_m_s: bpy.props.FloatProperty(name="Vr Min (m/s)", default=0.55, min=0.0, max=15.0)
    physika_vr_max_m_s: bpy.props.FloatProperty(name="Vr Max (m/s)", default=1.45, min=0.05, max=20.0)
    physika_droplets_per_jet: bpy.props.IntProperty(name="Droplets / Jet", default=240, min=10, max=2000)
    physika_secondary_max_spots: bpy.props.IntProperty(name="Secondary Spots Max", default=8, min=0, max=24)
    physika_secondary_weight: bpy.props.FloatProperty(name="Secondary Spot Weight", default=0.50, min=0.05, max=2.0)
    physika_auto_sync_impact_spots: bpy.props.BoolProperty(name="Auto-Sync Impact Spots", default=True)

    # UI collapsible toggles
    ui_show_impact_contact: bpy.props.BoolProperty(name="Impact Contact & Splashes", default=False)
    ui_show_fountain_stream: bpy.props.BoolProperty(name="Fountain Stream & Breakup", default=False)
    ui_show_physika_adapter: bpy.props.BoolProperty(name="Physika Liquid Adapter", default=False)

    # Status
    last_manifest_path: bpy.props.StringProperty(
        name="Last Manifest",
        subtype="FILE_PATH",
        default="",
    )
    last_generation_id: bpy.props.StringProperty(
        name="Last Generation ID",
        default="",
    )


class HOY_PT_water_caustics(bpy.types.Panel):
    bl_label = "HoY Water Caustics"
    bl_idname = "HOY_PT_water_caustics"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "HoY Water"

    def draw(self, context):
        layout = self.layout
        props = context.scene.hoy_water_caustics

        pbox = layout.box()
        pbox.label(text="Presets")
        pbox.prop(props, "preset_name", text="")
        pbox.operator("hoy_water.apply_water_preset", icon="PRESET")

        box = layout.box()
        box.label(text="Output & Simulation")
        box.prop(props, "output_dir")
        box.prop(props, "overwrite")
        box.prop(props, "bathymetry_path")
        box.prop(props, "surface_height_path")
        box.prop(props, "auto_sample_water_surface")
        box.prop(props, "resolution")
        row = box.row(align=True)
        row.prop(props, "start_frame")
        row.prop(props, "num_frames")
        box.prop(props, "fps")
        box.prop(props, "mode")
        box.prop(props, "domain_size_m")
        box.prop(props, "depth_m")
        box.prop(props, "wave_speed_m_s")
        box.prop(props, "damping_per_s")
        box.prop(props, "auto_substep")
        if not props.auto_substep:
            box.prop(props, "substeps")
        box.prop(props, "loop")
        box.prop(props, "warmup_frames")
        box.prop(props, "seed_str")
        box.prop(props, "max_ram_mb")

        box = layout.box()
        box.label(text="Optics & Encoding")
        box.prop(props, "ior")
        box.prop(props, "rays_per_cell_axis")
        box.prop(props, "dispersion")
        if props.dispersion:
            box.prop(props, "dispersion_delta")
        box.prop(props, "blur_px")
        box.prop(props, "caustics_max_peak")
        box.prop(props, "grazing_blur_scale")
        box.prop(props, "sun_object")
        if props.sun_object is None:
            box.prop(props, "sun_dir")
            box.prop(props, "gobo_sun_energy")
        box.prop(props, "gobo_auto_sharpness")
        box.prop(props, "gobo_spread_deg")
        row = box.row(align=True)
        row.prop(props, "bit_depth")
        row.prop(props, "compression")

        box = layout.box()
        box.label(text="Emitters")
        box.prop(props, "spectrum_enabled")
        if props.spectrum_enabled:
            box.prop(props, "spectrum_num_modes")
            box.prop(props, "spectrum_max_k")
            box.prop(props, "spectrum_amp_m")
        box.prop(props, "rain_enabled")
        if props.rain_enabled:
            box.prop(props, "rain_rate_hz")
            box.prop(props, "rain_radius_m")
            box.prop(props, "rain_amp_m")
        box.prop(props, "jet_enabled")
        if props.jet_enabled:
            row = box.row(align=True)
            row.prop(props, "jet_x_m")
            row.prop(props, "jet_y_m")
            box.prop(props, "jet_radius_m")
            box.prop(props, "jet_amp_m")
            box.prop(props, "jet_freq_hz")
            box.prop(props, "jet_phase_rad")
        box.prop(props, "wake_enabled")
        if props.wake_enabled:
            box.prop(props, "wake_radius_m")
            box.prop(props, "wake_amp_m")
            box.prop(props, "wake_waypoints_json")

        box = layout.box()
        box.label(text="Foam & Splash")
        box.prop(props, "foam_enabled")
        if props.foam_enabled:
            box.prop(props, "foam_steepness_threshold")
            box.prop(props, "foam_curvature_threshold")
            box.prop(props, "foam_decay_per_s")
            box.prop(props, "foam_shore_depth_m")
            box.prop(props, "foam_splash_threshold")
            box.prop(props, "foam_advect_strength")
        box.prop(props, "foam_strength")
        box.prop(props, "shore_foam_strength")
        box.prop(props, "foam_color")
        box.prop(props, "foam_roughness")
        box.prop(props, "spray_density")
        box.prop(props, "spray_threshold")
        box.prop(props, "spray_launch_speed")
        box.prop(props, "spray_droplet_radius")

        box = layout.box()
        box.label(text="Rig & Lookdev")
        box.prop(props, "water_object")
        box.prop(props, "floor_object")
        box.prop(props, "projection_mode")
        box.prop(props, "allow_planar_gobo_on_bathymetry")
        box.prop(props, "use_true_displacement")
        box.prop(props, "caustic_strength")
        box.prop(props, "absorption_rgb")
        box.prop(props, "absorption_density")
        box.prop(props, "apply_h3_cycles_preset")

        dbox = box.box()
        dbox.label(text="Domain & Horizon")
        dbox.prop(props, "use_custom_center_xy")
        if props.use_custom_center_xy:
            dbox.prop(props, "domain_center_xy")
        dbox.prop(props, "tile_world_xy")
        row = dbox.row(align=True)
        row.prop(props, "offshore_fade_start_m")
        row.prop(props, "offshore_fade_end_m")

        wbox = box.box()
        wbox.label(text="Water Style & Normals")
        wbox.prop(props, "water_shader_style")
        wbox.prop(props, "auto_fix_open_water_normals")
        wbox.operator("hoy_water.fix_water_normals", icon="NORMALS_FACE")

        sbox = box.box()
        sbox.label(text="Splices & Receivers")
        sbox.prop(props, "splice_into_existing_material")
        if props.splice_into_existing_material:
            sbox.prop(props, "splice_apply_absorption")
        sbox.prop(props, "splice_into_existing_water")
        if props.splice_into_existing_water:
            sbox.prop(props, "water_normal_blend")
        sbox.prop(props, "receiver_collection")
        sbox.prop(props, "caustic_contrast")
        sbox.prop(props, "caustic_camera_max_peak")

        lbox = box.box()
        lbox.label(text="Multi-Lighting")
        lbox.prop(props, "secondary_output_dir")
        lbox.prop(props, "caustic_golden_mix")
        lbox.prop(props, "lighting_preset_mode")
        lbox.operator("hoy_water.sync_lighting_preset", icon="LIGHT_SUN")

        col = layout.column(align=True)
        col.operator("hoy_water.bake_sequence", icon="RENDER_ANIMATION")
        col.operator("hoy_water.apply_water_caustic_rig", icon="SHADERFX")
        col.operator("hoy_water.detach_water_caustic_rig", icon="X")
        col.operator("hoy_water.build_gn_ripple_rig", icon="GEOMETRY_NODES")
        col.operator("hoy_water.build_gn_spray_rig", icon="PARTICLES")

        ibox = layout.box()
        ibox.prop(
            props,
            "ui_show_impact_contact",
            icon="TRIA_DOWN" if props.ui_show_impact_contact else "TRIA_RIGHT",
            emboss=False,
        )
        if props.ui_show_impact_contact:
            ibox.prop(props, "impact_spots_json")
            ibox.prop(props, "impact_auto_subdivide")
            if props.impact_auto_subdivide:
                ibox.prop(props, "impact_subdiv_level")
            ibox.prop(props, "impact_ripple_amplitude_m")
            ibox.prop(props, "impact_crater_depth_m")
            ibox.prop(props, "impact_ripple_wavelength_scale")
            ibox.prop(props, "impact_ripple_pulse_scale")
            ibox.prop(props, "impact_foam_radius_m")
            ibox.prop(props, "impact_foam_strength")
            ibox.prop(props, "impact_foam_warp_strength")
            ibox.prop(props, "impact_foam_ramp_min")
            ibox.prop(props, "impact_foam_ramp_max")
            ibox.prop(props, "impact_foam_peak_opacity")
            ibox.prop(props, "impact_foam_noise_scale")
            ibox.prop(props, "impact_foam_drift_speed")
            ibox.prop(props, "impact_include_pedestal_ring")
            if props.impact_include_pedestal_ring:
                ibox.prop(props, "impact_pedestal_radius_m")
                ibox.prop(props, "impact_center_ring_count")
            ibox.prop(props, "impact_build_splashes")
            if props.impact_build_splashes:
                ibox.prop(props, "impact_droplets_per_spot")
                row = ibox.row(align=True)
                row.prop(props, "impact_splash_vz_min")
                row.prop(props, "impact_splash_vz_max")
                row = ibox.row(align=True)
                row.prop(props, "impact_splash_vr_min")
                row.prop(props, "impact_splash_vr_max")
                row = ibox.row(align=True)
                row.prop(props, "impact_splash_radius_min")
                row.prop(props, "impact_splash_radius_max")
                ibox.prop(props, "impact_splash_jitter_m")
            ibox.prop(props, "impact_seed")
            ibox.operator("hoy_water.apply_impact_contact_rig", icon="MOD_WAVE")

        fbox = layout.box()
        fbox.prop(
            props,
            "ui_show_fountain_stream",
            icon="TRIA_DOWN" if props.ui_show_fountain_stream else "TRIA_RIGHT",
            emboss=False,
        )
        if props.ui_show_fountain_stream:
            fbox.prop(props, "fountain_origin_object")
            if props.fountain_origin_object is None:
                fbox.prop(props, "fountain_origin_xy")
            fbox.prop(props, "fountain_nozzle_z_offset")
            fbox.prop(props, "fountain_nozzle_radius_m")
            fbox.prop(props, "fountain_jet_count")
            row = fbox.row(align=True)
            row.prop(props, "fountain_peak_height_m")
            row.prop(props, "fountain_peak_variation_m")
            row = fbox.row(align=True)
            row.prop(props, "fountain_landing_radius_m")
            row.prop(props, "fountain_landing_variation_m")
            row = fbox.row(align=True)
            row.prop(props, "fountain_breakup_arc_fraction")
            row.prop(props, "fountain_breakup_variation")
            fbox.prop(props, "fountain_tube_radius_m")
            fbox.prop(props, "fountain_beading_amplitude")
            fbox.prop(props, "fountain_droplets_per_arc")
            fbox.prop(props, "fountain_droplet_spread_m")
            fbox.prop(props, "fountain_pierce_depth_m")
            fbox.prop(props, "fountain_underwater_cutoff_m")
            fbox.prop(props, "fountain_include_center_geyser")
            if props.fountain_include_center_geyser:
                fbox.prop(props, "fountain_center_geyser_height_m")
            fbox.prop(props, "fountain_auto_sync_impact_spots")
            fbox.prop(props, "fountain_apply_crisp_shutter")
            if props.fountain_apply_crisp_shutter:
                fbox.prop(props, "fountain_shutter")
            fbox.operator("hoy_water.build_fountain_stream_rig", icon="FORCE_VORTEX")

        p2box = layout.box()
        p2box.prop(
            props,
            "ui_show_physika_adapter",
            icon="TRIA_DOWN" if props.ui_show_physika_adapter else "TRIA_RIGHT",
            emboss=False,
        )
        if props.ui_show_physika_adapter:
            p2box.prop(props, "physika_liquid_object")
            p2box.prop(props, "physika_jet_count")
            row = p2box.row(align=True)
            row.prop(props, "physika_erode_r_min_m")
            row.prop(props, "physika_erode_r_max_m")
            row = p2box.row(align=True)
            row.prop(props, "physika_erode_z_top_m")
            row.prop(props, "physika_erode_z_bot_m")
            p2box.prop(props, "physika_erode_threshold")
            row = p2box.row(align=True)
            row.prop(props, "physika_fit_frame_start")
            row.prop(props, "physika_fit_frame_end")
            p2box.prop(props, "physika_fit_frame_samples")
            p2box.prop(props, "physika_outer_snap_r_min_m")
            row = p2box.row(align=True)
            row.prop(props, "physika_vr_min_m_s")
            row.prop(props, "physika_vr_max_m_s")
            p2box.prop(props, "physika_droplets_per_jet")
            row = p2box.row(align=True)
            row.prop(props, "physika_secondary_max_spots")
            row.prop(props, "physika_secondary_weight")
            p2box.prop(props, "physika_auto_sync_impact_spots")
            p2box.operator("hoy_water.fit_physika_breakup_rig", icon="MOD_FLUIDSIM")

        layout.operator("hoy_water.clear_fountain_contact_rigs", icon="TRASH")

        if props.last_manifest_path:
            status = layout.box()
            status.label(text=f"Gen: {props.last_generation_id[:12]}")
            status.prop(props, "last_manifest_path", text="Manifest")


_CLASSES = (
    HoyWaterCausticsProperties,
    *operators.CLASSES,
    HOY_PT_water_caustics,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.hoy_water_caustics = bpy.props.PointerProperty(
        type=HoyWaterCausticsProperties
    )
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)
    if _on_depsgraph_update_post not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update_post)


def unregister() -> None:
    global _RECONCILE_TIMER_PENDING
    operators.cleanup_active_sessions()
    if bpy.app.timers.is_registered(_deferred_reconcile):
        try:
            bpy.app.timers.unregister(_deferred_reconcile)
        except Exception:  # noqa: BLE001
            pass
    _RECONCILE_TIMER_PENDING = False
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    if _on_depsgraph_update_post in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_update_post)
    if hasattr(bpy.types.Scene, "hoy_water_caustics"):
        del bpy.types.Scene.hoy_water_caustics
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
