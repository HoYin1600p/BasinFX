"""Unit tests for impact_spots core module and headless Blender 5.2 smoke tests for fountain/contact rigs."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
DEFAULT_BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


def _find_blender_exe() -> Path:
    env_exe = os.environ.get("BLENDER_EXE", "").strip()
    if env_exe:
        return Path(env_exe)
    found = shutil.which("blender")
    if found:
        return Path(found)
    if os.name == "nt":
        return DEFAULT_BLENDER_EXE
    if sys.platform == "darwin":
        return Path("/Applications/Blender.app/Contents/MacOS/Blender")
    return Path("/usr/bin/blender")


if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hoy_water_caustics import impact_spots  # noqa: E402


class TestImpactSpotsCore(unittest.TestCase):
    def test_pure_python_no_heavy_deps(self) -> None:
        src = (REPO_ROOT / "hoy_water_caustics" / "impact_spots.py").read_text(encoding="utf-8")
        self.assertNotIn("import bpy", src)
        self.assertNotIn("exr_io", src)
        self.assertNotIn("numpy", src)
        self.assertNotIn("OpenImageIO", src)

    def test_parse_formats_and_roundtrip(self) -> None:
        self.assertEqual(impact_spots.parse_impact_spots_json(""), ())
        self.assertEqual(impact_spots.parse_impact_spots_json("[]"), ())
        spots = impact_spots.parse_impact_spots_json(
            '[[1.0, -2.0], [0.5, 0.25, 0.5], {"x": -1.5, "y": 2.25, "weight": 0.75}]'
        )
        self.assertEqual(len(spots), 3)
        self.assertEqual(spots[0], impact_spots.ImpactSpot(1.0, -2.0, 1.0))
        self.assertEqual(spots[1], impact_spots.ImpactSpot(0.5, 0.25, 0.5))
        self.assertEqual(spots[2], impact_spots.ImpactSpot(-1.5, 2.25, 0.75))
        encoded = impact_spots.format_impact_spots_json(spots)
        self.assertEqual(impact_spots.parse_impact_spots_json(encoded), spots)

    def test_parse_and_validator_reject_invalid_inputs(self) -> None:
        bad_cases = (
            "{}",
            "[[1.0]]",
            "[[1.0, 2.0, 3.0, 4.0]]",
            "[[true, 0.0]]",
            "[[1.0, NaN]]",
            "[[1.0, Infinity]]",
            "[[1.0, 2.0, 0.0]]",
            "[[1.0, 2.0, -0.5]]",
            '[{"x": 1.0}]',
            '[{"x": 1.0, "y": "2.0"}]',
        )
        for raw in bad_cases:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    impact_spots.parse_impact_spots_json(raw)
        with self.assertRaises(ValueError):
            impact_spots.validate_impact_spot(float("nan"), 0.0, 1.0)
        with self.assertRaises(ValueError):
            impact_spots.validate_impact_spot(0.0, 0.0, -1.0)

    def test_fountain_arc_specs_exact_cuts_and_underwater_wrap(self) -> None:
        data = impact_spots.compute_fountain_arc_specs(
            origin_xy=(1.5, -0.5),
            water_z=0.4,
            jet_count=8,
            breakup_arc_fraction=0.56,
            breakup_variation=0.03,
            pierce_depth_m=0.42,
            droplets_per_arc=260,
        )
        self.assertEqual(len(data["arcs"]), 8)
        self.assertEqual(len(data["impact_spots"]), 8)
        for arc, spot in zip(data["arcs"], data["impact_spots"]):
            r_end = arc["r0"] + arc["vr"] * arc["t_hit_zero"]
            z_end = arc["z0"] + arc["vz0"] * arc["t_hit_zero"] - 4.905 * arc["t_hit_zero"] ** 2
            self.assertAlmostEqual(z_end, 0.4, places=5)
            self.assertAlmostEqual(spot.x, 1.5 + r_end * arc["ca"], places=5)
            self.assertAlmostEqual(spot.y, -0.5 + r_end * arc["sa"], places=5)

            steps = 60
            pts = []
            for i in range(steps):
                t = (i / (steps - 1)) * arc["u_cut"] * arc["t_total"]
                r = arc["r0"] + arc["vr"] * t
                z = arc["z0"] + arc["vz0"] * t - 4.905 * t * t
                pts.append((r, z))
            poly_len = sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, steps))
            frac = poly_len / arc["full_arc_len_above"]
            self.assertGreaterEqual(frac, 0.52)
            self.assertLessEqual(frac, 0.60)

        for sp in data["breakup_specs"]:
            u_s = sp["u_start"]
            u = u_s + 0.955 * (1.02 - u_s)
            t = u * sp["t_total"]
            frac_prog = max(0.0, (u - u_s) / max(1e-6, 1.0 - u_s))
            max_z = sp["z0"] + sp["vz0"] * t - 4.905 * t * t + 0.14 * (frac_prog ** 1.45)
            self.assertLess(max_z, 0.4 - 0.055)

    def test_submerged_nozzle_exact_waterline_crossing(self) -> None:
        data = impact_spots.compute_fountain_arc_specs(
            water_z=0.4,
            nozzle_z_offset=-2.0,
            peak_height_m=1.10,
            landing_radius_m=0.90,
            pierce_depth_m=0.40,
            breakup_arc_fraction=0.56,
            breakup_variation=0.0,
            jet_count=2,
            gravity=5.0,
        )
        g = 5.0
        for arc in data["arcs"]:
            z_at_hit = arc["z0"] + arc["vz0"] * arc["t_hit_zero"] - 0.5 * g * arc["t_hit_zero"] ** 2
            self.assertAlmostEqual(z_at_hit, 0.4, places=5)
            vz_at_hit = arc["vz0"] - g * arc["t_hit_zero"]
            self.assertLess(vz_at_hit, 0.0)
            z_at_end = arc["z0"] + arc["vz0"] * arc["t_total"] - 0.5 * g * arc["t_total"] ** 2
            self.assertAlmostEqual(z_at_end, (0.4 - 2.0) - 0.40, places=5)
            # Verify breakup fraction measures ONLY the visible above-water arc (rising -> falling waterline).
            t_rise = impact_spots._rising_crossing_time(arc["z0"], arc["vz0"], 0.4, g)
            t_cut = arc["u_cut"] * arc["t_total"]
            self.assertGreater(t_cut, t_rise)
            steps = 200
            pts = []
            for i in range(steps + 1):
                t = t_rise + (i / steps) * (t_cut - t_rise)
                pts.append((arc["r0"] + arc["vr"] * t, arc["z0"] + arc["vz0"] * t - 0.5 * g * t * t))
            part_len = sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, steps + 1))
            self.assertAlmostEqual(part_len / arc["full_arc_len_above"], 0.56, delta=0.015)

    def test_format_preserves_tiny_positive_weight(self) -> None:
        raw = impact_spots.format_impact_spots_json([impact_spots.ImpactSpot(0.1, -0.2, 0.00001)])
        parsed = impact_spots.parse_impact_spots_json(raw)
        self.assertEqual(len(parsed), 1)
        self.assertGreater(parsed[0].weight, 0.0)
        self.assertAlmostEqual(parsed[0].weight, 0.00001, places=9)

    def test_cluster_secondary_landing_spots_deterministic(self) -> None:
        primary = [impact_spots.ImpactSpot(1.0, 0.0, 1.0)]
        pts = (
            [(1.02, 0.01)] * 30
            + [(0.10, 0.10)] * 30
            + [(-0.60, 0.20)] * 35
            + [(-0.62, 0.22)] * 5
            + [(0.00, -0.75)] * 25
            + [(0.55, 0.55)] * 10
        )
        c1 = impact_spots.cluster_secondary_landing_spots(pts, primary, max_spots=4, min_cluster_pts=20)
        c2 = impact_spots.cluster_secondary_landing_spots(pts, primary, max_spots=4, min_cluster_pts=20)
        self.assertEqual(c1, c2)
        self.assertEqual(len(c1), 2)
        self.assertAlmostEqual(c1[0].x, -0.60, delta=0.05)
        self.assertAlmostEqual(c1[0].y, 0.20, delta=0.05)
        self.assertEqual(c1[0].weight, 0.50)
        self.assertAlmostEqual(c1[1].x, 0.00, delta=0.05)
        self.assertAlmostEqual(c1[1].y, -0.75, delta=0.05)


_BLENDER_SMOKE_SCRIPT = r'''
import json
import math
from pathlib import Path
import sys
import bpy
from mathutils import Vector

out_tmp = Path(sys.argv[sys.argv.index("--") + 1])
scene = bpy.context.scene
props = scene.hoy_water_caustics
for op_name in (
    "apply_impact_contact_rig",
    "build_fountain_stream_rig",
    "fit_physika_breakup_rig",
    "clear_fountain_contact_rigs",
):
    assert hasattr(bpy.ops.hoy_water, op_name), f"Missing operator hoy_water.{op_name}"

def _count_foam_groups(mat):
    return sum(
        1 for nd in mat.node_tree.nodes
        if nd.type == "GROUP" and nd.node_tree is not None and bool(nd.node_tree.get("hoy_water_impact_foam_ng"))
    )

def _clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

_clear_scene()

# 1. Empty spots with center ring off must CANCEL cleanly without mutating water.
me_w = bpy.data.meshes.new("TestWater")
me_w.from_pydata([(-2.0, -2.0, 0.0), (2.0, -2.0, 0.0), (2.0, 2.0, 0.0), (-2.0, 2.0, 0.0)], [], [(0, 1, 2, 3)])
me_w.update()
water = bpy.data.objects.new("TestWater", me_w)
water.location = (1.5, -0.5, 0.4)
scene.collection.objects.link(water)
mat_w = bpy.data.materials.new("TestWaterMat")
water.data.materials.append(mat_w)
me_f = bpy.data.meshes.new("TestFloor")
me_f.from_pydata([(-3.0, -3.0, -1.0), (3.0, -3.0, -1.0), (3.0, 3.0, -1.0), (-3.0, 3.0, -1.0)], [], [(0, 1, 2, 3)])
me_f.update()
floor = bpy.data.objects.new("TestFloor", me_f)
floor.location = (1.5, -0.5, 0.0)
scene.collection.objects.link(floor)
sun_d = bpy.data.lights.new("TestSun", type="SUN")
sun = bpy.data.objects.new("TestSun", sun_d)
scene.collection.objects.link(sun)

props.water_object = water
props.floor_object = floor
props.sun_object = sun
props.impact_spots_json = "[]"
props.impact_include_pedestal_ring = False
res_empty = bpy.ops.hoy_water.apply_impact_contact_rig()
assert res_empty == {"CANCELLED"}, f"Expected CANCELLED on empty spots, got {res_empty}"
assert len(water.modifiers) == 0 and _count_foam_groups(mat_w) == 0

# 2. Fountain build + motion-blur save/restore + idempotency + stable water_z across impact rig.
scene.render.use_motion_blur = False
scene.render.motion_blur_shutter = 0.50
props.fountain_origin_xy = (1.5, -0.5)
props.fountain_jet_count = 6
props.fountain_breakup_arc_fraction = 0.55
props.fountain_droplets_per_arc = 40
props.fountain_auto_sync_impact_spots = True
props.fountain_apply_crisp_shutter = True
props.fountain_shutter = 0.18
props.impact_subdiv_level = 5
props.impact_droplets_per_spot = 30
props.impact_center_ring_count = 20
props.impact_include_pedestal_ring = True

assert bpy.ops.hoy_water.build_fountain_stream_rig() == {"FINISHED"}
assert scene.render.use_motion_blur and abs(scene.render.motion_blur_shutter - 0.18) < 1e-4
spots_before = json.loads(props.impact_spots_json)
assert len(spots_before) == 6
cnt1 = sum(1 for o in bpy.data.objects if o.get("hoy_water_fountain_rig_kind") == "fountain_stream")
assert bpy.ops.hoy_water.build_fountain_stream_rig() == {"FINISHED"}
cnt2 = sum(1 for o in bpy.data.objects if o.get("hoy_water_fountain_rig_kind") == "fountain_stream")
assert cnt1 == cnt2

# Apply impact rig BEFORE caustic bake/rig: must stay planar during bake & re-hook cleanly on caustic apply!
assert bpy.ops.hoy_water.apply_impact_contact_rig() == {"FINISHED"}
assert _count_foam_groups(mat_w) == 1
assert water.modifiers.get("HoY_ImpactSubdiv") is not None
assert water.modifiers.get("HoY_GN_WaterImpactRipples") is not None

# Rebuild fountain after impact rig: stable water_z -> identical spots!
assert bpy.ops.hoy_water.build_fountain_stream_rig() == {"FINISHED"}
spots_after = json.loads(props.impact_spots_json)
assert spots_before == spots_after, f"water_z drifted after impact rig: {spots_before} vs {spots_after}"

# Bake tiny sequence with impact rig active -> must stay PLANAR (surface_height_used == False)!
bake_dir = out_tmp / "bake_planar_check"
props.output_dir = str(bake_dir)
props.overwrite = True
props.resolution = 32
props.num_frames = 2
props.warmup_frames = 0
props.auto_sample_water_surface = True
props.surface_height_path = ""
props.mode = "periodic"
props.domain_size_m = 4.0
assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
manifest = json.loads((bake_dir / "manifest.json").read_text(encoding="utf-8"))
assert manifest["files"]["surface_height_used"] is False, "Impact ripples leaked into rest surface_height!"

# Apply caustic rig -> MUST re-hook foam on managed water mat AND strip splice from user mat_w!
assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
assert _count_foam_groups(mat_w) == 0, "Impact foam splice stranded on user original material!"
assert _count_foam_groups(water.active_material) == 1, "Impact foam lost after apply_water_caustic_rig!"

# Detach caustic rig -> restores spotless user material & removes impact rig & splashes.
assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
assert _count_foam_groups(mat_w) == 0
assert water.modifiers.get("HoY_GN_WaterImpactRipples") is None
assert not any(o.get("hoy_water_fountain_rig_kind") == "impact_splash" for o in bpy.data.objects)

# 3. Clear restores motion blur settings.
assert bpy.ops.hoy_water.clear_fountain_contact_rigs() == {"FINISHED"}
assert (not scene.render.use_motion_blur) and abs(scene.render.motion_blur_shutter - 0.50) < 1e-4

# 4. World-space test on non-uniformly scaled & rotated water mesh.
me_sw = bpy.data.meshes.new("ScaledWater")
me_sw.from_pydata([(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)], [], [(0, 1, 2, 3)])
me_sw.update()
sw = bpy.data.objects.new("ScaledWater", me_sw)
sw.location = (0.0, 0.0, 0.0)
sw.scale = (2.0, 1.0, 1.0)
sw.rotation_euler = (0.0, 0.0, 0.0)
scene.collection.objects.link(sw)
mat_sw = bpy.data.materials.new("SharedWaterMat")
sw.data.materials.append(mat_sw)

props.water_object = sw
props.impact_spots_json = "[[1.0, 0.0, 1.0]]"
props.impact_include_pedestal_ring = False
props.impact_subdiv_level = 6
props.impact_foam_radius_m = 0.12
props.impact_foam_warp_strength = 0.0
assert bpy.ops.hoy_water.apply_impact_contact_rig() == {"FINISHED"}
ev_sw = sw.evaluated_get(bpy.context.evaluated_depsgraph_get())
me_swe = ev_sw.to_mesh()
try:
    foam_attr = me_swe.attributes["impact_foam"]
    mw_sw = ev_sw.matrix_world
    near_world = []
    near_local_decoy = []
    for i, v in enumerate(me_swe.vertices):
        wp = mw_sw @ v.co
        if math.hypot(wp.x - 1.0, wp.y) < 0.08:
            near_world.append(foam_attr.data[i].value)
        if math.hypot(wp.x - 2.0, wp.y) < 0.08:
            near_local_decoy.append(foam_attr.data[i].value)
    assert near_world and max(near_world) > 0.5, f"World-space foam missing at (1,0): {near_world[:5]}"
    assert (not near_local_decoy) or max(near_local_decoy) < 0.05, f"Foam scaled wrong to (2,0): {max(near_local_decoy)}"
finally:
    ev_sw.to_mesh_clear()

# 5. Shared material isolation + appended .001 group + disconnected repair + duplicate UID safety.
sw2 = bpy.data.objects.new("SharedWater2", me_sw.copy())
sw2.location = (6.0, 0.0, 0.0)
scene.collection.objects.link(sw2)
sw2.data.materials.clear()
sw2.data.materials.append(mat_sw)
props.water_object = sw2
props.impact_spots_json = "[[6.0, 0.0, 1.0]]"
assert bpy.ops.hoy_water.apply_impact_contact_rig() == {"FINISHED"}
assert sw2.active_material is not mat_sw, "Shared material was not isolated per object!"
# Rename group node tree to simulate appended .001 group and confirm re-apply updates instead of double-splicing.
grp2 = next(nd for nd in sw2.active_material.node_tree.nodes if nd.type == "GROUP" and nd.node_tree and nd.node_tree.get("hoy_water_impact_foam_ng"))
grp2.node_tree.name = "HoY_ImpactFoamLayer.001"
assert bpy.ops.hoy_water.apply_impact_contact_rig() == {"FINISHED"}
assert _count_foam_groups(sw2.active_material) == 1

# Disconnect foam node from Material Output -> re-apply must repair and restore connected splice!
nt2 = sw2.active_material.node_tree
out2 = next(nd for nd in nt2.nodes if nd.type == "OUTPUT_MATERIAL" and nd.is_active_output)
base2 = grp2.inputs["Base Shader"].links[0].from_socket
nt2.links.new(base2, out2.inputs["Surface"])
assert bpy.ops.hoy_water.apply_impact_contact_rig() == {"FINISHED"}
assert _count_foam_groups(sw2.active_material) == 1
assert out2.inputs["Surface"].links[0].from_node.type == "GROUP"

# Shared material impact -> caustic -> detach must restore TRUE original mat_sw, DATA link, and leak 0 _ImpactCopy!
props.floor_object = floor
props.sun_object = sun
props.water_object = sw2
assert bpy.ops.hoy_water.apply_water_caustic_rig() == {"FINISHED"}
assert bpy.ops.hoy_water.detach_water_caustic_rig() == {"FINISHED"}
assert sw2.active_material is mat_sw, f"Detach restored copy instead of mat_sw: {sw2.active_material}"
assert sw2.material_slots[0].link == "DATA"
assert not any("_ImpactCopy" in m.name for m in bpy.data.materials), "Leaked _ImpactCopy material!"
assert _count_foam_groups(mat_sw) == 1, "Clearing sw2 stripped foam from sw!"

# Duplicate sw -> working on duplicate must NOT steal UID or destroy original sw's splashes!
import bl_ext.user_default.hoy_water_caustics_ext.fountain_rigs as fr
sw_dup = sw.copy()
sw_dup.data = sw.data.copy()
sw_dup.location = (12.0, 0.0, 0.0)
scene.collection.objects.link(sw_dup)
orig_uid = str(sw.get("hoy_water_fountain_uid"))
orig_splashes = [o for o in bpy.data.objects if o.get("hoy_water_fountain_rig_kind") == "impact_splash" and o.get("hoy_water_fountain_owner_obj") is sw]
assert len(orig_splashes) == 1
props.water_object = sw_dup
props.impact_spots_json = "[[12.0, 0.0, 1.0]]"
assert bpy.ops.hoy_water.apply_impact_contact_rig() == {"FINISHED"}
assert str(sw_dup.get("hoy_water_fountain_uid")) != orig_uid
fr.remove_impact_contact_rig(sw_dup)
assert orig_splashes[0].name in bpy.data.objects, "Removing duplicate rig destroyed original splashes!"
bpy.data.objects.remove(sw_dup, do_unlink=True)

# Rename sw -> delete sw -> orphan reconciler removes splash object AND orphaned foam splice on mat_sw!
sw.name = "ScaledWaterRenamed"
bpy.data.objects.remove(sw, do_unlink=True)
import bl_ext.user_default.hoy_water_caustics_ext._rig_ownership as own
assert own.has_orphaned_rigs() is True
own.reconcile_orphaned_rigs()
assert not any(o.get("hoy_water_fountain_rig_kind") == "impact_splash" for o in bpy.data.objects)
assert _count_foam_groups(mat_sw) == 0, "Orphaned foam splice left in mat_sw after deleting water!"

# 6. Subdiv budget clamp check (both direct AND reverse caustic True Displacement order).
verts_d = [(i * 0.1, j * 0.1, 0.0) for j in range(40) for i in range(40)]
faces_d = [(j * 40 + i, j * 40 + i + 1, (j + 1) * 40 + i + 1, (j + 1) * 40 + i) for j in range(39) for i in range(39)]
me_d = bpy.data.meshes.new("DenseWater")
me_d.from_pydata(verts_d, [], faces_d)
me_d.update()
dw = bpy.data.objects.new("DenseWater", me_d)
scene.collection.objects.link(dw)
res_d = fr.build_impact_contact_rig(scene, dw, [(1.0, 1.0, 1.0)], subdiv_level=7, build_splashes=False)
sub_d = dw.modifiers.get("HoY_ImpactSubdiv")
assert sub_d is not None and (len(me_d.polygons) * (4 ** sub_d.render_levels) <= 250_000)
assert any("Clamped impact subdiv" in w for w in res_d["warnings"])

# Reverse order: add simulated HoY_Water_Subsurf(render_levels=5) on a single quad with impact level 7 -> re-clamp
# AND keep HoY_GN_WaterImpactRipples AFTER HoY_Water_Subsurf so ripples & foam evaluate at full resolution!
me_rq = bpy.data.meshes.new("RevQuad")
me_rq.from_pydata([(-2.0, -2.0, 0.0), (2.0, -2.0, 0.0), (2.0, 2.0, 0.0), (-2.0, 2.0, 0.0)], [], [(0, 1, 2, 3)])
me_rq.update()
rq = bpy.data.objects.new("RevQuad", me_rq)
scene.collection.objects.link(rq)
fr.build_impact_contact_rig(scene, rq, [(0.0, 0.0, 1.0)], subdiv_level=7, build_splashes=False)
ws = rq.modifiers.new("HoY_Water_Subsurf", type="SUBSURF")
ws.levels = 4
ws.render_levels = 5
w_rc = fr.reclamp_impact_subdiv_budget(rq)
sub_rq = rq.modifiers.get("HoY_ImpactSubdiv")
comb_lvl = 5 + (sub_rq.render_levels if sub_rq is not None else 0)
assert (1 * (4 ** comb_lvl)) <= 250_000 and w_rc is not None
assert rq.modifiers.find("HoY_GN_WaterImpactRipples") > rq.modifiers.find("HoY_Water_Subsurf")

# Fountain-only duplicate safety: original keeps UID & single fountain when duplicated without splashes!
me_fo = bpy.data.meshes.new("FountainOnlyWater")
me_fo.from_pydata([(-2.0, -2.0, 0.0), (2.0, -2.0, 0.0), (2.0, 2.0, 0.0), (-2.0, 2.0, 0.0)], [], [(0, 1, 2, 3)])
me_fo.update()
fo = bpy.data.objects.new("FountainOnlyWater", me_fo)
scene.collection.objects.link(fo)
f_res1 = fr.build_fountain_stream_rig(scene, water_obj=fo, jet_count=4, droplets_per_arc=20)
fo_uid = str(fo.get("hoy_water_fountain_uid"))
fo_dup = fo.copy()
fo_dup.data = fo.data.copy()
fo_dup.location = (10.0, 0.0, 0.0)
scene.collection.objects.link(fo_dup)
f_res2 = fr.build_fountain_stream_rig(scene, water_obj=fo, jet_count=4, droplets_per_arc=20)
assert str(fo.get("hoy_water_fountain_uid")) == fo_uid
f_cnt_orig = sum(1 for o in bpy.data.objects if o.get("hoy_water_fountain_rig_kind") == "fountain_stream" and o.get("hoy_water_fountain_owner_obj") is fo)
assert f_cnt_orig == len(f_res2["created_objects"])
bpy.data.objects.remove(fo_dup, do_unlink=True)
bpy.data.objects.remove(fo, do_unlink=True)

# Single-user / fake-user backup material copy must NOT be stripped by background reconciler!
me_su = bpy.data.meshes.new("SingleUserWater")
me_su.from_pydata([(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)], [], [(0, 1, 2, 3)])
me_su.update()
su = bpy.data.objects.new("SingleUserWater", me_su)
scene.collection.objects.link(su)
mat_su = bpy.data.materials.new("OrigSUMat")
su.data.materials.append(mat_su)
fr.build_impact_contact_rig(scene, su, [(0.0, 0.0, 1.0)], subdiv_level=3, build_splashes=False)
backup_su = mat_su.copy()
backup_su.name = "BackupSUMat"
backup_su.use_fake_user = True
del backup_su["hoy_water_impact_foam_owner_uid"]
su_copy = mat_su.copy()
su.data.materials[0] = su_copy
own.reconcile_orphaned_rigs()
assert _count_foam_groups(su_copy) == 1, "Background reconciler stripped single-user material copy!"
assert _count_foam_groups(backup_su) == 1, "Background reconciler stripped fake-user backup material!"
fr.remove_impact_contact_rig(su)
bpy.data.objects.remove(su, do_unlink=True)

# 6b. Small-scaled & tilted water: batched ray projection must hit actual plane Z (not top corner!).
me_tw = bpy.data.meshes.new("TiltedSmallWater")
me_tw.from_pydata([(-10.0, -10.0, 0.0), (10.0, -10.0, 0.0), (10.0, 10.0, 0.0), (-10.0, 10.0, 0.0)], [], [(0, 1, 2, 3)])
me_tw.update()
tw = bpy.data.objects.new("TiltedSmallWater", me_tw)
tw.location = (0.0, 0.0, 1.0)
tw.scale = (0.15, 0.15, 0.15)
tw.rotation_euler = (0.25, 0.0, 0.35)
scene.collection.objects.link(tw)
res_tw = fr.build_impact_contact_rig(scene, tw, [(0.0, 0.0, 1.0)], subdiv_level=3, droplets_per_spot=10)
sp_tw = res_tw["splash_object"]
z0_buf = [0.0] * len(sp_tw.data.vertices)
sp_tw.data.attributes["sp_z0"].data.foreach_get("value", z0_buf)
assert all(abs(z - 1.0) < 0.05 for z in z0_buf), f"Tilted/small-scale splash z0 missed center plane: {z0_buf[:5]}"
fr.remove_impact_contact_rig(tw)
bpy.data.objects.remove(tw, do_unlink=True)

# 7. Transformed Physika mesh: repeatable fits + world-space velocity direction check!
verts = []
faces = []
for j in range(4):
    ang = math.radians(j * 90.0)
    ca, sa = math.cos(ang), math.sin(ang)
    for k in range(12):
        u = k / 11.0
        r = 0.35 + 0.55 * u
        z = 1.05 - 0.95 * u
        base = len(verts)
        verts.extend([
            (r * ca - 0.02, r * sa - 0.02, z),
            (r * ca + 0.02, r * sa - 0.02, z),
            (r * ca, r * sa + 0.02, z),
        ])
        faces.append((base, base + 1, base + 2))
me_p = bpy.data.meshes.new("SynthPhysikaLiquid")
me_p.from_pydata(verts, [], faces)
me_p.update()
phys_ob = bpy.data.objects.new("SynthPhysikaLiquid", me_p)
phys_ob.location = (2.0, -1.0, 0.5)
phys_ob.rotation_euler = (0.0, 0.0, 0.2)
scene.collection.objects.link(phys_ob)

props.water_object = dw
dw.location = (2.0, -1.0, 0.5)
props.fountain_origin_object = None
props.fountain_origin_xy = (2.0, -1.0)
scene.frame_set(7)
props.physika_liquid_object = phys_ob
props.physika_jet_count = 4
props.physika_fit_frame_start = 1
props.physika_fit_frame_end = 5
props.physika_fit_frame_samples = 3
props.physika_droplets_per_jet = 30
assert bpy.ops.hoy_water.fit_physika_breakup_rig() == {"FINISHED"}
spots_fit1 = json.loads(props.impact_spots_json)
assert bpy.ops.hoy_water.fit_physika_breakup_rig() == {"FINISHED"}
spots_fit2 = json.loads(props.impact_spots_json)
assert spots_fit1 == spots_fit2, f"Physika fit changed on re-run: {spots_fit1} vs {spots_fit2}"
assert scene.frame_current == 7
ev_p = phys_ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
me_pe = ev_p.to_mesh()
try:
    assert "velocity" in me_pe.attributes
    assert len(me_pe.vertices) > 0
    vel_attr = me_pe.attributes["velocity"]
    rot_w = phys_ob.matrix_world.to_3x3()
    dots = []
    for i, v in enumerate(me_pe.vertices):
        wp = phys_ob.matrix_world @ v.co
        rad_xy = Vector((wp.x - 2.0, wp.y + 1.0, 0.0))
        if rad_xy.length < 0.2:
            continue
        wv = rot_w @ Vector(vel_attr.data[i].vector)
        dots.append(rad_xy.normalized().dot(Vector((wv.x, wv.y, 0.0)).normalized()))
    assert dots and min(dots) > 0.95, f"Velocity not pointing radially outward in world space: min dot={min(dots) if dots else None}"
finally:
    ev_p.to_mesh_clear()

# 8. Deferred foam params survive contact rig applied BEFORE water has a material,
#    and empty-sample Physika fit surfaces warnings + fallback_jets instead of staying silent.
me_nomat = bpy.data.meshes.new("NoMatWater")
me_nomat.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
me_nomat.update()
ob_nomat = bpy.data.objects.new("NoMatWater", me_nomat)
scene.collection.objects.link(ob_nomat)
props.water_object = ob_nomat
props.impact_spots_json = "[[0.0, 0.0]]"
props.impact_auto_subdivide = False
props.impact_build_splashes = False
props.impact_foam_ramp_min = 0.09
assert bpy.ops.hoy_water.apply_impact_contact_rig() == {"FINISHED"}
assert ob_nomat.get("hoy_water_impact_foam_params_json"), "Deferred foam params were not saved"
late_mat = bpy.data.materials.new("LateWaterMat")
late_nt = late_mat.node_tree
late_bsdf = next(n for n in late_nt.nodes if n.type == "BSDF_PRINCIPLED")
late_out = next(n for n in late_nt.nodes if n.type == "OUTPUT_MATERIAL")
late_nt.links.new(late_bsdf.outputs["BSDF"], late_out.inputs["Surface"])
ob_nomat.data.materials.append(late_mat)
rehook_ok, rehook_warn = fr.rehook_impact_foam_after_caustic_rig(scene, ob_nomat)
assert rehook_ok is True, f"Deferred foam rehook failed: {rehook_warn}"
assert late_nt.nodes.get("HoY_ImpactFoamLayer") is not None
assert bpy.ops.hoy_water.clear_fountain_contact_rigs() == {"FINISHED"}
bpy.data.objects.remove(ob_nomat, do_unlink=True)

me_empty = bpy.data.meshes.new("EmptyPhysika")
me_empty.from_pydata([(0.0, 0.0, 0.0), (0.01, 0.0, 0.0), (0.0, 0.01, 0.0)], [], [(0, 1, 2)])
me_empty.update()
ob_empty = bpy.data.objects.new("EmptyPhysika", me_empty)
scene.collection.objects.link(ob_empty)
empty_res = fr.fit_physika_breakup_rig(scene, [ob_empty], water_obj=dw, origin_xy=(2.0, -1.0), jet_count=2, fit_frames=[1])
assert len(empty_res["fallback_jets"]) == 2 and empty_res["warnings"], f"Expected fallback warning, got {empty_res}"

# 9. H1/H2/L1: unrelated identically named user mods & unowned backup survive Clear;
#    direct Clear on "A_Water" with live splashes finishes cleanly and restores mblur on 2 scenes.
me_user = bpy.data.meshes.new("UserProtected")
me_user.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
ob_user = bpy.data.objects.new("UserProtected", me_user)
scene.collection.objects.link(ob_user)
u_sub = ob_user.modifiers.new("HoY_ImpactSubdiv", type="SUBSURF")
u_rip = ob_user.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
u_phys = ob_user.modifiers.new("HoY_GN_PhysikaBreakup", type="NODES")

backup_mat = bpy.data.materials.new("UserBackupFoam")
b_nt = backup_mat.node_tree
b_out = next(n for n in b_nt.nodes if n.type == "OUTPUT_MATERIAL")
b_bsdf = next(n for n in b_nt.nodes if n.type == "BSDF_PRINCIPLED")
b_grp = b_nt.nodes.new("ShaderNodeGroup")
b_grp.name = "HoY_ImpactFoamLayer"
b_grp.node_tree = fr._get_or_build_impact_foam_shader_group()
b_nt.links.new(b_bsdf.outputs["BSDF"], b_grp.inputs["Base Shader"])
b_nt.links.new(b_grp.outputs["Shader"], b_out.inputs["Surface"])
backup_mat.use_fake_user = True

me_aw = bpy.data.meshes.new("A_Water")
me_aw.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_aw = bpy.data.objects.new("A_Water", me_aw)
scene.collection.objects.link(ob_aw)
props.water_object = ob_aw
props.impact_spots_json = "[[0.0, 0.0]]"
props.impact_auto_subdivide = True
props.impact_build_splashes = True
props.impact_droplets_per_spot = 20
assert bpy.ops.hoy_water.apply_impact_contact_rig() == {"FINISHED"}

scn2 = bpy.data.scenes.new("SecondScene")
scn2["hoy_water_prev_mblur"] = [0, 0.5]
scn2.render.use_motion_blur = True
scn2.render.motion_blur_shutter = 0.18
assert bpy.ops.hoy_water.clear_fountain_contact_rigs() == {"FINISHED"}
assert scn2.render.use_motion_blur is False and abs(scn2.render.motion_blur_shutter - 0.5) < 1e-5
assert ob_user.modifiers.get("HoY_ImpactSubdiv") is not None
assert ob_user.modifiers.get("HoY_GN_WaterImpactRipples") is not None
assert ob_user.modifiers.get("HoY_GN_PhysikaBreakup") is not None
assert backup_mat.node_tree.nodes.get("HoY_ImpactFoamLayer") is not None
bpy.data.objects.remove(ob_aw, do_unlink=True)
bpy.data.objects.remove(ob_user, do_unlink=True)
bpy.data.scenes.remove(scn2)

# 10. H4: duplicating an already-isolated _ImpactCopy water object preserves isolation.
shared_base = bpy.data.materials.new("SharedBaseH4")
sb_nt = shared_base.node_tree
sb_bsdf = next(n for n in sb_nt.nodes if n.type == "BSDF_PRINCIPLED")
sb_out = next(n for n in sb_nt.nodes if n.type == "OUTPUT_MATERIAL")
sb_nt.links.new(sb_bsdf.outputs["BSDF"], sb_out.inputs["Surface"])
me_h4 = bpy.data.meshes.new("H4Water")
me_h4.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
me_h4.materials.append(shared_base)
ob_h4_a = bpy.data.objects.new("H4WaterA", me_h4)
ob_h4_b = bpy.data.objects.new("H4WaterB", me_h4)
scene.collection.objects.link(ob_h4_a)
scene.collection.objects.link(ob_h4_b)
fr.hook_water_impact_foam_shader(scene, ob_h4_a, ramp_min=0.11)
mat_h4_a = ob_h4_a.active_material
assert mat_h4_a is not shared_base
ob_h4_dup = ob_h4_a.copy()
ob_h4_dup.data = ob_h4_a.data.copy()
scene.collection.objects.link(ob_h4_dup)
fr.hook_water_impact_foam_shader(scene, ob_h4_dup, ramp_min=0.44)
assert ob_h4_dup.active_material is not mat_h4_a
assert abs(mat_h4_a.node_tree.nodes["HoY_ImpactFoamLayer"].inputs["Ramp Min"].default_value - 0.11) < 1e-5
assert abs(ob_h4_dup.active_material.node_tree.nodes["HoY_ImpactFoamLayer"].inputs["Ramp Min"].default_value - 0.44) < 1e-5
bpy.data.objects.remove(ob_h4_dup, do_unlink=True)
bpy.data.objects.remove(ob_h4_b, do_unlink=True)
bpy.data.objects.remove(ob_h4_a, do_unlink=True)

# 11. M5: excessive impact spot weight fails preflight without removing prior splashes.
props.water_object = dw
props.impact_spots_json = "[[0.0, 0.0, 1.0]]"
props.impact_build_splashes = True
props.impact_droplets_per_spot = 20
assert bpy.ops.hoy_water.apply_impact_contact_rig() == {"FINISHED"}
props.impact_spots_json = "[[0.0, 0.0, 100000.0]]"
try:
    res_huge = bpy.ops.hoy_water.apply_impact_contact_rig()
    assert res_huge == {"CANCELLED"}, f"Expected CANCELLED for oversized weight, got {res_huge}"
except RuntimeError as exc:
    assert "safety limit" in str(exc), f"Unexpected error for oversized weight: {exc}"
assert any(o.get("hoy_water_fountain_rig_kind") == "impact_splash" for o in bpy.data.objects)

# 12. M1: full-fallback operator call skips overwriting props.impact_spots_json.
props.impact_spots_json = "[[0.33, -0.44, 1.0]]"
props.physika_liquid_object = ob_empty
props.physika_jet_count = 2
props.physika_fit_frame_start = 1
props.physika_fit_frame_end = 1
props.physika_fit_frame_samples = 1
props.physika_auto_sync_impact_spots = True
assert bpy.ops.hoy_water.fit_physika_breakup_rig() == {"FINISHED"}
assert json.loads(props.impact_spots_json) == [[0.33, -0.44, 1.0]]

# 13. H3 & M3: dense mesh (1521 faces) + True Displacement stays <= 250k faces,
#     and shader_nodes rejects water_obj is floor_obj in SHADER_PROJECTION.
import bl_ext.user_default.hoy_water_caustics_ext.shader_nodes as sn_mod
me_d = bpy.data.meshes.new("DenseH3")
verts_d = [(x * 0.05, y * 0.05, 0.0) for y in range(40) for x in range(40)]
faces_d = [(y * 40 + x, y * 40 + x + 1, (y + 1) * 40 + x + 1, (y + 1) * 40 + x) for y in range(39) for x in range(39)]
me_d.from_pydata(verts_d, [], faces_d)
ob_d = bpy.data.objects.new("DenseH3", me_d)
scene.collection.objects.link(ob_d)
sub_w = sn_mod._ensure_water_subsurf(ob_d, enabled=True)
assert sub_w is not None
ws_mod = ob_d.modifiers.get("HoY_Water_Subsurf")
eff_lvl = 0 if ws_mod is None else ws_mod.render_levels
assert len(me_d.polygons) * (4 ** eff_lvl) <= 250_000
try:
    sn_mod.apply_water_caustic_rig(
        scene, ob_d, ob_d,
        height_pattern_first="h.exr", normal_pattern_first="n.exr", caustics_pattern_first="c.exr",
        projection_mode="SHADER_PROJECTION",
    )
    raise AssertionError("Expected ValueError when floor_obj is water_obj in SHADER_PROJECTION")
except ValueError:
    pass
bpy.data.objects.remove(ob_d, do_unlink=True)

# 14. M4: unlinked Surface output saves deferred foam params too.
unlinked_mat = bpy.data.materials.new("UnlinkedSurfMat")
un_nt = unlinked_mat.node_tree
un_out = next(n for n in un_nt.nodes if n.type == "OUTPUT_MATERIAL")
for lk_u in list(un_out.inputs["Surface"].links):
    un_nt.links.remove(lk_u)
me_ul = bpy.data.meshes.new("UnlinkedWater")
me_ul.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
me_ul.materials.append(unlinked_mat)
ob_ul = bpy.data.objects.new("UnlinkedWater", me_ul)
scene.collection.objects.link(ob_ul)
ok_ul, _warn_ul = fr.hook_water_impact_foam_shader(scene, ob_ul, ramp_min=0.07)
assert ok_ul is False
assert json.loads(ob_ul["hoy_water_impact_foam_params_json"])["ramp_min"] == 0.07
bpy.data.objects.remove(ob_ul, do_unlink=True)

# 15. Subdivision stability (RNA wrapper identity), combined 5+3 & pre-clamp, H1a/H1b, M1/M3/M4/L2.
me_st = bpy.data.meshes.new("SubdivStable")
me_st.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_st = bpy.data.objects.new("SubdivStable", me_st)
scene.collection.objects.link(ob_st)
for _ in range(4):
    res_st = fr.build_impact_contact_rig(scene, ob_st, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=7, build_splashes=False)
    assert ob_st.modifiers["HoY_ImpactSubdiv"].render_levels == 7, f"Impact subdiv drifted: {ob_st.modifiers['HoY_ImpactSubdiv'].render_levels}"
assert fr.reclamp_impact_subdiv_budget(ob_st) is None
assert ob_st.modifiers["HoY_ImpactSubdiv"].render_levels == 7
for i_ws in range(2):
    w_st = sn_mod._ensure_water_subsurf(ob_st, enabled=True)
    if i_ws == 0:
        assert w_st is not None and "Pre-clamped" in w_st, f"Expected pre-clamp warning on first call, got {w_st!r}"
    else:
        assert w_st is None, f"Expected no warning on second call, got {w_st!r}"
    assert ob_st.modifiers["HoY_Water_Subsurf"].render_levels == 5
assert ob_st.modifiers["HoY_ImpactSubdiv"].render_levels == 3, f"Expected 5+3, got {ob_st.modifiers['HoY_ImpactSubdiv'].render_levels}"
bpy.data.objects.remove(ob_st, do_unlink=True)

# Pre-clamp on 200-quad plane with impact=5 before adding water subsurf keeps combined <= 250k.
me_200 = bpy.data.meshes.new("PreClamp200")
v200 = [(x * 0.1, y * 0.1, 0.0) for y in range(11) for x in range(21)]
f200 = [(y * 21 + x, y * 21 + x + 1, (y + 1) * 21 + x + 1, (y + 1) * 21 + x) for y in range(10) for x in range(20)]
me_200.from_pydata(v200, [], f200)
ob_200 = bpy.data.objects.new("PreClamp200", me_200)
scene.collection.objects.link(ob_200)
fr.build_impact_contact_rig(scene, ob_200, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=5, build_splashes=False)
sn_mod._ensure_water_subsurf(ob_200, enabled=True)
ws200 = ob_200.modifiers.get("HoY_Water_Subsurf")
im200 = ob_200.modifiers.get("HoY_ImpactSubdiv")
tot200 = (0 if ws200 is None else ws200.render_levels) + (0 if im200 is None else im200.render_levels)
assert 200 * (4 ** tot200) <= 250_000, f"Pre-clamp exceeded 250k: tot={tot200}"
bpy.data.objects.remove(ob_200, do_unlink=True)

# H1a: unowned backup material in a secondary slot on water_obj is NOT stripped on Clear.
me_sec = bpy.data.meshes.new("SecSlotWater")
me_sec.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
m_sec_base = bpy.data.materials.new("SecBaseMat")
me_sec.materials.append(m_sec_base)
me_sec.materials.append(backup_mat)
ob_sec = bpy.data.objects.new("SecSlotWater", me_sec)
scene.collection.objects.link(ob_sec)
ob_sec.active_material_index = 0
fr.hook_water_impact_foam_shader(scene, ob_sec, ramp_min=0.15)
fr.unhook_water_impact_foam_shader(ob_sec)
assert backup_mat.node_tree.nodes.get("HoY_ImpactFoamLayer") is not None, "Secondary unowned backup was stripped!"
bpy.data.objects.remove(ob_sec, do_unlink=True)

# H1b: legacy decoy modifier before UID-owned modifier cannot hijack lookup.
me_uid = bpy.data.meshes.new("UidPriority")
me_uid.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
ob_uid = bpy.data.objects.new("UidPriority", me_uid)
scene.collection.objects.link(ob_uid)
decoy_ng = bpy.data.node_groups.new("DecoyManaged", "GeometryNodeTree")
decoy_ng["hoy_water_fountain_managed_ng"] = True
decoy_ng["hoy_water_group_kind"] = "impact_ripples"
decoy_mod = ob_uid.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
decoy_mod.node_group = decoy_ng
real_mod = ob_uid.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
real_mod.node_group = decoy_ng
ob_uid["hoy_water_impact_ripples_uid"] = int(real_mod.persistent_uid)
assert int(fr._find_managed_impact_ripples(ob_uid).persistent_uid) == int(real_mod.persistent_uid)
bpy.data.objects.remove(ob_uid, do_unlink=True)
bpy.data.node_groups.remove(decoy_ng)

# M3: renamed managed spray modifier stays strictly after water subsurf & impact ripples (even from index 0).
import bl_ext.user_default.hoy_water_caustics_ext._rig_ownership as own_mod
me_ren = bpy.data.meshes.new("RenamedSpray")
me_ren.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_ren = bpy.data.objects.new("RenamedSpray", me_ren)
scene.collection.objects.link(ob_ren)
spr_ng = bpy.data.node_groups.new("SprayTagTest", "GeometryNodeTree")
spr_ng["hoy_water_managed_ng"] = True
spr_ng["hoy_water_group_kind"] = "spray"
spr_m = ob_ren.modifiers.new("CustomSprayName", type="NODES")
spr_m.node_group = spr_ng
ob_ren[own_mod.KEY_WATER_SPRAY_UID] = int(spr_m.persistent_uid)
assert own_mod.find_managed_spray_modifier(ob_ren) is not None
fr.build_impact_contact_rig(scene, ob_ren, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=3, build_splashes=False)
sn_mod._ensure_water_subsurf(ob_ren, enabled=True)
ob_ren.modifiers.move(ob_ren.modifiers.find("CustomSprayName"), 0)
fr._position_impact_ripples_modifier(ob_ren)
i_ws = ob_ren.modifiers.find("HoY_Water_Subsurf")
i_is = ob_ren.modifiers.find("HoY_ImpactSubdiv")
i_rp = ob_ren.modifiers.find("HoY_GN_WaterImpactRipples")
i_sp = ob_ren.modifiers.find("CustomSprayName")
assert max(i_ws, i_is) < i_rp < i_sp, f"Wrong renamed spray order: ws={i_ws}, is={i_is}, rp={i_rp}, sp={i_sp}"

# Verify ALL 24 permutations of the 4 managed modifiers satisfy max(ws, imp_sub) < rip < spray.
import itertools
for perm in itertools.permutations(["HoY_Water_Subsurf", "HoY_ImpactSubdiv", "HoY_GN_WaterImpactRipples", "CustomSprayName"]):
    for target_idx, m_name in enumerate(perm):
        cur_idx = ob_ren.modifiers.find(m_name)
        if cur_idx != target_idx:
            ob_ren.modifiers.move(cur_idx, target_idx)
    fr._position_impact_ripples_modifier(ob_ren)
    p_ws = ob_ren.modifiers.find("HoY_Water_Subsurf")
    p_is = ob_ren.modifiers.find("HoY_ImpactSubdiv")
    p_rp = ob_ren.modifiers.find("HoY_GN_WaterImpactRipples")
    p_sp = ob_ren.modifiers.find("CustomSprayName")
    assert max(p_ws, p_is) < p_rp < p_sp, f"Permutation {perm} failed: ws={p_ws}, is={p_is}, rp={p_rp}, sp={p_sp}"

bpy.data.objects.remove(ob_ren, do_unlink=True)
bpy.data.node_groups.remove(spr_ng)

# r4 H1: reapplying a legacy ripple rig persists UIDs even with auto_subdivide=False,
# so a later user-owned Simple HoY_ImpactSubdiv survives Clear; auto_subdivide=True persists both UIDs.
me_lu1 = bpy.data.meshes.new("LegacyUpgradeNoSub")
me_lu1.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_lu1 = bpy.data.objects.new("LegacyUpgradeNoSub", me_lu1)
scene.collection.objects.link(ob_lu1)
lu1_ng = bpy.data.node_groups.new("HoY_GN_WaterImpactRipples_legacy1", "GeometryNodeTree")
lu1_ng_name = lu1_ng.name
lu1_ng["hoy_water_fountain_managed_ng"] = True
for sname in ("Ripple Scale", "Crater Scale", "Foam Scale"):
    lu1_ng.interface.new_socket(sname, in_out="INPUT", socket_type="NodeSocketFloat")
lu1_mod = ob_lu1.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
lu1_mod.node_group = lu1_ng
assert fr.KEY_IMPACT_RIPPLES_UID not in ob_lu1 and fr.KEY_IMPACT_SUBDIV_UID not in ob_lu1
fr.build_impact_contact_rig(scene, ob_lu1, [(0.0, 0.0)], auto_subdivide=False, build_splashes=False)
assert fr.KEY_IMPACT_RIPPLES_UID in ob_lu1
assert int(ob_lu1[fr.KEY_IMPACT_RIPPLES_UID]) == int(ob_lu1.modifiers["HoY_GN_WaterImpactRipples"].persistent_uid)
u_lu1_sub = ob_lu1.modifiers.new("HoY_ImpactSubdiv", type="SUBSURF")
u_lu1_sub.subdivision_type = "SIMPLE"
assert fr._find_managed_impact_subdiv(ob_lu1) is None
fr.remove_impact_contact_rig(ob_lu1)
assert ob_lu1.modifiers.get("HoY_ImpactSubdiv") is not None
bpy.data.objects.remove(ob_lu1, do_unlink=True)
if lu1_ng_name in bpy.data.node_groups:
    bpy.data.node_groups.remove(bpy.data.node_groups[lu1_ng_name])

me_lu2 = bpy.data.meshes.new("LegacyUpgradeWithSub")
me_lu2.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_lu2 = bpy.data.objects.new("LegacyUpgradeWithSub", me_lu2)
scene.collection.objects.link(ob_lu2)
lu2_sub = ob_lu2.modifiers.new("HoY_ImpactSubdiv", type="SUBSURF")
lu2_sub.subdivision_type = "SIMPLE"
lu2_ng = bpy.data.node_groups.new("HoY_GN_WaterImpactRipples_legacy2", "GeometryNodeTree")
lu2_ng_name = lu2_ng.name
lu2_ng["hoy_water_fountain_managed_ng"] = True
for sname in ("Ripple Scale", "Crater Scale", "Foam Scale"):
    lu2_ng.interface.new_socket(sname, in_out="INPUT", socket_type="NodeSocketFloat")
lu2_mod = ob_lu2.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
lu2_mod.node_group = lu2_ng
fr.build_impact_contact_rig(scene, ob_lu2, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=2, build_splashes=False)
# Untagged pre-existing HoY_ImpactSubdiv is NEVER adopted; ripple UID is persisted and the user subdiv survives Clear.
assert fr.KEY_IMPACT_RIPPLES_UID in ob_lu2
assert int(ob_lu2[fr.KEY_IMPACT_RIPPLES_UID]) == int(ob_lu2.modifiers["HoY_GN_WaterImpactRipples"].persistent_uid)
lu2_managed_sub = fr._find_managed_impact_subdiv(ob_lu2)
assert lu2_managed_sub is not None and lu2_managed_sub != lu2_sub
fr.remove_impact_contact_rig(ob_lu2)
assert ob_lu2.modifiers.get("HoY_ImpactSubdiv") is not None
bpy.data.objects.remove(ob_lu2, do_unlink=True)
if lu2_ng_name in bpy.data.node_groups:
    bpy.data.node_groups.remove(bpy.data.node_groups[lu2_ng_name])

# r4 M2: unrelated managed GN group (tube_beading, typed and legacy-untyped) rejected by both finders even on UID match.
me_m2 = bpy.data.meshes.new("UnrelatedManagedNg")
me_m2.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_m2 = bpy.data.objects.new("UnrelatedManagedNg", me_m2)
scene.collection.objects.link(ob_m2)
tb_ng = bpy.data.node_groups.new("HoY_GN_TubeBeading_test", "GeometryNodeTree")
tb_ng["hoy_water_fountain_managed_ng"] = True
tb_ng["hoy_water_group_kind"] = "tube_beading"
tb_mod = ob_m2.modifiers.new("TubeBeadingMod", type="NODES")
tb_mod.node_group = tb_ng
ob_m2[fr.KEY_IMPACT_RIPPLES_UID] = int(tb_mod.persistent_uid)
ob_m2[fr.KEY_PHYS_BREAKUP_UID] = int(tb_mod.persistent_uid)
assert fr._find_managed_impact_ripples(ob_m2) is None
assert fr._find_managed_physika_breakup(ob_m2) is None
del tb_ng["hoy_water_group_kind"]
assert fr._find_managed_impact_ripples(ob_m2) is None
assert fr._find_managed_physika_breakup(ob_m2) is None
bpy.data.objects.remove(ob_m2, do_unlink=True)
bpy.data.node_groups.remove(tb_ng)

# r5 H1: applying the water caustic rig to a legacy impact rig persists UIDs before pre-clamping
# (both true_displacement=False and true_displacement=True on a 200-quad mesh where HoY_ImpactSubdiv is removed).
me_c1 = bpy.data.meshes.new("LegacyCausticNoDisp")
me_c1.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_c1 = bpy.data.objects.new("LegacyCausticNoDisp", me_c1)
scene.collection.objects.link(ob_c1)
c1_ng = bpy.data.node_groups.new("HoY_GN_WaterImpactRipples_c1", "GeometryNodeTree")
c1_ng_name = c1_ng.name
c1_ng["hoy_water_fountain_managed_ng"] = True
for sname in ("Ripple Scale", "Crater Scale", "Foam Scale"):
    c1_ng.interface.new_socket(sname, in_out="INPUT", socket_type="NodeSocketFloat")
c1_mod = ob_c1.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
c1_mod.node_group = c1_ng
assert fr.KEY_IMPACT_RIPPLES_UID not in ob_c1 and fr.KEY_IMPACT_SUBDIV_UID not in ob_c1
sn_mod.apply_water_caustic_rig(
    scene,
    ob_c1,
    None,
    height_pattern_first=str(bake_dir / "height_0001.exr"),
    normal_pattern_first=str(bake_dir / "normal_0001.exr"),
    caustics_pattern_first=str(bake_dir / "caustics_0001.exr"),
    projection_mode="SHADER_PROJECTION",
    use_true_displacement=False,
    apply_h3_cycles_preset=False,
    cpu_only=True,
)
assert fr.KEY_IMPACT_RIPPLES_UID in ob_c1
u_c1_sub = ob_c1.modifiers.new("HoY_ImpactSubdiv", type="SUBSURF")
u_c1_sub.subdivision_type = "SIMPLE"
assert fr._find_managed_impact_subdiv(ob_c1) is None
fr.remove_impact_contact_rig(ob_c1)
own_mod.detach_rig(ob_c1, scene=scene)
assert ob_c1.modifiers.get("HoY_ImpactSubdiv") is not None
bpy.data.objects.remove(ob_c1, do_unlink=True)
if c1_ng_name in bpy.data.node_groups:
    bpy.data.node_groups.remove(bpy.data.node_groups[c1_ng_name])

# Case B (r6 H1): pre-migration user HoY_ImpactSubdiv (both after ripples w/ unequal levels AND before ripples w/ equal levels)
# is NEVER adopted or deleted across prefix-preserving rename and both displacement modes (including 200-quad mesh).
gx, gy = 10, 20
c2_verts = [(ix / gx - 0.5, iy / gy - 0.5, 0.0) for iy in range(gy + 1) for ix in range(gx + 1)]
c2_faces = [
    (iy * (gx + 1) + ix, iy * (gx + 1) + ix + 1, (iy + 1) * (gx + 1) + ix + 1, (iy + 1) * (gx + 1) + ix)
    for iy in range(gy)
    for ix in range(gx)
]
assert len(c2_faces) == 200
for use_disp in (False, True):
    for sub_first, lv, rlv in ((False, 1, 2), (True, 2, 2)):
        me_u = bpy.data.meshes.new(f"LegacyUserSub_{int(use_disp)}_{int(sub_first)}")
        me_u.from_pydata(c2_verts, [], c2_faces)
        ob_u = bpy.data.objects.new(me_u.name, me_u)
        scene.collection.objects.link(ob_u)
        u_ng = bpy.data.node_groups.new(f"HoY_GN_WaterImpactRipples_u_{int(use_disp)}_{int(sub_first)}", "GeometryNodeTree")
        u_ng_name = u_ng.name
        u_ng["hoy_water_fountain_managed_ng"] = True
        for sname in ("Ripple Scale", "Crater Scale", "Foam Scale"):
            u_ng.interface.new_socket(sname, in_out="INPUT", socket_type="NodeSocketFloat")
        if sub_first:
            u_sub = ob_u.modifiers.new("HoY_ImpactSubdiv", type="SUBSURF")
            u_sub.subdivision_type = "SIMPLE"
            u_sub.levels = lv
            u_sub.render_levels = rlv
            u_rip = ob_u.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
            u_rip.node_group = u_ng
        else:
            u_rip = ob_u.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
            u_rip.node_group = u_ng
            u_sub = ob_u.modifiers.new("HoY_ImpactSubdiv", type="SUBSURF")
            u_sub.subdivision_type = "SIMPLE"
            u_sub.levels = lv
            u_sub.render_levels = rlv
        u_sub_uid = int(u_sub.persistent_uid)
        sn_mod.apply_water_caustic_rig(
            scene,
            ob_u,
            None,
            height_pattern_first=str(bake_dir / "height_0001.exr"),
            normal_pattern_first=str(bake_dir / "normal_0001.exr"),
            caustics_pattern_first=str(bake_dir / "caustics_0001.exr"),
            projection_mode="SHADER_PROJECTION",
            use_true_displacement=use_disp,
            apply_h3_cycles_preset=False,
            cpu_only=True,
        )
        assert fr.KEY_IMPACT_SUBDIV_UID not in ob_u
        assert fr.KEY_IMPACT_RIPPLES_UID in ob_u
        assert ob_u.modifiers.get("HoY_ImpactSubdiv") is not None
        ob_u.modifiers["HoY_ImpactSubdiv"].name = "HoY_ImpactSubdiv_User"
        own_mod.detach_rig(ob_u, scene=scene)
        kept = ob_u.modifiers.get("HoY_ImpactSubdiv_User")
        assert kept is not None and int(kept.persistent_uid) == u_sub_uid
        assert kept.levels == lv and kept.render_levels == rlv
        bpy.data.objects.remove(ob_u, do_unlink=True)
        if u_ng_name in bpy.data.node_groups:
            bpy.data.node_groups.remove(bpy.data.node_groups[u_ng_name])

# Case C: Modern UID-owned HoY_ImpactSubdiv on 200-quad mesh IS auto-removed by pre-clamping while ripple UID stays persisted.
me_c2 = bpy.data.meshes.new("ModernCaustic200Q")
me_c2.from_pydata(c2_verts, [], c2_faces)
ob_c2 = bpy.data.objects.new("ModernCaustic200Q", me_c2)
scene.collection.objects.link(ob_c2)
fr.build_impact_contact_rig(scene, ob_c2, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=4, build_splashes=False)
assert fr.KEY_IMPACT_SUBDIV_UID in ob_c2 and fr.KEY_IMPACT_RIPPLES_UID in ob_c2
sn_mod.apply_water_caustic_rig(
    scene,
    ob_c2,
    None,
    height_pattern_first=str(bake_dir / "height_0001.exr"),
    normal_pattern_first=str(bake_dir / "normal_0001.exr"),
    caustics_pattern_first=str(bake_dir / "caustics_0001.exr"),
    projection_mode="SHADER_PROJECTION",
    use_true_displacement=True,
    apply_h3_cycles_preset=False,
    cpu_only=True,
)
assert ob_c2.modifiers.get("HoY_ImpactSubdiv") is None
assert fr.KEY_IMPACT_SUBDIV_UID not in ob_c2
assert fr.KEY_IMPACT_RIPPLES_UID in ob_c2
u_c2_sub = ob_c2.modifiers.new("HoY_ImpactSubdiv", type="SUBSURF")
u_c2_sub.subdivision_type = "SIMPLE"
assert fr._find_managed_impact_subdiv(ob_c2) is None
own_mod.detach_rig(ob_c2, scene=scene)
assert ob_c2.modifiers.get("HoY_ImpactSubdiv") is not None
bpy.data.objects.remove(ob_c2, do_unlink=True)

# r5 M1 + r6 L1: rest-surface sampling never hides unrelated modifiers and survives malformed UID metadata.
me_m1s = bpy.data.meshes.new("UserDisplaceGuard")
me_m1s.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_m1s = bpy.data.objects.new("UserDisplaceGuard", me_m1s)
scene.collection.objects.link(ob_m1s)
disp = ob_m1s.modifiers.new("UserDisplace", type="DISPLACE")
disp.direction = "Z"
disp.mid_level = 0.0
disp.strength = 0.5
z_base = fr._stable_water_surface_z(ob_m1s)
ray_base = fr._project_spots_z_batch(ob_m1s, [(0.0, 0.0)], 0.0)[0]
assert z_base > 0.25, f"Expected displaced Z > 0.25, got {z_base}"
assert abs(ray_base - z_base) < 1e-4, f"Baseline raycast did not hit displaced surface: ray={ray_base}, z={z_base}"
assert not fr._managed_sampling_modifiers(ob_m1s)
for bad_name in ("HoY_ImpactSubdiv", "HoY_GN_WaterImpactRipples"):
    disp.name = bad_name
    assert not fr._managed_sampling_modifiers(ob_m1s), f"Unrelated DISPLACE matched as managed under {bad_name}"
    assert abs(fr._stable_water_surface_z(ob_m1s) - z_base) < 1e-4
    ray_got = fr._project_spots_z_batch(ob_m1s, [(0.0, 0.0)], 0.0)[0]
    assert abs(ray_got - ray_base) < 1e-4, f"Projected Z changed under {bad_name}: {ray_got} vs {ray_base}"
    assert disp.show_viewport is True
ob_m1s[own_mod.KEY_WATER_SUBSURF_UID] = "invalid"
ob_m1s[own_mod.KEY_WATER_SPRAY_UID] = "invalid"
ob_m1s[fr.KEY_IMPACT_SUBDIV_UID] = True
ob_m1s[fr.KEY_IMPACT_RIPPLES_UID] = "bad"
assert own_mod.find_all_managed_subsurf_modifiers(ob_m1s) == []
assert own_mod.find_all_managed_spray_modifiers(ob_m1s) == []
assert fr._find_managed_impact_subdiv(ob_m1s) is None
assert abs(fr._stable_water_surface_z(ob_m1s) - z_base) < 1e-4
assert abs(fr._project_spots_z_batch(ob_m1s, [(0.0, 0.0)], 0.0)[0] - ray_base) < 1e-4
bpy.data.objects.remove(ob_m1s, do_unlink=True)

# r7 M1: rebuilding with corrupted UID metadata recovers corroborated GN mods or warns without duplicating Subsurf.
import bl_ext.user_default.hoy_water_caustics_ext.gn_ripples as gr_mod
me_rm1p = bpy.data.meshes.new("CorruptPhysika")
me_rm1p.from_pydata([(0.50, 0.0, 0.80), (0.0, 0.0, 0.0), (0.0, 0.01, 0.0)], [], [(0, 1, 2)])
ob_rm1p = bpy.data.objects.new("CorruptPhysika", me_rm1p)
scene.collection.objects.link(ob_rm1p)
fr.fit_physika_breakup_rig(scene, [ob_rm1p], water_obj=None, water_z=0.0, origin_xy=(0.0, 0.0), jet_count=2, fit_frames=[1], erode_threshold=0.0)
ob_rm1p[fr.KEY_PHYS_BREAKUP_UID] = "invalid"
fr.fit_physika_breakup_rig(scene, [ob_rm1p], water_obj=None, water_z=0.0, origin_xy=(0.0, 0.0), jet_count=2, fit_frames=[1], erode_threshold=0.0)
assert len([m for m in ob_rm1p.modifiers if m.type == "NODES"]) == 1
assert isinstance(ob_rm1p[fr.KEY_PHYS_BREAKUP_UID], int)
fr.remove_physika_breakup_rig([ob_rm1p])
assert len([m for m in ob_rm1p.modifiers if m.type == "NODES"]) == 0
bpy.data.objects.remove(ob_rm1p, do_unlink=True)

foam_img_t = bpy.data.images.new("CorruptSprayFoam", width=4, height=4)
me_rm1s = bpy.data.meshes.new("CorruptSpray")
me_rm1s.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_rm1s = bpy.data.objects.new("CorruptSpray", me_rm1s)
scene.collection.objects.link(ob_rm1s)
gr_mod.build_gn_spray_rig(ob_rm1s, foam_img=foam_img_t, mode="periodic")
ob_rm1s[own_mod.KEY_WATER_SPRAY_UID] = "invalid"
gr_mod.build_gn_spray_rig(ob_rm1s, foam_img=foam_img_t, mode="periodic")
assert len([m for m in ob_rm1s.modifiers if m.type == "NODES"]) == 1
assert isinstance(ob_rm1s[own_mod.KEY_WATER_SPRAY_UID], int)
assert own_mod.remove_managed_spray_modifier(ob_rm1s) is True
assert len([m for m in ob_rm1s.modifiers if m.type == "NODES"]) == 0
bpy.data.objects.remove(ob_rm1s, do_unlink=True)
bpy.data.images.remove(foam_img_t)

me_rm1w = bpy.data.meshes.new("CorruptSubsurf")
me_rm1w.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_rm1w = bpy.data.objects.new("CorruptSubsurf", me_rm1w)
scene.collection.objects.link(ob_rm1w)
sn_mod._ensure_water_subsurf(ob_rm1w, enabled=True)
ob_rm1w[own_mod.KEY_WATER_SUBSURF_UID] = "invalid"
w_msg = sn_mod._ensure_water_subsurf(ob_rm1w, enabled=True)
assert w_msg and "unresolved" in w_msg.lower()
assert len([m for m in ob_rm1w.modifiers if m.name.startswith("HoY_Water_Subsurf")]) == 1
assert ob_rm1w[own_mod.KEY_WATER_SUBSURF_UID] == "invalid"
bpy.data.objects.remove(ob_rm1w, do_unlink=True)

me_rm1i = bpy.data.meshes.new("CorruptImpactSubdiv")
me_rm1i.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_rm1i = bpy.data.objects.new("CorruptImpactSubdiv", me_rm1i)
scene.collection.objects.link(ob_rm1i)
fr.build_impact_contact_rig(scene, ob_rm1i, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=3, build_splashes=False)
ob_rm1i[fr.KEY_IMPACT_SUBDIV_UID] = "invalid"
res_rm1i = fr.build_impact_contact_rig(scene, ob_rm1i, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=3, build_splashes=False)
assert any("unresolved" in w.lower() for w in res_rm1i["warnings"])
assert len([m for m in ob_rm1i.modifiers if m.name.startswith("HoY_ImpactSubdiv")]) == 1
assert ob_rm1i[fr.KEY_IMPACT_SUBDIV_UID] == "invalid"
bpy.data.objects.remove(ob_rm1i, do_unlink=True)

# r7 M2: fractional float UID values never match integer persistent_uid or authorize deletion.
me_rm2 = bpy.data.meshes.new("FractionalUidGuard")
me_rm2.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_rm2 = bpy.data.objects.new("FractionalUidGuard", me_rm2)
scene.collection.objects.link(ob_rm2)
m_ws = ob_rm2.modifiers.new("HoY_Water_Subsurf", type="SUBSURF")
m_ws.subdivision_type = "SIMPLE"
m_is = ob_rm2.modifiers.new("HoY_ImpactSubdiv", type="SUBSURF")
m_is.subdivision_type = "SIMPLE"
m_sp_ng = bpy.data.node_groups.new("HoY_GN_SplashSpray_frac", "GeometryNodeTree")
m_sp_ng["hoy_water_managed_ng"] = True
m_sp_ng["hoy_water_group_kind"] = "spray"
m_sp = ob_rm2.modifiers.new("HoY_GN_SplashSpray", type="NODES")
m_sp.node_group = m_sp_ng
m_rp_ng = bpy.data.node_groups.new("HoY_GN_WaterImpactRipples_frac", "GeometryNodeTree")
m_rp_ng["hoy_water_fountain_managed_ng"] = True
m_rp_ng["hoy_water_group_kind"] = "impact_ripples"
m_rp = ob_rm2.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
m_rp.node_group = m_rp_ng
m_ph_ng = bpy.data.node_groups.new("HoY_GN_PhysikaBreakup_frac", "GeometryNodeTree")
m_ph_ng["hoy_water_fountain_managed_ng"] = True
m_ph_ng["hoy_water_group_kind"] = "physika_breakup"
m_ph = ob_rm2.modifiers.new("HoY_GN_PhysikaBreakup", type="NODES")
m_ph.node_group = m_ph_ng
# r7 M2 + r8 L1: fractional floats and non-canonical strings never match or authorize deletion (cleanup checked per value).
for bad_val_fn in (
    lambda u: float(u) + 0.5,
    lambda u: float(u),
    lambda u: f"+00{int(u)}",
    lambda u: f"000{int(u)}",
    lambda u: f"\u00a0{int(u)}\u00a0",
):
    ob_rm2[own_mod.KEY_WATER_SUBSURF_UID] = bad_val_fn(m_ws.persistent_uid)
    ob_rm2[fr.KEY_IMPACT_SUBDIV_UID] = bad_val_fn(m_is.persistent_uid)
    ob_rm2[own_mod.KEY_WATER_SPRAY_UID] = bad_val_fn(m_sp.persistent_uid)
    ob_rm2[fr.KEY_IMPACT_RIPPLES_UID] = bad_val_fn(m_rp.persistent_uid)
    ob_rm2[fr.KEY_PHYS_BREAKUP_UID] = bad_val_fn(m_ph.persistent_uid)
    assert own_mod.find_all_managed_subsurf_modifiers(ob_rm2) == []
    assert own_mod.find_all_managed_spray_modifiers(ob_rm2) == []
    assert fr._find_managed_impact_subdiv(ob_rm2) is None
    assert fr._find_managed_impact_ripples(ob_rm2) is None
    assert fr._find_managed_physika_breakup(ob_rm2) is None
    fr.remove_impact_contact_rig(ob_rm2)
    own_mod.remove_managed_subsurf_modifier(ob_rm2)
    own_mod.remove_managed_spray_modifier(ob_rm2)
    fr.remove_physika_breakup_rig([ob_rm2])
    assert all(ob_rm2.modifiers.get(n) is not None for n in ("HoY_Water_Subsurf", "HoY_ImpactSubdiv", "HoY_GN_SplashSpray", "HoY_GN_WaterImpactRipples", "HoY_GN_PhysikaBreakup"))
    assert all(k in ob_rm2 for k in (own_mod.KEY_WATER_SUBSURF_UID, fr.KEY_IMPACT_SUBDIV_UID, own_mod.KEY_WATER_SPRAY_UID, fr.KEY_IMPACT_RIPPLES_UID, fr.KEY_PHYS_BREAKUP_UID))
assert own_mod.parse_uid_int(str(int(m_ws.persistent_uid))) == int(m_ws.persistent_uid)

# r8 M1 + M4: stale integer UID (999999), repeated Clear, displacement toggle OFF->ON, and detach->rebuild.
stale_int = 999999
me_r8 = bpy.data.meshes.new("StaleIntAll5")
me_r8.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_r8 = bpy.data.objects.new("StaleIntAll5", me_r8)
scene.collection.objects.link(ob_r8)
foam_img_r8 = bpy.data.images.new("StaleFoamR8", width=4, height=4)
sn_mod._ensure_water_subsurf(ob_r8, enabled=True)
gr_mod.build_gn_spray_rig(ob_r8, foam_img=foam_img_r8, mode="periodic")
fr.build_impact_contact_rig(scene, ob_r8, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=2, build_splashes=False)
fr.fit_physika_breakup_rig(scene, [ob_r8], water_obj=None, water_z=0.0, origin_xy=(0.0, 0.0), jet_count=2, fit_frames=[1], erode_threshold=0.0)
for k in (own_mod.KEY_WATER_SUBSURF_UID, own_mod.KEY_WATER_SPRAY_UID, fr.KEY_IMPACT_SUBDIV_UID, fr.KEY_IMPACT_RIPPLES_UID, fr.KEY_PHYS_BREAKUP_UID):
    ob_r8[k] = stale_int
# Repeated Clear preserves unresolved candidates and UIDs (never falls through to legacy delete).
for _ in range(2):
    fr.remove_physika_breakup_rig([ob_r8])
    fr.remove_impact_contact_rig(ob_r8)
    own_mod.remove_managed_subsurf_modifier(ob_r8)
    own_mod.remove_managed_spray_modifier(ob_r8)
    assert all(k in ob_r8 for k in (own_mod.KEY_WATER_SUBSURF_UID, own_mod.KEY_WATER_SPRAY_UID, fr.KEY_IMPACT_SUBDIV_UID, fr.KEY_IMPACT_RIPPLES_UID, fr.KEY_PHYS_BREAKUP_UID))
# Displacement OFF -> ON and Detach -> rebuild do not duplicate Subsurf; GN mods recover to 1.
assert sn_mod._ensure_water_subsurf(ob_r8, enabled=False) is None
assert own_mod.KEY_WATER_SUBSURF_UID in ob_r8
w_warn_r8 = sn_mod._ensure_water_subsurf(ob_r8, enabled=True)
assert w_warn_r8 and "unresolved" in w_warn_r8.lower()
assert len([m for m in ob_r8.modifiers if m.name.startswith("HoY_Water_Subsurf")]) == 1
own_mod.detach_rig(ob_r8, scene=scene)
assert own_mod.KEY_WATER_SUBSURF_UID in ob_r8 and own_mod.KEY_WATER_SPRAY_UID in ob_r8
gr_mod.build_gn_spray_rig(ob_r8, foam_img=foam_img_r8, mode="periodic")
assert len([m for m in ob_r8.modifiers if own_mod.is_managed_spray_group(getattr(m, "node_group", None))]) == 1
assert isinstance(ob_r8[own_mod.KEY_WATER_SPRAY_UID], int) and ob_r8[own_mod.KEY_WATER_SPRAY_UID] != stale_int
res_r8_imp = fr.build_impact_contact_rig(scene, ob_r8, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=2, build_splashes=False)
assert any("unresolved" in w.lower() for w in res_r8_imp["warnings"])
assert len([m for m in ob_r8.modifiers if m.name.startswith("HoY_ImpactSubdiv")]) == 1
rip_r8 = [m for m in ob_r8.modifiers if fr._is_managed_impact_ripples_mod(m)]
assert len(rip_r8) == 1
assert int(ob_r8[fr.KEY_IMPACT_RIPPLES_UID]) == int(rip_r8[0].persistent_uid)
fr.fit_physika_breakup_rig(scene, [ob_r8], water_obj=None, water_z=0.0, origin_xy=(0.0, 0.0), jet_count=2, fit_frames=[1], erode_threshold=0.0)
ph_r8 = [m for m in ob_r8.modifiers if fr._is_managed_physika_mod(m)]
assert len(ph_r8) == 1
assert int(ob_r8[fr.KEY_PHYS_BREAKUP_UID]) == int(ph_r8[0].persistent_uid)
bpy.data.objects.remove(ob_r8, do_unlink=True)

# r9 M1: unresolved ripple UID still transfers shared original material backup so detach restores Original/DATA.
for bad_rip_uid in ("000424", 999999):
    m_r9_sh = bpy.data.materials.new(f"SharedOrigR9_{bad_rip_uid}")
    me_r9_1 = bpy.data.meshes.new(f"SharedW1_{bad_rip_uid}")
    me_r9_1.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    me_r9_1.materials.append(m_r9_sh)
    ob_r9_1 = bpy.data.objects.new(me_r9_1.name, me_r9_1)
    ob_r9_2 = bpy.data.objects.new(f"SharedW2_{bad_rip_uid}", me_r9_1)
    scene.collection.objects.link(ob_r9_1)
    scene.collection.objects.link(ob_r9_2)
    fr.build_impact_contact_rig(scene, ob_r9_1, [(0.0, 0.0)], auto_subdivide=False, build_splashes=False)
    assert ob_r9_1.material_slots[0].link == "OBJECT" and ob_r9_1.material_slots[0].material is not m_r9_sh
    ob_r9_1[fr.KEY_IMPACT_RIPPLES_UID] = bad_rip_uid
    sn_mod.apply_water_caustic_rig(
        scene,
        ob_r9_1,
        None,
        height_pattern_first=str(bake_dir / "height_0001.exr"),
        normal_pattern_first=str(bake_dir / "normal_0001.exr"),
        caustics_pattern_first=str(bake_dir / "caustics_0001.exr"),
        projection_mode="SHADER_PROJECTION",
        use_true_displacement=False,
        apply_h3_cycles_preset=False,
        cpu_only=True,
    )
    own_mod.detach_rig(ob_r9_1, scene=scene)
    assert ob_r9_1.material_slots[0].material is m_r9_sh and ob_r9_1.material_slots[0].link == "DATA", (
        f"Original shared mat lost for ripple UID={bad_rip_uid!r}"
    )
    bpy.data.objects.remove(ob_r9_2, do_unlink=True)
    bpy.data.objects.remove(ob_r9_1, do_unlink=True)
    if m_r9_sh.users == 0:
        bpy.data.materials.remove(m_r9_sh)

# r9 M2: HOY_OT_build_gn_spray_rig cancels atomically on ambiguous spray candidates before rig-ID or image reload.
r9_op_dir = bake_dir.parent / "r9_spray_op"
props.output_dir = str(r9_op_dir)
props.last_manifest_path = ""
props.overwrite = True
props.resolution = 32
props.num_frames = 2
props.warmup_frames = 0
props.foam_enabled = True
props.surface_height_path = ""
props.mode = "periodic"
props.domain_size_m = 4.0
assert bpy.ops.hoy_water.bake_sequence() == {"FINISHED"}
props.foam_enabled = False
me_r9_op = bpy.data.meshes.new("AmbigSprayOpWater")
me_r9_op.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_r9_op = bpy.data.objects.new("AmbigSprayOpWater", me_r9_op)
scene.collection.objects.link(ob_r9_op)
existing_r9_rid = "abc123def456"
ob_r9_op[own_mod.KEY_WATER_RIG_ID] = existing_r9_rid
old_foam_img = bpy.data.images.new(f"HoY_Water_foam_{existing_r9_rid[:8]}", width=4, height=4)
old_foam_img.filepath = "//untouched_sentinel.exr"
for _i in range(2):
    _sp_ng = bpy.data.node_groups.new(f"HoY_GN_SplashSpray_amb_{_i}", "GeometryNodeTree")
    _sp_ng["hoy_water_managed_ng"] = True
    _sp_ng["hoy_water_group_kind"] = "spray"
    _sp_m = ob_r9_op.modifiers.new(f"HoY_GN_SplashSpray_amb_{_i}", type="NODES")
    _sp_m.node_group = _sp_ng
ob_r9_op[own_mod.KEY_WATER_SPRAY_UID] = "invalid"
props.output_dir = str(r9_op_dir)
props.last_manifest_path = ""
props.water_object = ob_r9_op
try:
    op_res_r9 = bpy.ops.hoy_water.build_gn_spray_rig()
    assert op_res_r9 == {"CANCELLED"}
except RuntimeError as _exc_r9:
    assert "managed spray modifiers" in str(_exc_r9).lower(), f"Unexpected spray error: {_exc_r9}"
assert ob_r9_op[own_mod.KEY_WATER_RIG_ID] == existing_r9_rid
assert old_foam_img.filepath == "//untouched_sentinel.exr"
bpy.data.objects.remove(ob_r9_op, do_unlink=True)
bpy.data.images.remove(old_foam_img)

# r9 M3: spray rebuild preserves valid mixed-stack order (Array stays before Ripples) and moves minimally when violated.
me_r9_m3 = bpy.data.meshes.new("MixedStackOrder")
me_r9_m3.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_r9_m3 = bpy.data.objects.new("MixedStackOrder", me_r9_m3)
scene.collection.objects.link(ob_r9_m3)
ob_r9_m3.modifiers.new("UserArray", type="ARRAY")
fr.build_impact_contact_rig(scene, ob_r9_m3, [(0.0, 0.0)], auto_subdivide=False, build_splashes=False)
gr_mod.build_gn_spray_rig(ob_r9_m3, foam_img=foam_img_r8, mode="periodic")
# Place UserArray before Ripples: [UserArray, Ripples, Spray]
ob_r9_m3.modifiers.move(ob_r9_m3.modifiers.find("UserArray"), 0)
ob_r9_m3.modifiers.move(ob_r9_m3.modifiers.find("HoY_GN_WaterImpactRipples"), 1)
assert [m.name for m in ob_r9_m3.modifiers] == ["UserArray", "HoY_GN_WaterImpactRipples", "HoY_GN_SplashSpray"]
gr_mod.build_gn_spray_rig(ob_r9_m3, foam_img=foam_img_r8, mode="periodic")
assert [m.name for m in ob_r9_m3.modifiers] == ["UserArray", "HoY_GN_WaterImpactRipples", "HoY_GN_SplashSpray"]
# Add Water Subsurf before UserArray: [WaterSubsurf, UserArray, Ripples, Spray] stays exact.
sn_mod._ensure_water_subsurf(ob_r9_m3, enabled=True)
ob_r9_m3.modifiers.move(ob_r9_m3.modifiers.find("HoY_Water_Subsurf"), 0)
assert [m.name for m in ob_r9_m3.modifiers] == ["HoY_Water_Subsurf", "UserArray", "HoY_GN_WaterImpactRipples", "HoY_GN_SplashSpray"]
gr_mod.build_gn_spray_rig(ob_r9_m3, foam_img=foam_img_r8, mode="periodic")
assert [m.name for m in ob_r9_m3.modifiers] == ["HoY_Water_Subsurf", "UserArray", "HoY_GN_WaterImpactRipples", "HoY_GN_SplashSpray"]
# Violated order [WaterSubsurf, UserArray, Spray, Ripples] moves Ripples minimally right before Spray.
ob_r9_m3.modifiers.move(ob_r9_m3.modifiers.find("HoY_GN_SplashSpray"), 2)
gr_mod.build_gn_spray_rig(ob_r9_m3, foam_img=foam_img_r8, mode="periodic")
assert [m.name for m in ob_r9_m3.modifiers] == ["HoY_Water_Subsurf", "UserArray", "HoY_GN_WaterImpactRipples", "HoY_GN_SplashSpray"]
bpy.data.objects.remove(ob_r9_m3, do_unlink=True)

# r9 M4: caustic reapplication recovers stale spray on foam rebake and warns explicitly when foam is absent.
me_r9_m4 = bpy.data.meshes.new("CausticSprayRebake")
me_r9_m4.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_r9_m4 = bpy.data.objects.new("CausticSprayRebake", me_r9_m4)
scene.collection.objects.link(ob_r9_m4)
sp_r9_m4 = gr_mod.build_gn_spray_rig(ob_r9_m4, foam_img=foam_img_r8, domain_size_m=4.0, mode="periodic")
sp_r9_m4_uid = int(sp_r9_m4.persistent_uid)
ob_r9_m4[own_mod.KEY_WATER_SPRAY_UID] = 999999
sn_mod.apply_water_caustic_rig(
    scene,
    ob_r9_m4,
    None,
    height_pattern_first=str(bake_dir / "height_0001.exr"),
    normal_pattern_first=str(bake_dir / "normal_0001.exr"),
    caustics_pattern_first=str(bake_dir / "caustics_0001.exr"),
    foam_pattern_first=str(r9_op_dir / "foam_0001.exr"),
    domain_size_m=7.0,
    projection_mode="SHADER_PROJECTION",
    use_true_displacement=False,
    apply_h3_cycles_preset=False,
    cpu_only=True,
)
assert int(ob_r9_m4[own_mod.KEY_WATER_SPRAY_UID]) == sp_r9_m4_uid
ob_r9_m4[own_mod.KEY_WATER_SPRAY_UID] = 999999
res_m4_nofoam = sn_mod.apply_water_caustic_rig(
    scene,
    ob_r9_m4,
    None,
    height_pattern_first=str(bake_dir / "height_0001.exr"),
    normal_pattern_first=str(bake_dir / "normal_0001.exr"),
    caustics_pattern_first=str(bake_dir / "caustics_0001.exr"),
    foam_pattern_first=None,
    projection_mode="SHADER_PROJECTION",
    use_true_displacement=False,
    apply_h3_cycles_preset=False,
    cpu_only=True,
)
assert ob_r9_m4.modifiers.get("HoY_GN_SplashSpray") is not None
assert any("unresolved" in w.lower() and "spray" in w.lower() for w in res_m4_nofoam["warnings"])
bpy.data.objects.remove(ob_r9_m4, do_unlink=True)

# r8 M2: spray recovery enforces max(ws, imp_sub) < rip < spray across ALL 24 permutations.
me_r8p = bpy.data.meshes.new("SprayRecoveryPerms")
me_r8p.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_r8p = bpy.data.objects.new("SprayRecoveryPerms", me_r8p)
scene.collection.objects.link(ob_r8p)
sn_mod._ensure_water_subsurf(ob_r8p, enabled=True)
fr.build_impact_contact_rig(scene, ob_r8p, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=2, build_splashes=False)
gr_mod.build_gn_spray_rig(ob_r8p, foam_img=foam_img_r8, mode="periodic")
for perm in itertools.permutations(["HoY_Water_Subsurf", "HoY_ImpactSubdiv", "HoY_GN_WaterImpactRipples", "HoY_GN_SplashSpray"]):
    for target_idx, m_name in enumerate(perm):
        cur_idx = ob_r8p.modifiers.find(m_name)
        if cur_idx != target_idx:
            ob_r8p.modifiers.move(cur_idx, target_idx)
    ob_r8p[own_mod.KEY_WATER_SPRAY_UID] = "invalid"
    gr_mod.build_gn_spray_rig(ob_r8p, foam_img=foam_img_r8, mode="periodic")
    p_ws = ob_r8p.modifiers.find("HoY_Water_Subsurf")
    p_is = ob_r8p.modifiers.find("HoY_ImpactSubdiv")
    p_rp = ob_r8p.modifiers.find("HoY_GN_WaterImpactRipples")
    p_sp = ob_r8p.modifiers.find("HoY_GN_SplashSpray")
    assert max(p_ws, p_is) < p_rp < p_sp, f"Spray recovery perm {perm} failed: ws={p_ws}, is={p_is}, rp={p_rp}, sp={p_sp}"
bpy.data.objects.remove(ob_r8p, do_unlink=True)
bpy.data.images.remove(foam_img_r8)

# r8 M3: ambiguous corrupted impact-ripple rebuild rejects atomically before mutating HoY_ImpactSubdiv.
me_r8a = bpy.data.meshes.new("AmbiguousRipplesAtomic")
me_r8a.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_r8a = bpy.data.objects.new("AmbiguousRipplesAtomic", me_r8a)
scene.collection.objects.link(ob_r8a)
fr.build_impact_contact_rig(scene, ob_r8a, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=3, build_splashes=False)
dup_ng = bpy.data.node_groups.new("HoY_GN_WaterImpactRipples_dup", "GeometryNodeTree")
dup_ng["hoy_water_fountain_managed_ng"] = True
dup_ng["hoy_water_group_kind"] = "impact_ripples"
dup_m = ob_r8a.modifiers.new("HoY_GN_WaterImpactRipples_dup", type="NODES")
dup_m.node_group = dup_ng
ob_r8a[fr.KEY_IMPACT_RIPPLES_UID] = "invalid"
orig_sub_uid = int(ob_r8a[fr.KEY_IMPACT_SUBDIV_UID])
orig_order = [m.name for m in ob_r8a.modifiers]
for kwargs in (
    {"auto_subdivide": True, "subdiv_level": 2},
    {"auto_subdivide": True, "subdiv_level": 6},
    {"auto_subdivide": False},
):
    try:
        fr.build_impact_contact_rig(scene, ob_r8a, [(0.0, 0.0)], build_splashes=False, **kwargs)
        raise AssertionError(f"Expected ValueError for ambiguous ripples with {kwargs}")
    except ValueError:
        pass
    assert int(ob_r8a[fr.KEY_IMPACT_SUBDIV_UID]) == orig_sub_uid
    sub_chk = ob_r8a.modifiers.get("HoY_ImpactSubdiv")
    assert sub_chk is not None and sub_chk.levels == 3 and sub_chk.render_levels == 3
    assert [m.name for m in ob_r8a.modifiers] == orig_order
bpy.data.objects.remove(ob_r8a, do_unlink=True)
bpy.data.node_groups.remove(dup_ng)

bpy.data.objects.remove(ob_rm2, do_unlink=True)
for _ng in (m_sp_ng, m_rp_ng, m_ph_ng):
    bpy.data.node_groups.remove(_ng)

# H1: stale UID matching an unrelated GN modifier is NOT treated as managed.
me_stale = bpy.data.meshes.new("StaleUid")
me_stale.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
ob_stale = bpy.data.objects.new("StaleUid", me_stale)
scene.collection.objects.link(ob_stale)
u_gn = ob_stale.modifiers.new("UserNodes", type="NODES")
ob_stale["hoy_water_impact_ripples_uid"] = int(u_gn.persistent_uid)
assert fr._find_managed_impact_ripples(ob_stale) is None
fr.remove_impact_contact_rig(ob_stale)
assert ob_stale.modifiers.get("UserNodes") is not None
bpy.data.objects.remove(ob_stale, do_unlink=True)

# H2: modern auto_subdivide=False rig does NOT adopt or delete a user HoY_ImpactSubdiv modifier.
me_leg = bpy.data.meshes.new("UserSubdivGuard")
me_leg.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_leg = bpy.data.objects.new("UserSubdivGuard", me_leg)
scene.collection.objects.link(ob_leg)
u_leg_sub = ob_leg.modifiers.new("HoY_ImpactSubdiv", type="SUBSURF")
u_leg_sub.subdivision_type = "SIMPLE"
fr.build_impact_contact_rig(scene, ob_leg, [(0.0, 0.0)], auto_subdivide=False, build_splashes=False)
assert fr._find_managed_impact_subdiv(ob_leg) is None
fr.remove_impact_contact_rig(ob_leg)
assert ob_leg.modifiers.get("HoY_ImpactSubdiv") is not None
bpy.data.objects.remove(ob_leg, do_unlink=True)

# H3: unowned shared original material containing HoY_ImpactFoamLayer survives rehook untouched.
me_h3m = bpy.data.meshes.new("RehookOwnerGuard")
me_h3m.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
ob_h3m = bpy.data.objects.new("RehookOwnerGuard", me_h3m)
scene.collection.objects.link(ob_h3m)
ob_h3m["hoy_water_orig_water_mat"] = backup_mat
ob_h3m["hoy_water_impact_foam_params_json"] = json.dumps({"ramp_min": 0.12, "ramp_max": 0.58, "peak_opacity": 0.62, "noise_scale": 28.0, "drift_speed": 0.008, "foam_color": [0.96, 0.99, 1.0], "foam_roughness": 0.24})
r_h3m = ob_h3m.modifiers.new("HoY_GN_WaterImpactRipples", type="NODES")
ng_h3m = bpy.data.node_groups.new("RipH3m", "GeometryNodeTree")
ng_h3m["hoy_water_fountain_managed_ng"] = True
ng_h3m["hoy_water_group_kind"] = "impact_ripples"
r_h3m.node_group = ng_h3m
ob_h3m["hoy_water_impact_ripples_uid"] = int(r_h3m.persistent_uid)
fr.rehook_impact_foam_after_caustic_rig(scene, ob_h3m)
assert backup_mat.node_tree.nodes.get("HoY_ImpactFoamLayer") is not None
bpy.data.objects.remove(ob_h3m, do_unlink=True)
bpy.data.node_groups.remove(ng_h3m)

# H4: 64-sided n-gon respects topology-aware 250,000-face budget across combined subdiv.
me_ngon = bpy.data.meshes.new("Ngon64")
v_ng = [(math.cos(2 * math.pi * k / 64.0), math.sin(2 * math.pi * k / 64.0), 0.0) for k in range(64)]
me_ngon.from_pydata(v_ng, [], [tuple(range(64))])
ob_ngon = bpy.data.objects.new("Ngon64", me_ngon)
scene.collection.objects.link(ob_ngon)
fr.build_impact_contact_rig(scene, ob_ngon, [(0.0, 0.0)], auto_subdivide=True, subdiv_level=7, build_splashes=False)
sn_mod._ensure_water_subsurf(ob_ngon, enabled=True)
ws_n = ob_ngon.modifiers.get("HoY_Water_Subsurf")
im_n = ob_ngon.modifiers.get("HoY_ImpactSubdiv")
tot_n = (0 if ws_n is None else ws_n.render_levels) + (0 if im_n is None else im_n.render_levels)
assert fr.estimate_subdiv_faces(me_ngon, tot_n) <= 250_000, f"64-gon exceeded budget: tot={tot_n}, est={fr.estimate_subdiv_faces(me_ngon, tot_n)}"
bpy.data.objects.remove(ob_ngon, do_unlink=True)

# M4: switching shared material slot restores prior _ImpactCopy cleanly.
m_sh2 = bpy.data.materials.new("SharedBase2")
me_ms = bpy.data.meshes.new("MultiSlotWater")
me_ms.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
me_ms.materials.append(shared_base)
me_ms.materials.append(m_sh2)
ob_ms = bpy.data.objects.new("MultiSlotWater", me_ms)
ob_ms_peer = bpy.data.objects.new("MultiSlotPeer", me_ms)
scene.collection.objects.link(ob_ms)
scene.collection.objects.link(ob_ms_peer)
fr.hook_water_impact_foam_shader(scene, ob_ms, target_slot_idx=0)
assert ob_ms.material_slots[0].material is not shared_base
fr.hook_water_impact_foam_shader(scene, ob_ms, target_slot_idx=1)
assert ob_ms.material_slots[0].material is shared_base, "Slot 0 _ImpactCopy was not restored on switch!"
assert ob_ms.material_slots[1].material is not m_sh2
bpy.data.objects.remove(ob_ms_peer, do_unlink=True)
bpy.data.objects.remove(ob_ms, do_unlink=True)

# M1: single in-sector vertex counts as 1 (not 2).
me_one = bpy.data.meshes.new("OneVertPhysika")
me_one.from_pydata([(0.50, 0.0, 0.80), (0.0, 0.0, 0.0), (0.0, 0.01, 0.0)], [], [(0, 1, 2)])
ob_one = bpy.data.objects.new("OneVertPhysika", me_one)
scene.collection.objects.link(ob_one)
one_res = fr.fit_physika_breakup_rig(scene, [ob_one], water_obj=None, water_z=0.0, origin_xy=(0.0, 0.0), jet_count=4, fit_frames=[1], erode_threshold=0.0)
assert one_res["sample_counts"][0] == 1, f"Expected unique sample count 1, got {one_res['sample_counts']}"
bpy.data.objects.remove(ob_one, do_unlink=True)

# L2: submerged nozzle reports measured_cuts near target 0.56 (not >1.0).
sub_f = fr.build_fountain_stream_rig(
    scene,
    water_obj=None,
    origin_xy=(0.0, 0.0),
    water_z=0.0,
    nozzle_z_offset=-2.0,
    jet_count=2,
    peak_height_m=1.10,
    peak_variation_m=0.0,
    landing_radius_m=0.90,
    landing_variation_m=0.0,
    breakup_arc_fraction=0.56,
    breakup_variation=0.0,
    droplets_per_arc=20,
    include_center_geyser=False,
)
assert all(0.52 <= c <= 0.60 for c in sub_f["measured_cuts"]), f"Submerged measured_cuts wrong: {sub_f['measured_cuts']}"

# Final full clear leaves zero managed modifiers/objects AND zero-splash fast path returns False.
assert bpy.ops.hoy_water.clear_fountain_contact_rigs() == {"FINISHED"}
assert not any(o.get("hoy_water_fountain_rig_kind") for o in bpy.data.objects)
assert dw.modifiers.get("HoY_ImpactSubdiv") is None
assert phys_ob.modifiers.get("HoY_GN_PhysikaBreakup") is None
assert fr.has_orphaned_splash_objects() is False
print("FOUNTAIN_CONTACT_SMOKE_OK")
'''


class TestFountainContactBlenderSmoke(unittest.TestCase):
    def test_blender_extension_fountain_and_contact_rigs(self) -> None:
        blender_exe = _find_blender_exe()
        if not blender_exe.is_file():
            self.skipTest(f"Blender 5.2 not found at {blender_exe}")
        if str(TOOLS_DIR) not in sys.path:
            sys.path.insert(0, str(TOOLS_DIR))
        import build_extension  # noqa: E402

        with tempfile.TemporaryDirectory(prefix="hoy_wc_fountain_smoke_") as tmp:
            tdir = Path(tmp)
            dist_dir = tdir / "dist"
            cfg_dir = tdir / "cfg"
            ext_dir = tdir / "ext"
            work_dir = tdir / "work"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            ext_dir.mkdir(parents=True, exist_ok=True)
            work_dir.mkdir(parents=True, exist_ok=True)
            zip_path = build_extension.build_extension_zip(dist_dir, blender_exe=blender_exe)

            env = dict(os.environ)
            env["BLENDER_USER_CONFIG"] = str(cfg_dir)
            env["BLENDER_USER_EXTENSIONS"] = str(ext_dir)
            env["PYTHONPATH"] = ""
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONPYCACHEPREFIX"] = os.environ.get("PYTHONPYCACHEPREFIX") or str(tdir / "pycache")

            install = subprocess.run(  # nosec B603
                [  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-tainted-env-args.dangerous-subprocess-use-tainted-env-args
                    str(blender_exe),
                    "-b",
                    "--python-exit-code",
                    "1",
                    "--command",
                    "extension",
                    "install-file",
                    "-r",
                    "user_default",
                    "-e",
                    str(zip_path),
                ],
                cwd=str(tdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=120.0,
                check=False,
            )
            self.assertEqual(install.returncode, 0, msg=install.stdout + "\n" + install.stderr)

            inner = tdir / "smoke.py"
            inner.write_text(_BLENDER_SMOKE_SCRIPT, encoding="utf-8", newline="\n")
            run = subprocess.run(  # nosec B603
                [str(blender_exe), "-b", "--python-exit-code", "1", "--python", str(inner), "--", str(work_dir)],  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-tainted-env-args.dangerous-subprocess-use-tainted-env-args
                cwd=str(tdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=180.0,
                check=False,
            )
            self.assertEqual(run.returncode, 0, msg=run.stdout + "\n" + run.stderr)
            self.assertIn("FOUNTAIN_CONTACT_SMOKE_OK", run.stdout)


if __name__ == "__main__":
    unittest.main()
