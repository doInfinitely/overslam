"""Headless Blender 4.2: import an OWMDL with the io_scene_owm extension and render a turntable.

    blender.exe -b --python blender_turntable.py -- <model.owmdl> <out_dir> [n_views] [res_x res_y]

The extension must sit in <blender>/4.2/extensions/system/io_scene_owm (copied from the
overtools/io_scene_owm repo); a local repo is added on the fly if that fails.
Writes view_00.png.., turntable.blend and info.json (bounding box in Blender metres, Z up).
"""
import json
import math
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
model = argv[0]
out_dir = argv[1]
n_views = int(argv[2]) if len(argv) > 2 else 8
res = (int(argv[3]), int(argv[4])) if len(argv) > 4 else (768, 1024)
os.makedirs(out_dir, exist_ok=True)


def enable_addon():
    try:
        bpy.ops.extensions.repo_refresh_all()
    except Exception as e:  # noqa
        print("repo_refresh_all:", e)
    for mod in ("bl_ext.system.io_scene_owm", "bl_ext.user_default.io_scene_owm", "bl_ext.owm.io_scene_owm"):
        try:
            bpy.ops.preferences.addon_enable(module=mod)
            if mod in bpy.context.preferences.addons:
                print("enabled", mod)
                return mod
        except Exception as e:  # noqa
            print("enable failed", mod, e)
    # add a local repo pointing at the extension's parent dir
    here = os.path.dirname(os.path.dirname(os.path.abspath(bpy.app.binary_path)))
    ext_dir = os.path.join(os.path.dirname(bpy.app.binary_path), bpy.app.version_string[:3], "extensions", "system")
    print("adding local repo", ext_dir)
    bpy.ops.preferences.extension_repo_add(name="owm", type="LOCAL", use_custom_directory=True, custom_directory=ext_dir)
    bpy.ops.extensions.repo_refresh_all()
    bpy.ops.preferences.addon_enable(module="bl_ext.owm.io_scene_owm")
    return "bl_ext.owm.io_scene_owm"


mod = enable_addon()
bpy.ops.wm.read_homefile(use_empty=True)
print("importing", model)
bpy.ops.import_mesh.overtools2_model(directory=os.path.dirname(model) + os.sep, files=[{"name": os.path.basename(model)}])

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
print("imported meshes:", len(meshes), [m.name for m in meshes][:6])
import mathutils  # noqa: E402
lo = mathutils.Vector((1e9, 1e9, 1e9))
hi = mathutils.Vector((-1e9, -1e9, -1e9))
for o in meshes:
    for c in o.bound_box:
        w = o.matrix_world @ mathutils.Vector(c)
        lo = mathutils.Vector((min(lo.x, w.x), min(lo.y, w.y), min(lo.z, w.z)))
        hi = mathutils.Vector((max(hi.x, w.x), max(hi.y, w.y), max(hi.z, w.z)))
centre = (lo + hi) / 2
size = hi - lo
print("bbox lo", tuple(lo), "hi", tuple(hi), "size", tuple(size))
radius = 2.0 * max(size)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE_NEXT"
scene.render.resolution_x, scene.render.resolution_y = res
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = False
world = bpy.data.worlds.new("W") if scene.world is None else scene.world
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.35, 0.37, 0.4, 1.0)
    bg.inputs[1].default_value = 1.0
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(50), 0, math.radians(30))
scene.collection.objects.link(sun)
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
cam.data.lens = 50
scene.collection.objects.link(cam)
scene.camera = cam
info = {"model": model, "bbox_lo": list(lo), "bbox_hi": list(hi), "size": list(size), "views": []}
for i in range(n_views):
    a = 2 * math.pi * i / n_views
    pos = mathutils.Vector((centre.x + radius * math.sin(a), centre.y - radius * math.cos(a), centre.z + 0.15 * size.z))
    cam.location = pos
    d = centre - pos
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(out_dir, "view_%02d.png" % i)
    bpy.ops.render.render(write_still=True)
    info["views"].append({"file": "view_%02d.png" % i, "azimuth_deg": math.degrees(a)})
    print("rendered", scene.render.filepath)
with open(os.path.join(out_dir, "info.json"), "w") as f:
    json.dump(info, f, indent=1)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "turntable.blend"))
print("TURNTABLE DONE")
