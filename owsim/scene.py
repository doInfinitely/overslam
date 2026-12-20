"""Build one merged, textured scene out of a DataTool map export.

    python scene.py <map.owmap or map dir> <out dir> [--no-details] [--max-tex 1024]

Writes
  <out>/<name>.npz      compact scene: vertices, normals, uv, faces, face_material,
                        face_object, material table (albedo texture paths, alpha flags),
                        object table (model guid, record)
  <out>/<name>.glb      trimesh scene, one node per material with its albedo texture
  <out>/<name>.obj/.mtl plain OBJ + MTL (same grouping)
  <out>/<name>_scene.json  the tables as JSON (material paths, instances, stats)

World frame of the output = the game's frame as the OWMAP records use it: right-handed,
**Y up**, metres.  OWMDL vertex data is Z-up (DataTool writes (X, -Z, Y)); it is converted
back to the game frame (x, z, -y) before the record transform is applied.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import owm  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class ModelCache:
    def __init__(self):
        self.models = {}
        self.missing = set()

    def get(self, path):
        if path in self.models:
            return self.models[path]
        if not os.path.exists(path):
            self.missing.add(path)
            self.models[path] = None
            return None
        try:
            m = owm.read_owmdl(path, want=("vertices", "normals", "uvs", "indices"))
        except Exception as e:  # noqa
            log("model read failed", path, e)
            m = None
        self.models[path] = m
        return m


class LookCache:
    """model look (.owmat type 1) -> {material_key: material dict}"""

    def __init__(self):
        self.looks = {}
        self.materials = {}

    def material(self, path):
        if path in self.materials:
            return self.materials[path]
        m = None
        if path and os.path.exists(path):
            try:
                m = owm.read_owmat(path)
            except Exception as e:  # noqa
                log("material read failed", path, e)
        self.materials[path] = m
        return m

    def get(self, path):
        if path in self.looks:
            return self.looks[path]
        res = {}
        if path and os.path.exists(path):
            try:
                lk = owm.read_owmat(path)
            except Exception as e:  # noqa
                log("look read failed", path, e)
                lk = None
            if lk and lk["type"] == 1:
                for key, mpath in lk["materials"].items():
                    res[key] = self.material(mpath)
            elif lk and lk["type"] == 0:
                res[None] = lk
        self.looks[path] = res
        return res


def resolve_model(path, entity_cache):
    """OWMAP object 'model' may be .owmdl or .owentity.  Return (owmdl path, look path or None)."""
    if path is None:
        return None, None
    if path.lower().endswith(".owentity"):
        if path in entity_cache:
            return entity_cache[path]
        res = (None, None)
        if os.path.exists(path):
            try:
                e = owm.read_owentity(path)
                res = (e["model"], e["model_look"])
            except Exception as ex:  # noqa
                log("entity read failed", path, ex)
        entity_cache[path] = res
        return res
    return path, None


class Builder:
    def __init__(self, drop_collision=True):
        self.models = ModelCache()
        self.looks = LookCache()
        self.entities = {}
        self.drop_collision = drop_collision
        # material table
        self.mat_index = {}      # key: (albedo path or material guid) -> id
        self.mat_table = []      # list of dict(albedo, guid, shader, alpha)
        # geometry chunks
        self.V, self.N, self.UV, self.F, self.FM, self.FO = [], [], [], [], [], []
        self.nv = 0
        self.objects = []        # per instance: dict(model, look, record)
        self.stats = {"instances": 0, "meshes": 0, "skipped_collision": 0,
                      "skipped_missing_model": 0, "tris": 0}

    def material_id(self, mat, fallback_key):
        if mat is None:
            key = ("none", fallback_key)
            entry = {"albedo": None, "guid": None, "shader": None, "alpha": False}
        else:
            alb = owm.albedo_of(mat)
            key = ("alb", alb) if alb else ("guid", mat["guid"])
            entry = {"albedo": alb, "guid": mat["guid"], "shader": mat["shader"], "alpha": False}
        if key not in self.mat_index:
            self.mat_index[key] = len(self.mat_table)
            self.mat_table.append(entry)
        return self.mat_index[key]

    def add_instance(self, model_path, look_path, record, origin):
        mdl_path, ent_look = resolve_model(model_path, self.entities)
        if ent_look and not look_path:
            look_path = ent_look
        mdl = self.models.get(mdl_path) if mdl_path else None
        if mdl is None:
            self.stats["skipped_missing_model"] += 1
            return
        look = self.looks.get(look_path) if look_path else {}
        if not look and mdl["material"]:
            look = self.looks.get(mdl["material"])
        M = owm.record_matrix(record)
        R = M[:3, :3]
        # normal matrix = inverse transpose of the linear part
        try:
            NM = np.linalg.inv(R).T
        except np.linalg.LinAlgError:
            NM = R
        det = np.linalg.det(R)
        obj_id = len(self.objects)
        self.objects.append({"model": os.path.basename(mdl_path), "look": os.path.basename(look_path) if look_path else None,
                             "record": [float(x) for x in record], "origin": origin})
        added = False
        for mesh in mdl["meshes"]:
            mat = look.get(mesh["material_key"]) if look else None
            if mat is None and look and None in look:
                mat = look[None]
            if self.drop_collision and mat is not None and mat["guid"] in owm.COLLISION_MATERIALS:
                self.stats["skipped_collision"] += 1
                continue
            if mesh["vertex_count"] == 0 or mesh["index_count"] == 0:
                continue
            mid = self.material_id(mat, mesh["material_key"])
            # OWMDL vertices are written by DataTool as (X, -Z, Y) of the game frame, i.e. the
            # files are Z-up (Blender's frame); the OWMAP records are raw game-frame (Y-up)
            # transforms.  Undo the file relabel first: game = (x_f, z_f, -y_f).
            vf = mesh["vertices"].astype(np.float64)
            nf = mesh["normals"].astype(np.float64)
            vg = np.column_stack([vf[:, 0], vf[:, 2], -vf[:, 1]])
            ng = np.column_stack([nf[:, 0], nf[:, 2], -nf[:, 1]])
            v = vg @ R.T + M[:3, 3]
            n = ng @ NM.T
            ln = np.linalg.norm(n, axis=1)
            ln[ln == 0] = 1
            n /= ln[:, None]
            uv = mesh["uvs"][0] if mesh["uv_count"] > 0 else np.zeros((mesh["vertex_count"], 2), np.float32)
            f = mesh["indices"].astype(np.int64)
            if det < 0:  # mirrored instance: flip winding to keep faces front-facing
                f = f[:, [0, 2, 1]]
            f = f + self.nv
            self.V.append(v.astype(np.float32))
            self.N.append(n.astype(np.float32))
            self.UV.append(uv.astype(np.float32))
            self.F.append(f.astype(np.uint32))
            self.FM.append(np.full(len(f), mid, np.int32))
            self.FO.append(np.full(len(f), obj_id, np.int32))
            self.nv += mesh["vertex_count"]
            self.stats["meshes"] += 1
            self.stats["tris"] += len(f)
            added = True
        if added:
            self.stats["instances"] += 1

    def build(self, mapdata, with_details=True):
        nobj = len(mapdata["objects"])
        for i, obj in enumerate(mapdata["objects"]):
            if i % 200 == 0:
                log("objects %d/%d  tris so far %d" % (i, nobj, self.stats["tris"]))
            for ent in obj["entities"]:
                for rec in ent["records"]:
                    self.add_instance(obj["model"], ent["material"], rec, "object")
        if with_details:
            for i, d in enumerate(mapdata["details"]):
                if i % 2000 == 0:
                    log("details %d/%d  tris so far %d" % (i, len(mapdata["details"]), self.stats["tris"]))
                self.add_instance(d["model"], d["material"], d["record"], "detail")

    def arrays(self):
        V = np.concatenate(self.V) if self.V else np.zeros((0, 3), np.float32)
        N = np.concatenate(self.N) if self.N else np.zeros((0, 3), np.float32)
        UV = np.concatenate(self.UV) if self.UV else np.zeros((0, 2), np.float32)
        F = np.concatenate(self.F) if self.F else np.zeros((0, 3), np.uint32)
        FM = np.concatenate(self.FM) if self.FM else np.zeros((0,), np.int32)
        FO = np.concatenate(self.FO) if self.FO else np.zeros((0,), np.int32)
        return V, N, UV, F, FM, FO


def mark_alpha_materials(mat_table, max_check=100000):
    """Flag materials whose albedo PNG has a non-trivial alpha channel (alpha test at render)."""
    from PIL import Image
    for m in mat_table:
        p = m["albedo"]
        if not p or not os.path.exists(p):
            continue
        try:
            im = Image.open(p)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                a = np.asarray(im.convert("RGBA"))[..., 3]
                step = max(1, a.size // max_check)
                flat = a.ravel()[::step]
                m["alpha"] = bool((flat < 128).mean() > 0.002)
            m["size"] = list(im.size)
        except Exception as e:  # noqa
            log("alpha check failed", p, e)


def export_glb_obj(out_base, V, N, UV, F, FM, mat_table, max_tex=1024, write_obj=True):
    import trimesh
    from PIL import Image
    scene = trimesh.Scene()
    obj_lines = ["# owsim merged map", "mtllib %s.mtl" % os.path.basename(out_base)]
    mtl_lines = []
    texdir = out_base + "_textures"
    os.makedirs(texdir, exist_ok=True)
    order = np.argsort(FM, kind="stable")
    FMs = FM[order]
    bounds = np.searchsorted(FMs, np.arange(len(mat_table) + 1))
    v_off = 0
    for mid in range(len(mat_table)):
        sel = order[bounds[mid]:bounds[mid + 1]]
        if len(sel) == 0:
            continue
        faces = F[sel].astype(np.int64)
        used, inv = np.unique(faces.ravel(), return_inverse=True)
        f2 = inv.reshape(-1, 3)
        v2, n2, uv2 = V[used], N[used], UV[used]
        m = mat_table[mid]
        img = None
        texname = None
        if m["albedo"] and os.path.exists(m["albedo"]):
            try:
                img = Image.open(m["albedo"]).convert("RGBA")
                if max(img.size) > max_tex:
                    s = max_tex / max(img.size)
                    img = img.resize((max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s))), Image.LANCZOS)
                texname = "m%04d.png" % mid
                img.save(os.path.join(texdir, texname))
            except Exception as e:  # noqa
                log("texture load failed", m["albedo"], e)
                img = None
        # glTF UVs have origin bottom-left; OWM/DirectX UVs top-left -> flip V
        uv_gl = np.column_stack([uv2[:, 0], 1.0 - uv2[:, 1]])
        if img is not None:
            mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=1.0,
                                                      alphaMode="MASK" if m["alpha"] else "OPAQUE", alphaCutoff=0.5)
            visual = trimesh.visual.TextureVisuals(uv=uv_gl, material=mat)
        else:
            mat = trimesh.visual.material.PBRMaterial(baseColorFactor=[180, 180, 180, 255], metallicFactor=0.0, roughnessFactor=1.0)
            visual = trimesh.visual.TextureVisuals(uv=uv_gl, material=mat)
        tm = trimesh.Trimesh(vertices=v2, faces=f2, vertex_normals=n2, visual=visual, process=False)
        scene.add_geometry(tm, node_name="mat%04d" % mid, geom_name="mat%04d" % mid)
        if write_obj:
            mname = "mat%04d" % mid
            mtl_lines.append("newmtl %s" % mname)
            mtl_lines.append("Kd 0.8 0.8 0.8")
            if texname:
                mtl_lines.append("map_Kd %s" % os.path.join(os.path.basename(texdir), texname).replace("\\", "/"))
            obj_lines.append("g %s" % mname)
            obj_lines.append("usemtl %s" % mname)
            obj_lines.extend("v %.5f %.5f %.5f" % tuple(p) for p in v2)
            obj_lines.extend("vt %.5f %.5f" % tuple(p) for p in uv_gl)
            obj_lines.extend("vn %.4f %.4f %.4f" % tuple(p) for p in n2)
            f1 = f2 + 1 + v_off
            obj_lines.extend("f %d/%d/%d %d/%d/%d %d/%d/%d" % (a, a, a, b, b, b, c, c, c) for a, b, c in f1)
            v_off += len(v2)
    log("writing glb")
    scene.export(out_base + ".glb")
    if write_obj:
        log("writing obj")
        with open(out_base + ".obj", "w") as f:
            f.write("\n".join(obj_lines) + "\n")
        with open(out_base + ".mtl", "w") as f:
            f.write("\n".join(mtl_lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("out")
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-details", action="store_true")
    ap.add_argument("--keep-collision", action="store_true")
    ap.add_argument("--max-tex", type=int, default=1024)
    ap.add_argument("--no-obj", action="store_true")
    ap.add_argument("--no-glb", action="store_true")
    args = ap.parse_args()
    mp = args.map
    if os.path.isdir(mp):
        cands = [f for f in os.listdir(mp) if f.lower().endswith(".owmap")]
        if not cands:
            sys.exit("no .owmap in " + mp)
        mp = os.path.join(mp, cands[0])
    name = args.name or os.path.splitext(os.path.basename(mp))[0].replace(" ", "_").replace("'", "")
    os.makedirs(args.out, exist_ok=True)
    out_base = os.path.join(args.out, name)
    log("reading", mp)
    md = owm.read_owmap(mp)
    log("owmap %d.%d name=%r objects=%d details=%d lights=%d sounds=%d" % (
        md["major"], md["minor"], md["name"], len(md["objects"]), len(md["details"]), len(md["lights"]), len(md["sounds"])))
    b = Builder(drop_collision=not args.keep_collision)
    b.build(md, with_details=not args.no_details)
    V, N, UV, F, FM, FO = b.arrays()
    log("merged: %d verts, %d tris, %d materials, %d instances; stats %s" % (len(V), len(F), len(b.mat_table), len(b.objects), b.stats))
    if b.models.missing:
        log("missing model files: %d (first: %s)" % (len(b.models.missing), sorted(b.models.missing)[:3]))
    log("checking alpha channels")
    mark_alpha_materials(b.mat_table)
    lo, hi = V.min(0), V.max(0)
    log("bounds min %s max %s extent %s" % (lo, hi, hi - lo))
    np.savez_compressed(out_base + ".npz", vertices=V, normals=N, uv=UV, faces=F,
                        face_material=FM, face_object=FO,
                        material_albedo=np.array([m["albedo"] or "" for m in b.mat_table]),
                        material_alpha=np.array([m["alpha"] for m in b.mat_table]),
                        material_guid=np.array([m["guid"] or "" for m in b.mat_table]))
    with open(out_base + "_scene.json", "w") as f:
        json.dump({"map": mp, "name": md["name"], "frame": "right-handed, Y up, metres (export units)",
                   "bounds_min": lo.tolist(), "bounds_max": hi.tolist(), "stats": b.stats,
                   "materials": b.mat_table, "objects": b.objects,
                   "lights": md["lights"][:0], "n_lights": len(md["lights"])}, f, indent=1)
    if not args.no_glb:
        export_glb_obj(out_base, V, N, UV, F, FM, b.mat_table, max_tex=args.max_tex, write_obj=not args.no_obj)
    log("done ->", out_base + ".{npz,glb,obj,mtl,_scene.json}")


if __name__ == "__main__":
    main()
