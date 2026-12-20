"""Readers for the OWM family of files that DataTool writes (OWMDL, OWMAP,
OWMAT, OWENTITY), implemented on numpy.

The layouts follow the overtools formats (io_scene_owm is the reference
reader).  All numbers are little-endian.  Strings are length-prefixed: one
byte, or two if the first is > 128, length = (b1 % 128) + b2 * 128.

Coordinate conventions (from OWLib's OverwatchModel.cs and the Blender add-on):
OWMDL vertices/normals are written as (X, -Z, Y) of the game frame, so the model
files are Z-UP (Blender's frame).  OWMAP records (position, scale, quaternion
xyzw) are the raw game-frame transforms, game frame = right-handed Y-up.  To
place a model: v_game = (x_f, z_f, -y_f), then world = T(pos) R(q) S(scale) v_game.
Nothing here converts axes; see scene.py.
"""
import os
import struct
import numpy as np


class Reader:
    __slots__ = ("buf", "pos", "root")

    def __init__(self, buf, root=""):
        self.buf = buf
        self.pos = 0
        self.root = root

    def u(self, fmt):
        s = struct.Struct("<" + fmt)
        v = s.unpack_from(self.buf, self.pos)
        self.pos += s.size
        return v

    def one(self, fmt):
        return self.u(fmt)[0]

    def string(self, abspath=False):
        b1 = self.buf[self.pos]
        self.pos += 1
        b2 = 0
        if b1 > 128:
            b2 = self.buf[self.pos]
            self.pos += 1
        n = (b1 % 128) + b2 * 128
        if n == 0:
            return ""
        s = self.buf[self.pos:self.pos + n].decode("utf8")
        self.pos += n
        if s == "null":
            return None
        if abspath and ("\\" in s or "/" in s) and not os.path.isabs(s):
            s = os.path.normpath(os.path.join(self.root, s.replace("\\", "/")))
        return s

    def array(self, dtype, count, cols):
        dt = np.dtype(dtype)
        n = count * cols
        a = np.frombuffer(self.buf, dtype=dt, count=n, offset=self.pos)
        self.pos += n * dt.itemsize
        return a.reshape(count, cols) if cols > 1 else a

    def skip(self, n):
        self.pos += n


def _open(path, ext):
    if not path.lower().endswith(ext):
        raise ValueError("expected %s: %s" % (ext, path))
    with open(path, "rb") as f:
        buf = f.read()
    return Reader(buf, os.path.dirname(os.path.abspath(path)))


# --------------------------------------------------------------------------- OWMDL
def read_owmdl(path, want=("vertices", "normals", "uvs", "indices")):
    """Return dict(header=..., bones=[...], meshes=[...], empties=[...]).

    Each mesh: name, material_key (uint64 as int), vertex_count, index_count,
    vertices (N,3) f32, normals (N,3), tangents (N,4), uvs [ (N,2) ... ],
    bone_indices (N,b) i16 / bone_weights (N,b) f32 when skinned,
    color1/color2 (N,4), indices (M,3) u32.
    Arrays not listed in `want` are skipped (positions still advance).
    """
    r = _open(path, ".owmdl")
    major, minor = r.u("HH")
    if major < 2:
        raise ValueError("OWMDL %d.%d too old (OW1 era): %s" % (major, minor, path))
    material = r.string(True)
    name = r.string()
    guid, bone_count, mesh_count, empty_count = r.u("IHII")
    out = {"path": path, "major": major, "minor": minor, "material": material,
           "name": name, "guid": guid, "bones": [], "meshes": [], "empties": []}
    for _ in range(bone_count):
        bname = r.string()
        parent = r.one("h")
        pos = r.u("fff")
        scale = r.u("fff")
        rot = r.u("fff")
        out["bones"].append({"name": bname, "parent": parent, "pos": pos,
                             "scale": scale, "rot": rot})
    for _ in range(mesh_count):
        mname = r.string()
        material_key, uv_count, vc, ic, bone_data_count = r.u("QBIIb")
        m = {"name": mname, "material_key": material_key, "uv_count": uv_count,
             "vertex_count": vc, "index_count": ic, "bone_data_count": bone_data_count}
        m["vertices"] = r.array("<f4", vc, 3)
        a = r.array("<f4", vc, 3)
        if "normals" in want:
            m["normals"] = a
        a = r.array("<f4", vc, 4)
        if "tangents" in want:
            m["tangents"] = a
        uvs = []
        for _k in range(uv_count):
            uvs.append(r.array("<f4", vc, 2))
        if "uvs" in want:
            m["uvs"] = uvs
        if bone_data_count > 0:
            bi = r.array("<i2", vc, bone_data_count)
            bw = r.array("<f4", vc, bone_data_count)
            if "bones" in want:
                m["bone_indices"] = bi
                m["bone_weights"] = bw
        c1 = r.array("<f4", vc, 4)
        c2 = r.array("<f4", vc, 4)
        if "colors" in want:
            m["color1"] = c1
            m["color2"] = c2
        m["indices"] = r.array("<u4", ic, 3)
        out["meshes"].append(m)
    for _ in range(empty_count):
        ename = r.string()
        hardpoint = r.string()
        pos = r.u("fff")
        rot = r.u("ffff")
        out["empties"].append({"name": ename, "hardpoint": hardpoint, "pos": pos, "rot": rot})
    return out


# --------------------------------------------------------------------------- OWMAP
def _records(r, n):
    """n records of (pos fff, scale fff, rot xyzw ffff) -> (n,10) float32"""
    return r.array("<f4", n, 10).copy()


def read_owmap(path):
    """Return dict with objects, details, lights, sounds.

    objects: list of {model: path, entities: [{material: path, records: (n,10)}]}
    details: list of {model, material, record (10,)}
    records are [px py pz sx sy sz qx qy qz qw].
    """
    r = _open(path, ".owmap")
    major, minor = r.u("HH")
    if major < 2:
        raise ValueError("OWMAP %d.%d too old: %s" % (major, minor, path))
    name = r.string()
    object_count, detail_count, light_count = r.u("III")
    out = {"path": path, "major": major, "minor": minor, "name": name,
           "objects": [], "details": [], "lights": [], "sounds": []}
    for _ in range(object_count):
        model = r.string(True)
        entity_count = r.one("I")
        ents = []
        for _e in range(entity_count):
            material = r.string(True)
            record_count = r.one("I")
            ents.append({"material": material, "records": _records(r, record_count)})
        out["objects"].append({"model": model, "entities": ents})
    for _ in range(detail_count):
        model = r.string(True)
        material = r.string(True)
        rec = _records(r, 1)[0]
        out["details"].append({"model": model, "material": material, "record": rec})
    if (major, minor) == (2, 0):
        for _ in range(light_count):
            r.skip(struct.calcsize("<fff ffff I f fff") + struct.calcsize("<IIBBBBII fff ffff fff ffff fff ffff ffIHHII"))
    else:
        for _ in range(light_count):
            pos = r.u("fff")
            rot = r.u("ffff")
            typ = r.one("I")
            fov = r.one("f")
            color = r.u("fff")
            intensity = r.one("f")
            tex = r.u("QQ")
            out["lights"].append({"pos": pos, "rot": rot, "type": typ, "fov": fov,
                                  "color": color, "intensity": intensity, "textures": tex})
    try:
        sound_count = r.one("I")
        for _ in range(sound_count):
            pos = r.u("fff")
            fc = r.one("i")
            files = [r.string() for _k in range(fc)]
            out["sounds"].append({"pos": pos, "files": files})
    except struct.error:
        pass
    return out


# --------------------------------------------------------------------------- OWMAT
ALBEDO_KEYS = {
    2903569922: "albedo",
    3093211343: "grass_color",
    67369114: "glass_albedo",
    2959599704: "blend_albedo",
    682378068: "blend_albedo_2",
    1716930793: "decal_albedo",
    3989656707: "decal_albedo_alpha_emission",
    1239794147: "hair_albedo",
    3411049489: "eye_albedo",
}
NORMAL_KEYS = {378934698, 571210053, 1897827336, 2637552222, 229655782, 562391268, 2762290483}

# material GUIDs the Blender add-on treats as collision geometry (never rendered)
COLLISION_MATERIALS = {
    "0000000034A0", "000000002DD4", "000000002D77", "0000000034A2", "000000000796",
    "000000000005", "000000000794", "0000000048EF", "0000000034A3", "000000000797",
    "0000000007A2", "0000000007A0", "0000000007C0", "0000000007A1",
}


def read_owmat(path):
    """Material (type 0): {type:0, shader, textures:[{path,key}], static_inputs:{hash:bytes}}
    Model look (type 1): {type:1, materials:{key(uint64): material-dict-or-path}}"""
    r = _open(path, ".owmat")
    major, minor, typ = r.u("HHI")
    if major < 3:
        raise ValueError("OWMAT %d.%d too old: %s" % (major, minor, path))
    if typ == 0:
        texture_count, static_input_count, shader = r.u("QQI")
        textures = []
        for _ in range(texture_count):
            tpath = r.string(True)
            key = r.one("I")
            textures.append({"path": tpath, "key": key})
        statics = {}
        for _ in range(static_input_count):
            h, n = r.u("II")
            statics[h] = bytes(r.buf[r.pos:r.pos + n])
            r.skip(n)
        return {"path": path, "type": 0, "shader": shader, "textures": textures,
                "static_inputs": statics,
                "guid": os.path.splitext(os.path.basename(path))[0]}
    elif typ == 1:
        count = r.one("Q")
        mats = {}
        for _ in range(count):
            key = r.one("Q")
            mfile = r.string()
            # the relative material path is written relative to the look FILE itself
            # (treated as a directory), e.g. "..\..\Materials\x.owmat" from
            # Models/<guid>.00C/ModelLooks/<look>.owmat -> Models/<guid>.00C/Materials/x.owmat
            mats[key] = os.path.normpath(os.path.join(path, mfile.replace("\\", "/")))
        return {"path": path, "type": 1, "materials": mats}
    raise ValueError("unknown OWMAT type %d" % typ)


def albedo_of(material):
    """Pick the best base-colour texture path of a material dict, or None."""
    best = None
    for t in material["textures"]:
        k = t["key"]
        if k == 2903569922:
            return t["path"]
        if k in ALBEDO_KEYS and best is None:
            best = t["path"]
    return best


# --------------------------------------------------------------------------- OWENTITY
def read_owentity(path):
    r = _open(path, ".owentity")
    magic = r.string()
    major, minor = r.u("HH")
    guid = r.string()
    model_guid = r.string()
    effect_guid = r.string()
    idx, model_index, effect_index, child_count = r.u("IIIi")
    children = []
    for _ in range(child_count):
        cfile = r.string(True)
        hardpoint, var, hp_index, var_index = r.u("QQII")
        attachment = r.string()
        children.append({"file": cfile, "hardpoint": hardpoint, "var": var,
                         "hp_index": hp_index, "var_index": var_index, "attachment": attachment})
    model_look = None
    relative_path = os.path.join("..", "..")
    if major >= 2 and minor >= 1:
        model_look = r.string()
        relative_path = r.string() or relative_path
    root = os.path.dirname(os.path.abspath(path))
    out = {"path": path, "magic": magic, "major": major, "minor": minor, "guid": guid,
           "model_guid": model_guid, "effect_guid": effect_guid, "children": children,
           "model": None, "model_look": None}
    if model_guid:
        # DataTool keeps the original extension on the directory, drops it on the file:
        # Models/<guid>.00C/<guid>.owmdl
        mg = model_guid.replace(".00C", "")
        out["model"] = os.path.normpath(os.path.join(root, relative_path, "Models", model_guid, mg + ".owmdl"))
        if model_look:
            ml = model_look.replace(".01A", "")
            out["model_look"] = os.path.normpath(os.path.join(os.path.dirname(out["model"]), "ModelLooks", ml + ".owmat"))
    for c in children:
        if c["file"]:
            cf = os.path.basename(c["file"])
            c["entity"] = os.path.normpath(os.path.join(root, "..", "..", "Entities", cf, cf + ".owentity"))
    return out


def record_matrix(rec):
    """4x4 world matrix of an OWMAP record [px py pz sx sy sz qx qy qz qw]:
    M = T(p) R(q) S(s)."""
    px, py, pz, sx, sy, sz, qx, qy, qz, qw = [float(v) for v in rec]
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n == 0:
        qw, n = 1.0, 1.0
    s = 2.0 / n
    xx, yy, zz = qx * qx * s, qy * qy * s, qz * qz * s
    xy, xz, yz = qx * qy * s, qx * qz * s, qy * qz * s
    wx, wy, wz = qw * qx * s, qw * qy * s, qw * qz * s
    R = np.array([[1 - (yy + zz), xy - wz, xz + wy],
                  [xy + wz, 1 - (xx + zz), yz - wx],
                  [xz - wy, yz + wx, 1 - (xx + yy)]], dtype=np.float64)
    M = np.eye(4)
    M[:3, :3] = R * np.array([sx, sy, sz])[None, :]
    M[:3, 3] = [px, py, pz]
    return M
