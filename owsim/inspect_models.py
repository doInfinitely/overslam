"""List the models of a map export with their bounding boxes and instance counts,
to find scale references (bus, doors, floors) and to sanity-check the units.

    python inspect_models.py <map.owmap> [--grep bus] [--top 40]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import owm  # noqa: E402
from scene import resolve_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("--grep", default=None)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--sort", default="extent", choices=["extent", "count", "tris"])
    args = ap.parse_args()
    md = owm.read_owmap(args.map)
    ent = {}
    rows = []
    seen = {}
    for obj in md["objects"]:
        n = sum(len(e["records"]) for e in obj["entities"])
        seen.setdefault(obj["model"], [0, "object"])[0] += n
    for d in md["details"]:
        seen.setdefault(d["model"], [0, "detail"])[0] += 1
    for path, (count, kind) in seen.items():
        mdl_path, _ = resolve_model(path, ent)
        if not mdl_path or not os.path.exists(mdl_path):
            continue
        m = owm.read_owmdl(mdl_path, want=("vertices",))
        if not m["meshes"]:
            continue
        V = np.concatenate([x["vertices"] for x in m["meshes"]])
        tris = sum(x["index_count"] for x in m["meshes"])
        lo, hi = V.min(0), V.max(0)
        names = sorted({x["name"] for x in m["meshes"]})
        rows.append({"model": os.path.basename(mdl_path), "name": m["name"], "kind": kind, "count": count,
                     "tris": tris, "extent": (hi - lo), "lo": lo, "hi": hi, "meshes": len(m["meshes"]),
                     "mesh_names": names[:4], "bones": len(m["bones"]), "src": os.path.basename(path)})
    if args.grep:
        g = args.grep.lower()
        rows = [r for r in rows if g in (r["name"] or "").lower() or g in " ".join(r["mesh_names"]).lower() or g in r["model"].lower()]
    key = {"extent": lambda r: -float(np.prod(np.maximum(r["extent"], 1e-3))),
           "count": lambda r: -r["count"], "tris": lambda r: -r["tris"]}[args.sort]
    rows.sort(key=key)
    print("%d models; showing %d" % (len(rows), min(args.top, len(rows))))
    for r in rows[:args.top]:
        e = r["extent"]
        print("%-22s name=%-28s %-6s n=%-4d tris=%-7d bones=%-3d extent=(%.2f %.2f %.2f)  lo=(%.1f %.1f %.1f) meshes=%d %s" % (
            r["model"], (r["name"] or "")[:28], r["kind"], r["count"], r["tris"], r["bones"], e[0], e[1], e[2],
            r["lo"][0], r["lo"][1], r["lo"][2], r["meshes"], " ".join(r["mesh_names"])[:60]))


if __name__ == "__main__":
    main()
