# owsim — King's Row extraction, mesh and walk simulator

Running report. Everything on disk lives under `D:\ow_assets` (WSL: `/mnt/d/ow_assets`);
code lives in `/home/remy/overslam/owsim/`.

## Environment found (2026-12-20)

- Overwatch 2 install: `C:\Program Files (x86)\Overwatch` (data dir 83 GB).
  Build from `.build.info`: **2.26.0.1.156318** (branch `us`, `pro` product).
- DataTool: overtools/OWLib release **v2.26.0.0+1154** (2026-12-14, "Supports Overwatch 2.26.0.0.155905").
  The installed build is one patch newer (…0.1.156318); the tool reads it fine (CASC handler
  reports the build and lists maps).  Unzipped to `D:\ow_assets\tools\DataTool`.
- DataTool is a .NET 10 app (`DataTool.runtimeconfig.json` wants Microsoft.NETCore.App 10.0.15).
  The machine only had .NET 2.1/3.1/5.0, so the official x64 runtime zip
  (`dotnet-runtime-10.0.16-win-x64.zip`, SHA-512 verified against Microsoft's releases.json)
  was unpacked **per-user, no installer** into `D:\ow_assets\tools\dotnet10` and DataTool is
  launched as `D:\ow_assets\tools\dotnet10\dotnet.exe DataTool.dll ...`.
- The game was running during the whole job.  It holds every CASC `data.NNN` (90 files, 82 GB)
  and the 16 `.idx` files open with a sharing mode that denies .NET's `FileShare.Read` open, so
  DataTool fails with "The process cannot access the file ...".  Hardlinks do not help (same
  file object).  Workaround: a **shadow install** at `C:\Users\diooc\ow_shadow` — every file of
  the install mirrored (small files copied, big files copied from WSL whose drvfs opens with
  share-all).  WSL `cp` reads the locked files fine.  Scripts: `D:\ow_assets\tools\make_shadow.ps1`
  (hardlink/copy mirror), `D:\ow_assets\tools\check_locks.ps1` (which files are locked),
  `D:\ow_assets\tools\copy_data.sh` (copies the 90 locked data files, ~13 s/GB, ~20 min).
  The shadow costs 82 GB on C: (534 GB free there).  Delete `C:\Users\diooc\ow_shadow` when done
  with extraction; re-create it (re-run the three scripts) after a game patch.
- Wrapper: `D:\ow_assets\tools\dt.cmd <mode> [args]` = DataTool against the shadow dir.
  Call from WSL as `cd /mnt/d/ow_assets/tools && cmd.exe /c "D:\ow_assets\tools\dt.cmd list-maps"`.
  (Passing a quoted path with spaces straight through `cmd.exe /c` from WSL mangles the quotes;
  the wrapper avoids that.)
- GPU: NVIDIA TITAN RTX (24 GB).  Headless GL in WSL works: moderngl + EGL gives
  "D3D12 (NVIDIA TITAN RTX), OpenGL 3.3 core, Mesa 21.2.6".  Blender on Windows is 2.93 only
  (too old for the io_scene_owm add-on which needs 4.2+).
- Python: WSL venv `/home/remy/overslam/.venv` (3.8; cv2 4.13, numpy, scipy, torch; added
  trimesh 4.12.2, moderngl, pillow).  Windows `py.exe -3.12` has numpy/cv2/scipy/torch/PyOpenGL.

## Stage A — extraction

(in progress)

## File formats (what the readers in `owm.py` implement)

Taken from the io_scene_owm reference reader (GPL; our implementation is a fresh numpy one that
only shares the field layout).  Little-endian.  Strings: 1 length byte (2 if the first > 128,
len = b1 % 128 + b2 * 128), UTF-8, "null" means none.  Paths are relative to the file's dir.

- **OWMDL** (`Models/<guid>/<guid>.owmdl`, version 2.0): header `HH` major/minor, str material
  (the model's default look), str name, `IHII` guid, boneCount, meshCount, emptyCount.
  Bones: str name, `h` parent, `fff` pos, `fff` scale, `fff` rot (Euler).  Meshes: str name,
  `QBIIb` materialKey (uint64), uvCount, vertexCount, indexCount, boneDataCount; then arrays
  vertices `fff`, normals `fff`, tangents `ffff`, uvCount × uv `ff`, (if boneDataCount>0:
  boneIndices `h`×b, boneWeights `f`×b), color1 `ffff`, color2 `ffff`, indices `III`.
  Empties (hardpoints): str name, str hardpoint, `fff` pos, `ffff` rot.
  LOD: DataTool writes only the finest LOD unless `--all-lods` is given, so no LOD filtering
  is needed downstream (there is no LOD flag in the OWMDL itself).
- **OWMAP** (`<map>.owmap`, 2.1): `HH` version, str name, `III` objectCount, detailCount,
  lightCount.  Objects: str model (an .owmdl or .owentity path), `I` entityCount; per entity:
  str material look (.owmat type 1), `I` recordCount, records `fff pos, fff scale, ffff quat xyzw`.
  Details: str model, str look, one record.  Lights (2.1): `fff ffff I f fff f QQ`.  Sounds: `I`
  count, each `fff i` + strings.  World matrix of a record = T(pos)·R(quat)·S(scale).
- **OWMAT** (3.0): `HHI` version, type.  Type 0 material: `QQI` textureCount, staticInputCount,
  shader id; textures (str path, `I` key); static inputs (`II` hash, len, bytes).  Type 1 model
  look: `Q` count, then (`Q` materialKey, str material file).  The mesh's `materialKey` selects
  the material through the look.  Texture key 2903569922 is the albedo (others in
  `owm.ALBEDO_KEYS`); 378934698 normal.  14 material GUIDs are collision meshes
  (`owm.COLLISION_MATERIALS`, from the add-on) and are dropped from the render scene.
- **OWENTITY** (2.1): str magic, `HH` version, str guid, str modelGUID, str effectGUID,
  `IIIi` idx, modelIndex, effectIndex, childCount; children (str file, `QQII`, str attachment);
  then str modelLook, str relativePath.  Model = `<root>/<relativePath>/Models/<guid>/<guid>.owmdl`,
  look = `<model dir>/ModelLooks/<look>.owmat`.  Children (attachments) are NOT instanced by
  `scene.py` (they would need the hardpoint transforms); only the entity's base model is.

Axes: the exported data is right-handed, Y up; the add-on converts to Blender with
`axis_conversion(from_forward='-Z', from_up='Y')`, i.e. a pure 90° rotation about X, no mirror.

### A.1 The build problem and its fix

- The game patched **today** (2026-12-20 02:26) to build 2.26.0.1.156318.  DataTool v2.26.0.0+1154
  (latest release AND latest master/develop commit, CI run 2026-12-14) supports only
  2.26.0.0.155905: it stops with "Build version 156318 is not supported" (the per-build manifest
  decryption procedures are reverse-engineered by the overtools team after each patch).
- Fix: the **previous build's config is still in the CASC store**
  (`data/casc/config/c9/e3/c9e38bec79a5827d9b3df4870f94dfea`, build-name prometheus-2_26_0_0,
  dated 2026-12-13) and so are its blobs.  In the shadow install's `.build.info` the Build Key
  `5617b04ce78ffaadd1cc790d66c8ab0f` was replaced by `c9e38bec79a5827d9b3df4870f94dfea` and the
  Version `2.26.0.1.156318` by `2.26.0.0.155905` (original kept as `D:\ow_assets\tools\build.info.orig`).
  DataTool then reads build 155905 ("Using CMF procedure 155905"), fetching 3-4 small missing files
  from Blizzard's CDN (it logs them; `--online` is on by default).  **So every asset extracted here is
  from build 2.26.0.0.155905 (one patch, 7 days, behind the live game).**  Maps do not change
  between such patches in any way that matters for SLAM testing.
- After the next DataTool release the shadow can be re-pointed at the live build: restore
  `.build.info` from `build.info.orig`, re-copy the `.idx` files and any new `data.NNN`.

### A.2 Map list

`dt.cmd list-maps` -> `D:\ow_assets\maps\list-maps.txt` (1683 lines).  King's Row entries:
`King's Row:D4 (0000000000D4.002)` (the normal map, type OffenseDefenseMap, states ATTACK/DEFEND),
`King's Row (Winter):6B1`, `Menu/Kings Row (Winter) (2020):D77`, and `Underworld` (the Underworld
PvE map shares the description).  Extraction command (as a batch file because of the apostrophe):
`D:\ow_assets\tools\extract_kingsrow.cmd` =
`dotnet.exe DataTool.dll "C:\Users\diooc\ow_shadow" extract-maps "D:\ow_assets\maps" "King's Row"`,
log in `D:\ow_assets\maps\extract_kingsrow.log`.  Default flags: textures -> PNG, finest LOD only.

### A.3 What came out (King's Row, map id D4)

`D:\ow_assets\maps\Maps\King's Row\D4\` (and `King's Row (Winter)\6B1\`, matched by the
substring filter; ~3.3 GB for both):
- 42 `.owmap` variants = {Evening, Night, Overcast} × {Hybrid, Hybrid-<mode ids>, Skirmish,
  Deathmatch, Team Deathmatch, Bounty Hunter, Mirrorwatch, NERF or Nothin', 6v6Min1, Kingmaker,
  Persona Collab}; the geometry is the same, the lighting/sky and a few props differ.
  **`Night - Hybrid.owmap`** is the one used (the live game's King's Row is the night version).
  It holds 388 object groups (4331 placed instances) + 1210 detail instances, 395 lights, 160 sounds.
- `Models/` 516 model dirs (`<guid>.00C/<guid>.owmdl` + `Materials/*.owmat` + `ModelLooks/*.owmat`
  + `Textures/*.png`), 1.9 GB; `Entities/` 171 `.owentity`; `Effects/`, `Sound/` (339 ogg),
  `Textures/` (25 shared PNGs).  Totals: 516 owmdl, 1759 owmat, 4482 png, 171 owentity, 42 owmap.
- Textures are PNG (DataTool default; `--convert-textures-type dds|tif` would keep them raw);
  typical albedo 1024² or 2048², sRGB, alpha channel where the material is alpha-tested.
- Objective bounds: `D:\ow_assets\maps\objectives\MapObjectives\Areas.json` (all maps);
  King's Row Hybrid has one box, the capture point A, centre map (-19.0, 4.8, -34.0), extents
  6.1 × 5.5 × 5.8.  Command: `D:\ow_assets\tools\extract_kingsrow_objectives.cmd`.

## Stage B — the mesh

Code: `owm.py` (readers), `scene.py` (instancing + merge + export), `inspect_models.py`,
`floorplan.py`, `topdown.py`, `peek.py`.

Command (WSL venv):
```
cd /home/remy/overslam/owsim
.venv/bin/python scene.py "/mnt/d/ow_assets/maps/Maps/King's Row/D4/Night - Hybrid.owmap" /mnt/d/ow_assets/kingsrow --name kingsrow
```
(~25 s for the merge, a few minutes for the GLB/OBJ export; `--no-glb` for the npz only.)

Outputs in `D:\ow_assets\kingsrow\`:
- `kingsrow.npz` — vertices (4.87 M, float32 ×3), normals, uv (uv set 0), faces (3.72 M, uint32 ×3),
  face_material (int32), face_object (int32 instance id), material_albedo (PNG path per material),
  material_alpha (bool, alpha-tested), material_guid.  890 materials, 4792 instances (7086 mesh
  pieces).  1190 collision meshes (the 14 collision material GUIDs) and 156 effect-only entities
  (no model) are dropped.  Entity *children* (attachments) are not instanced.
- `kingsrow_scene.json` — the material table, the instance table (model guid, look, record, origin
  object/detail), bounds and stats.
- `kingsrow.glb` and `kingsrow.obj/.mtl` + `kingsrow_textures/mNNNN.png` (albedo ≤1024², one
  group per material; V flipped for glTF/OBJ).
- `kingsrow_tex512.npy` — the renderer's cached 512² RGBA texture array (890 layers).
- floor plans / aerials: `floorplan_ground.png` (city, 0.1 m/px, 1 m grid),
  `floorplan_street.png` (main street, 0.05 m/px), `top_city_aerial.png` / `top_ground_aerial.png`
  (GPU orthographic textured aerials with grid), `top_pointA_aerial.png` (point A at 0.05 m/px).

### Coordinate convention and scale

- **Export frame (OWMAP/OWMDL, and the npz/GLB/OBJ as written): right-handed, Y up, metres.**
  The Blender add-on maps it to Blender with `axis_conversion(from_forward='-Z', from_up='Y')`
  (a pure +90° rotation about X), so Blender (x, y, z) = (x, -z, y)_export.
- **Pose frame used by the simulator (the SLAM's convention): x east, y up, z north; yaw =
  right turn, positive, from north; pitch up positive.**  Relation: x_pose = x_map, y_pose =
  y_map, **z_pose = -z_map** (north = the export's "forward" -Z).  Heading at yaw ψ is
  (sin ψ, 0, cos ψ) in the pose frame.  All plan/aerial images are drawn in the pose frame
  (x to the right, z up the image).
- **Scale: 1 export unit = 1 metre (factor 1.000).**  Verified three ways:
  1. Mei's body model (`Heroes/Mei/.../Models/00000000DA8D.00C`, 355 bones) is 1.69 units tall
     (feet at 0, Z-up rest pose) — Mei's canonical height is 1.68 m.
  2. The capture-point box in `Areas.json` is 6.1 × 5.8 units in plan, 5.5 tall — the size of a
     control point; a street width of ~10–12 units for the main street; floor-to-ceiling of the
     payload arcade ≈ 8 units; curbs 0.15–0.3 units; the biggest facades 40–50 units tall.
  3. Remy's own odometry (`D:\maps\kr4`, 341 m walked at the game's 5.5 m/s) spans 85 m along the
     main street, the same length as the street in the mesh (z from −8 to +44 plus the square).
  I could not identify the red double-decker bus by name (models are GUIDs only; no 11 m red
  vehicle among the 7–15 m models in the Night-Hybrid layout), so the bus check is not done.
- Ground level: the main street floor is at y ≈ 0 … 1.8 (slopes up towards point A at y ≈ 1.7);
  the statue square ≈ 2.7; the station end ≈ 2.2.  Several roofs/canopies sit at 10–12 and 56.
- Winding: some floor meshes are wound clockwise / have downward normals in the export (e.g.
  the main road surface has vertex normals (0,-1,0)), so **render without back-face culling** and
  treat floors as |n_y| > 0.6 (the floor query does).  Mirrored instances (negative determinant)
  have their triangle order flipped in `scene.py`.
- Landmarks in the pose frame: point A (-19, 34); the Mondatta statue (-5, 20); the payload start
  just north of A in the arcade (-19, 40…60); the main street runs from about (-23, -10) north to
  (-21, 44), 10–12 m wide, with a colonnade along its east side (x ≈ -18…-15).

## Stage D — hero models

Command (batch file `D:\ow_assets\tools\extract_heroes7.cmd`, 9.6 min):
```
DataTool.dll "C:\Users\diooc\ow_shadow" extract-unlocks "D:\ow_assets\heroes" "Mei|skin=Overwatch" "Reinhardt|skin=Overwatch" "Mercy|skin=Overwatch" "Genji|skin=Overwatch" "Sombra|skin=Overwatch" "Roadhog|skin=Overwatch" "Soldier: 76|skin=Overwatch" --extract-refpose
```
`list-unlocks` (`D:\ow_assets\heroes\list-unlocks.txt`, 25k lines, all 60 heroes) shows every
hero's default skins are named **"Overwatch"** (the OW2 look) and **"Overwatch Classic"** (the OW1
look); the filter `skin=Overwatch` matched only the former.  Other skins: `"Mei|skin=*"`; all
heroes: `"*|skin=Overwatch"` (≈1.3 GB per hero — 60 heroes ≈ 80 GB, too much for D: now).

Output: `D:\ow_assets\heroes\Heroes\<Hero>\Skin\Overwatch\Overwatch\` (9.1 GB for the 7):
`Models/<guid>.00C/` (owmdl + `Materials/` + `ModelLooks/` + `Textures/` + `Animations/<group>/<n>/*.owanimclip`
+ `AnimationEffects/` + `<guid>.smd` = the reference pose skeleton as a Source SMD, from
`--extract-refpose`), `Entities/` (the hero entity graph: which models attach to which hardpoints,
weapons, etc.), `Effects/`, `GUI/` (portraits).  Mei: 66 owmdl, 723 owmat, 1176 png, 310 owanim,
291 owanimclip, 66 smd, 43 owentity, 1942 ogg (voice).  Her body is `Models/00000000DA8D.00C/00000000DA8D.owmdl`
(14 submeshes, 57 k tris, 355 bones, 153 animation clips under `Animations/16/32`, `20/4`, ...).

Skeleton/animation: the OWMDL carries the bind pose (bone name, parent, pos/scale/rot) and
per-vertex bone indices/weights (`bone_data_count` per mesh); `.owanimclip` is DataTool's own
clip format (the Blender add-on's `ImportAnimationOperator`, `import_mesh.overtools2_animmclip`,
reads it; `--convert-animations-type` can also give SEAnim), `.owanim` is the raw animation
container.  The documented way to pose and render is the Blender add-on: import the model
(`import_mesh.overtools2_model`), then import a clip onto its armature.  Hero models are in a
**Z-up rest frame** in the file (Mei: 1.59 wide × 0.72 deep × 1.69 tall, feet at 0), unlike the
Y-up map geometry; the add-on handles both.

Turntable proof: `D:\ow_assets\renders\hero_mei\view_00..07.png` (8 azimuths, EEVEE Next,
768×1024), `turntable.blend`, `info.json` (bbox), rendered headlessly by
```
blender.exe -b --python D:\ow_assets\tools\blender_turntable.py -- <model.owmdl> <out dir> 8
```
with Blender 4.2.23 portable (`D:\ow_assets\tools\blender\blender-4.2.23-windows-x64`) and the
io_scene_owm extension copied to `<blender>\4.2\extensions\system\io_scene_owm` (enabled as
`bl_ext.system.io_scene_owm`).  Script source: `owsim/blender_turntable.py`.

## Stage C — the walk simulator

Code: `owsim/walk_render.py` (simulation + GPU renderer), `owsim/demo_walk.json` (the demo
script), `owsim/peek.py` (4-view look-around at a point), `owsim/topdown.py`.

Renderer: moderngl on EGL inside WSL (Mesa D3D12 → the TITAN RTX; GL 3.3 core).  The whole map
is one VBO (4.87 M vertices × 36 bytes) + one index buffer; all 890 albedos live in a 512² RGBA
texture array with mipmaps and 8× anisotropy (cached as `kingsrow_tex512.npy`, `--tex-size 1024`
for more detail); alpha-tested materials discard at α < 0.5; no back-face culling; shading =
hemisphere ambient + one directional light + slight distance fog, so it looks like a flat-lit
daytime version of the map (the real King's Row is lit at night by lamps — no baked lighting,
emissives or shadows are reproduced).  1280×720 at 4× MSAA renders at ~60 frames/s; the 60 s demo
takes ~10 s plus ~15 s of start-up (floor index + texture upload).

Camera: horizontal FOV 103° (vertical 70.5° at 16:9), near 0.05 m, pinhole, no lens distortion.
Eye = floor + 1.32 m (`--eye`, or `"eye"` in the script).  The floor is followed with a
triangle-grid query (`FloorQuery`): at every 8 ms tick the highest near-horizontal surface
within −0.35…+0.35 m of the current floor is taken (curbs and stairs are followed; holes and
cracks keep the last height; a 0.35 m neighbourhood is searched when the exact point has no
surface).  There is no wall collision — the script author keeps the path on the street.

The walk model is exactly the SLAM's key-log model: W/A/S/D held → 5.5 m/s (diagonals
normalised), yaw += 0.00023271056693257726 rad × dx, pitch −= the same × dy, 125 Hz.  Turns are
raised-cosine profiles spread over a segment and emitted as integer mouse deltas (remainders
carried), so the input log integrates to exactly the rendered yaw/pitch.

Outputs of `--out <dir>`:
- `stream/sNNNNNN.jpg` (JPEG q85) and `stream/stream.jsonl` (`{"i","t_wall_ns","file"}`), as the
  cartographer writes them;
- `input.jsonl` in the input logger's format (header line, then `mouse_move` / `key` lines with
  exactly the field order the SLAM's regexes expect, vk/scan codes of W A S D);
- `poses.json`: per frame `i, t_ns, t, x, y, z, yaw, pitch, file` (pose frame, metres/radians,
  yaw unwrapped, position = eye) plus the camera/frame conventions;
- `contact_sheet.png` (every 20th frame).

### Demo

`D:\ow_assets\renders\demo_walk\` — 360 frames, 60 s at 6 fps, 93 MB.  Path (pose frame): start
in the middle of the main street at its south end (-25.5, -8), face north, walk 44 m to point A,
look down 12° and back, sidestep right 2 m, turn 180°, walk back south 41 m, jog 2 m west, turn
north, walk 25 m, a full 360° look-around, look up 10° and back, walk on to point A, a diagonal
step, about-turn, 16 m back, about-turn again, 19 m north, look left/right, stand.  The eye stays
at street level (floor −0.3 … +1.6 m).  Where it is: the main street between the Underground
entrance (south) and point A / the payload arcade (north); the attacker spawn itself is not
pinned down (no spawn markers in the export) — the street is the one Remy's own capture walks.

### How to run
```
cd /home/remy/overslam/owsim
.venv/bin/python walk_render.py --scene /mnt/d/ow_assets/kingsrow/kingsrow.npz \
    --script demo_walk.json --out /mnt/d/ow_assets/renders/demo_walk --fps 6
# explicit poses instead of a script:
.venv/bin/python walk_render.py --scene ... --poses my_poses.json --out ...
# look around a spot before scripting a path (4 views N/E/S/W, standing on the floor near y=2):
.venv/bin/python peek.py --scene /mnt/d/ow_assets/kingsrow/kingsrow.npz --at -22 15 --out-dir /mnt/d/ow_assets/renders/peeks
# plans: floorplan.py (CPU, bands) / topdown.py (GPU textured aerial)
```
Script format: top level `start [x, z]`, `start_y` (expected floor height), `yaw_deg`,
`pitch_deg`, `eye`, `segments` = list of `{"t": s, "keys": "W"|"WD"|"", "turn_deg": ±deg,
"pitch_deg": absolute target}`.  Options: `--width/--height/--hfov`, `--eye`, `--tex-size`,
`--jpeg-quality`, `--ambient/--sun/--fog`, `--msaa`, `--t0-ns` (wall-clock origin),
`--units-per-m` (1.0 for this export), `--no-floor`, `--max-frames`.

## Checks on the demo

- Replaying `input.jsonl` with the SLAM's own model (regex parse, 5.5 m/s while keys held,
  yaw = k·Σdx) reproduces `poses.json` to ≤ 0.02 rad in yaw, ≤ 0.003 rad in pitch and ≤ 4.4 cm in
  position (the residual is the 125 Hz tick vs. event-time integration).
- The contact sheet (`contact_sheet.png`) shows the colonnade on the right, the shop fronts, the
  payload cart at the arcade mouth growing as the walker approaches, the about-turns, the
  look-around.  Lighting is flat/daylight, no night lamps, no characters, no HUD.

## What is missing / known limits

1. **Build lag**: assets are from build 2.26.0.0.155905 (one patch behind the live 2.26.0.1).
2. **No baked lighting**: the real map is a night scene with lamp light, emissive signs, fog and
   post-processing; the renderer is a flat ambient+sun shader on albedo only.  Normal/PBR maps,
   decals, blend materials (second albedo), vertex colours and the 395 point/spot lights from the
   OWMAP are parsed/available but unused.  Textures are capped at 512² in the texture array
   (`--tex-size 1024` doubles VRAM to ~3.6 GB, still fine on 24 GB).
3. **Entity attachments** (children at hardpoints, e.g. doors on frames, parts of the payload)
   and effect-only entities are not instanced (156 of 1210 details skipped).  Animated/dynamic
   objects (payload position, doors, trams) are in their authored rest place.
4. **No collision**: the walker goes through walls/props if the script sends it there; the floor
   follower only handles height.  Use `peek.py` / `floorplan_street.png` when scripting.
5. **Spawn room not identified** (models are GUIDs; `Areas.json` only has the capture point); the
   demo covers the main street from ~25 m south of point A to point A.  The red bus was not
   identified either, so the 11 m bus check is replaced by Mei's 1.69 m and the objective box.
6. Some floor meshes are wound/normal-flipped in the export; renderers that cull back faces will
   lose them (the GLB/OBJ are written as-is; disable culling or set double-sided).
7. Only 7 heroes' default "Overwatch" skins were extracted (9.1 GB); all heroes would need
   ~80 GB.  Hero animation is not posed/played here (the Blender add-on can).
8. Disk: `D:\ow_assets` ≈ 19 GB (tools 2.6 GB incl. Blender, downloads 0.5 GB, maps 4.0 GB,
   heroes 9.4 GB, kingsrow 2.1 GB = npz 55 MB + GLB 233 MB + OBJ 631 MB + textures 271 MB +
   512² texture cache 933 MB, renders 142 MB); plus the 82 GB shadow install on C:.  D: has 57 GB left.

## Re-run cheat sheet

```
# (Windows side, WSL shell)  extraction — needs the shadow install (see A.1) and dt.cmd
cd /mnt/d/ow_assets/tools && cmd.exe /c "D:\ow_assets\tools\dt.cmd list-maps"
cmd.exe /c "D:\ow_assets\tools\extract_kingsrow.cmd"          # map  -> D:\ow_assets\maps
cmd.exe /c "D:\ow_assets\tools\extract_heroes7.cmd"            # heroes -> D:\ow_assets\heroes
# (WSL)  mesh, plans, simulator
cd /home/remy/overslam/owsim
.venv/bin/python scene.py "/mnt/d/ow_assets/maps/Maps/King's Row/D4/Night - Hybrid.owmap" /mnt/d/ow_assets/kingsrow --name kingsrow
.venv/bin/python floorplan.py /mnt/d/ow_assets/kingsrow/kingsrow.npz /mnt/d/ow_assets/kingsrow/floorplan_ground.png --crop -130 70 -70 110 --cell 0.1
.venv/bin/python topdown.py --scene /mnt/d/ow_assets/kingsrow/kingsrow.npz --out-prefix /mnt/d/ow_assets/kingsrow/top_city --crop -130 70 -70 110 --cell 0.1 --y-top 60
.venv/bin/python walk_render.py --scene /mnt/d/ow_assets/kingsrow/kingsrow.npz --script demo_walk.json --out /mnt/d/ow_assets/renders/demo_walk --fps 6
# (Windows)  hero turntable
cmd.exe /c "D:\ow_assets\tools\blender\blender-4.2.23-windows-x64\blender.exe -b --python D:\ow_assets\tools\blender_turntable.py -- <model.owmdl> <out dir> 8"
```
Cleanup when done: `C:\Users\diooc\ow_shadow` (82 GB) can be deleted; nothing under
`D:\maps` or `D:\caps` was touched; no file of the overslam repo was modified (everything new is
in `owsim/`).
