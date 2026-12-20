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
  `floorplan_street.png` (main street by the bus, 0.05 m/px), `top_city_aerial.png` (GPU
  orthographic textured aerial, 0.1 m/px), `top_mainstreet_aerial.png` (0.05 m/px),
  `heightmap_ground.npy` (0.25 m ground-level height map used by `stairs_find.py`).

### Coordinate convention and scale (corrected 2026-12-20, follow-up 1)

- **Model files (OWMDL) are Z-up.**  OWLib's `TankLib/ExportFormats/OverwatchModel.cs` writes
  every vertex/normal/tangent as `(X, -Z, Y)` of the game frame, i.e. Blender's frame (the
  add-on uses the raw vertices as Blender coordinates).  Mei's body is 1.69 tall along file-z,
  the clock tower 76 m along file-z.
- **OWMAP records are raw game-frame transforms** (`DataTool/SaveLogic/Map.cs` writes
  Translation, Scale, Rotation unchanged; `owm-formats/owmap.txt`): position (x, y, z), scale,
  quaternion **xyzw, active rotation** (the Blender add-on relabels it with the same (x, -z, y)
  map as positions; no conjugate).  The game frame is right-handed, **Y up**, metres.
- Correct placement: `v_game = (x_f, z_f, -y_f)`, then `world = T(pos) · R(q) · S(scale) · v_game`.
  The first build of `scene.py` skipped the file→game conversion, which rotated every object
  90° about its own X axis: facades became slabs, floors became walls, the 76 m clock tower
  (model 000000000B8C, object 4268, record pos (-17.7, 6.0, -45.5), scale 1, q = (0, 0.087, 0,
  -0.996) = -10° about Y) lay along the street with its hollow shaft (the "seven 0.8 m strips at
  y 1.47/1.72" = the tower's inner cornices) where the main street should be.  Fixed in
  `scene.py`; `kingsrow.npz/.glb/.obj` rebuilt.  Evidence: `D:\ow_assets\renders\evidence\`
  (`obj4268_alone.png` the tower rendered alone, `section_z20.png` before / `section_z20_fixed.png`
  after, `B8C_albedos.png` its stone/clock/slate textures).
- **Pose frame used by the simulator (the SLAM's convention): x east, y up, z north; yaw =
  right turn, positive, from north; pitch up positive.**  x_pose = x_map, y_pose = y_map,
  **z_pose = -z_map**.  Heading at yaw ψ is (sin ψ, 0, cos ψ).  All plan/aerial images are
  drawn in the pose frame (x to the right, z up the image).
- **Scale: 1 unit = 1 metre (factor 1.000).**  Mei's body is 1.69 m tall (canonical 1.68);
  the red double-decker bus is a 1.0-scale prop ~10.5 m long and ~4.5 m tall; the capture-point
  box is 6.1 × 5.8 m; the clock tower is 76 m; the theatre lobby risers are 0.25 m on 0.50 m
  treads; Remy's 341 m odometry fits the street.
- Ground level: the main street road surface is at y = -0.10 ± 0.03 (flat over 30 m), the
  pavements at +0.07 (a 0.17 m kerb), the theatre lobby at 1.00, the statue roundabout ring
  at 0.0…0.1.
- Winding: several meshes are wound clockwise or have inverted normals in the export, so
  **render double-sided** and treat floors as |n_y| > 0.6 (the floor query does).
- Landmarks (pose frame): the red bus parked at x -4…-1, z 0…7 (long axis N-S) on the west
  side of the main street; the theatre/hotel with the curved steps and the red-carpet lobby
  east of it (entrance x 4…8, z -2…6; lobby floor y 1.0; desk at x≈16, z≈2); the Mondatta
  statue roundabout centred at (0, 22) (ring road y≈0); point A (-19, 34); the clock tower
  footprint x -26…-9, z 37…53 (base y 0, top 76); the payload arcade north of A.
- **Flat cobbled stretch for the SLAM:** the main street from **(0, -9) to (0, 21), heading
  0° (north)**, road surface y = -0.10 ± 0.03 for the whole 30 m, the bus on the left
  (x≈-2.5) between z 0 and 7 and the theatre steps on the right at z -2…2 — the view of
  `D:\maps\kr5\stream\s002560.jpg`.  Parallel lines: x = 1.5 (pavement, y 0.05…0.09,
  z -8…15) and x = 3 (y 0.04…0.11, z -8…17).  Beyond z 21 the ring road around the statue
  continues at y ≈ 0 with 0.2 m kerbs.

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

### Demo (re-made on the corrected scene)

`D:\ow_assets\renders\demo_walk\` — 361 frames, 60 s at 6 fps.  Path (pose frame): start
on the road at (0, -8) facing north with the bus on the left and the theatre steps on the right,
walk 27 m north to the statue roundabout, look down 12°/up, sidestep right onto the pavement
(+0.17 m kerb), about-turn and walk back, jog east, north again with a 360° look-around, look
up 10°, two more legs, look left/right, stand.  Eye height 1.19…1.44 (road -0.10 / pavement
+0.07 plus 1.32).  The contact sheet shows the bus, the theatre steps and posters, the statue,
the telephone box and the roundabout — the street of Remy's kr5 frames.

### Floor following (follow-up 2)

`--floor-mode controller` (default) is a character-controller style follower
(`FloorController` in walk_render.py): 9 samples on a 0.3 m disk, per sample the highest
surface within [level-1.0, level+0.6], candidate = median; a candidate more than 0.08 m from
the current level must persist (same side) for 0.4 m of travel if the change is ≥ 0.3 m, or
1.0 m if smaller, before it is accepted; the level then glides to it at ≤ 1.5 m per metre of
travel.  Synthetic tests: a flight of 0.17 m steps every 0.28 m registers fully (2.04 m), a
0.15 m kerb registers after 1 m, 0.25 m ribs every 0.8 m and a 0.6 m-wide hole are ignored, a
0.9 m ledge is not climbed.  `--floor-mode simple` keeps the old centre-sample ±0.35 m/tick rule.

### Staircases (follow-up 3)

Found with `stairs_find.py` (stair-like slopes on a ground-level height map, rise ≥ 2 m) and
checked with `peek.py`; all pose frame, metres:

| flight | bottom (x, z, y) | top (x, z, y) | rise | risers | heading |
|---|---|---|---|---|---|
| **theatre/hotel lobby grand staircase** (red carpet, bannisters, desk; Remy's kr5 2600-2630) | (16.0, 6.75, 1.00) | (22.0, 6.75, 4.00); landing y 4.0 to x 25.5 | 3.0 m | 12 × 0.25 m on 0.50 m | 90° (east) |
| straight stone flight in the big hall south of the street | (12.2, -33.5, 1.00) | landing (12.2, -25.0, 5.00), top (12.2, -21.0, 6.00) | 5.0 m | 16 + 4 × 0.25 m | 0° (north) |
| wooden interior flight north of point A | (-6.2, 55.5, 1.00) | (-6.2, 45.5, 6.00) | 5.0 m | 20 × 0.25 m | 180° (south) |

Walks: `stairs_walk.json` → `D:\ow_assets\renders\stairs_walk\` (lobby: start 6 m before
the bottom at (10, 6.75) facing east, up the flight, 3 m onto the landing — it is only 3.5 m
deep, so "6 m past the top" is not possible there — 180° turn, back down; 63 frames, eye
2.32 → 5.32 → 2.32).  `stairs_walk_hallA.json` → `D:\ow_assets\renders\stairs_walk_hallA\`
(the hall flight: 6 m before the bottom, 5.5 m past the top, back; 83 frames, eye 2.32 → 7.32).
Both have `poses.json`, `input.jsonl`, `contact_sheet.png`.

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
- The contact sheet (`contact_sheet.png`) shows the bus, the theatre steps, the statue
  roundabout and the shop fronts as in Remy's frames.  Lighting is flat/daylight, no night
  lamps, no characters, no HUD.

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
   demo covers the main street by the bus (the street Remy's captures walk), not the spawn exit.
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
