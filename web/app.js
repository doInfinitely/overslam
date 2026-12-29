// overslam map viewer: fly through the plane world served by map_server.py / live_map.py.
// World: x east, y up, z north; yaw right-turn positive from north, pitch up positive.
import * as THREE from './three.module.min.js';

const $ = (id) => document.getElementById(id);
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
const BG = new THREE.Color(0x17171e);
const scene = new THREE.Scene();
scene.background = BG;
const FOG = new THREE.Fog(BG, 25, 60);
scene.fog = FOG;
// The map's frame (x east, y up, z north, x to the RIGHT when facing north) is left-handed;
// three.js is right-handed, so everything in map coordinates lives under a root mirrored in x
// and only the camera is placed in mirrored coordinates.
const root = new THREE.Group(); root.scale.x = -1; scene.add(root);

const hash = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
const num = (k, d) => (hash[k] !== undefined && isFinite(+hash[k]) ? +hash[k] : d);
const STILL = hash.still === '1';   // one frame after the model loads, then stop (headless screenshots)
const camera = new THREE.PerspectiveCamera(num('fov', 70), 16 / 9, 0.05, 600);

// ---------------------------------------------------------------- state
const S = {
  pos: new THREE.Vector3(num('x', 0), num('y', 1.6), num('z', 0)),
  yaw: THREE.MathUtils.degToRad(num('yaw', 0)), pitch: THREE.MathUtils.degToRad(num('pitch', 0)),
  speed: 3.0, mode: num('mode', 0) | 0, fog: num('fog', 1) !== 0, showPath: true, cull: false,
  follow: num('follow', 0) === 1, overhead: null, showFrame: false,
  mei: { x: 0, y: 1.3, z: 0, yaw: 0, pitch: 0, have: false },     // smoothed
  meiTarget: null, modelVersion: -1, loadingModel: false, pathLen: -1, lastPathFetch: -1e9,
  keys: Object.create(null), locked: false, palette: null, meta: null,
};
const PALETTE_FALLBACK = [[230,25,75],[60,180,75],[255,225,25],[0,130,200],[245,130,48],[145,30,180],[70,240,240],[240,50,230],[210,245,60],[250,190,212],[0,128,128],[220,190,255],[170,110,40],[255,250,200],[128,0,0],[170,255,195],[128,128,0],[255,215,180],[0,0,128],[128,128,128]];

// ---------------------------------------------------------------- the tiles
let tiles = null;        // { mesh, n, q, col, shade, gid, kf }
const material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });

function colourBuffer(t, mode) {
  const out = new Uint8Array(t.n * 12);
  const pal = S.palette || PALETTE_FALLBACK;
  for (let i = 0; i < t.n; i++) {
    const k = t.shade[i] / 255;
    let r, g, b;
    if (mode === 0) { r = t.col[3 * i]; g = t.col[3 * i + 1]; b = t.col[3 * i + 2]; }
    else if (mode === 3) {
      // storeys: level tiles by 0.5 m height band, walls in dimmed frame colours
      if (t.flags && (t.flags[i] & 1)) {
        const y = (t.q[12 * i + 1] + t.q[12 * i + 4] + t.q[12 * i + 7] + t.q[12 * i + 10]) * 0.0025;
        const c = pal[Math.max(0, Math.round((y - t.ymin) / 0.5)) % pal.length]; r = c[0]; g = c[1]; b = c[2];
      } else { r = t.col[3 * i] * 0.45; g = t.col[3 * i + 1] * 0.45; b = t.col[3 * i + 2] * 0.45; }
    }
    else { const c = pal[(mode === 1 ? t.gid[i] : t.kf[i]) % pal.length]; r = c[0]; g = c[1]; b = c[2]; }
    r = (r * k) | 0; g = (g * k) | 0; b = (b * k) | 0;
    for (let v = 0; v < 4; v++) { const o = 12 * i + 3 * v; out[o] = r; out[o + 1] = g; out[o + 2] = b; }
  }
  return out;
}

function buildTiles(buf) {
  const dv = new DataView(buf);
  const hlen = dv.getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  let o = 4 + hlen;
  const n = meta.n;
  const q = new Int16Array(buf.slice(o, o + n * 24)); o += n * 24;
  const col = new Uint8Array(buf.slice(o, o + n * 3)); o += n * 3;
  const shade = new Uint8Array(buf.slice(o, o + n)); o += n;
  const gid = new Uint32Array(buf.slice(o, o + n * 4)); o += n * 4;
  const kf = new Uint16Array(buf.slice(o, o + n * 2)); o += n * 2;
  const flags = o + n <= buf.byteLength ? new Uint8Array(buf.slice(o, o + n)) : new Uint8Array(n); o += n;
  const pos = new Float32Array(n * 12);
  for (let i = 0; i < n * 12; i++) pos[i] = q[i] * 0.01;
  const idx = new Uint32Array(n * 6);
  for (let i = 0, j = 0; i < n; i++, j += 6) { const b = 4 * i; idx[j] = b; idx[j + 1] = b + 1; idx[j + 2] = b + 2; idx[j + 3] = b; idx[j + 4] = b + 2; idx[j + 5] = b + 3; }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  const t = { n, q, col, shade, gid, kf, flags, geo, meta };
  // storey bands for the height colour mode: 0.5 m bands around the lowest level tile
  let ymin = Infinity;
  for (let i = 0; i < n; i++) if (flags[i] & 1) { const y = (q[12 * i + 1] + q[12 * i + 4] + q[12 * i + 7] + q[12 * i + 10]) * 0.0025; if (y < ymin) ymin = y; }
  t.ymin = isFinite(ymin) ? ymin : 0;
  renderLevels(meta.levels || []);
  S.palette = meta.palette || PALETTE_FALLBACK;
  geo.setAttribute('color', new THREE.BufferAttribute(colourBuffer(t, S.mode), 3, true));
  const mesh = new THREE.Mesh(geo, material);
  mesh.frustumCulled = false;
  if (tiles) { root.remove(tiles.mesh); tiles.geo.dispose(); }
  t.mesh = mesh; tiles = t; root.add(mesh);
  if (typeof PTS !== 'undefined' && PTS.obj && PTS.preferred) mesh.visible = false;      // a reloaded plane world stays hidden behind the points
  S.meta = meta;
  updateCameras(meta);
  $('model').textContent = `${n.toLocaleString()} tiles · ${meta.n_surfaces} surfaces · ${meta.n_keyframes} keyframes`;
}

function recolour() {
  if (!tiles) return;
  tiles.geo.setAttribute('color', new THREE.BufferAttribute(colourBuffer(tiles, S.mode), 3, true));
  toast(['frame colours', 'one colour per surface', 'one colour per keyframe', 'storeys: level surfaces by height'][S.mode]);
}

async function loadModel(version) {
  if (S.loadingModel) return;
  S.loadingModel = true;
  try {
    const r = await fetch('/api/model?v=' + version, { cache: 'no-store' });
    if (!r.ok) return;
    const buf = await r.arrayBuffer();
    buildTiles(buf);
    S.modelVersion = +r.headers.get('X-Model-Version') || version;
    toast(`map updated: ${tiles.n.toLocaleString()} tiles`);
    if (STILL) { clearInterval(pollTimer); await loadNav(); await loadPoints(); frame(performance.now()); document.title = 'ready'; }
  } catch (e) { console.warn('model', e); }
  finally { S.loadingModel = false; }
}

function renderLevels(levels) {
  const el = $('levels'); if (!el) return;
  if (!levels.length) { el.parentElement.style.display = 'none'; return; }
  el.parentElement.style.display = '';
  el.innerHTML = levels.map(l => `<div class="row"><span>${l.y >= 0 ? '+' : ''}${l.y.toFixed(1)} m</span><span>${Math.round(l.area_m2)} m²</span></div>`).join('');
}

// ---------------------------------------------------------------- path, cameras, Mei, waypoints
const pathGroup = new THREE.Group(); root.add(pathGroup);
let pathLine = null, camPoints = null;
function updatePath(p) {
  if (pathLine) { pathGroup.remove(pathLine); pathLine.geometry.dispose(); pathLine = null; }
  if (p.x && p.x.length > 1) {
    const arr = new Float32Array(p.x.length * 3);
    const colors = new Float32Array(p.x.length * 3);
    const C = { floor: [0.41, 0.94, 0.68], keys: [1, 0.69, 0.19], still: [0.6, 0.6, 0.65], blocked: [1, 0.35, 0.27], stairs: [0.88, 0.25, 0.98] };
    for (let i = 0; i < p.x.length; i++) {
      arr[3 * i] = p.x[i]; arr[3 * i + 1] = 0.15 + (p.y && p.y.length === p.x.length ? p.y[i] : 0); arr[3 * i + 2] = p.z[i];
      const c = C[(p.source && p.source[i]) || 'floor'] || [1, 0.69, 0.19];
      colors[3 * i] = c[0]; colors[3 * i + 1] = c[1]; colors[3 * i + 2] = c[2];
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(arr, 3)); g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    pathLine = new THREE.Line(g, new THREE.LineBasicMaterial({ vertexColors: true, fog: false }));
    pathLine.frustumCulled = false;
    pathGroup.add(pathLine);
  }
  S.pathLen = p.x ? p.x.length : 0;
}
function updateCameras(meta) {
  if (camPoints) { pathGroup.remove(camPoints); camPoints.geometry.dispose(); camPoints = null; }
  if (!meta.cams || !meta.cams.length) return;
  const arr = new Float32Array(meta.cams.length * 3);
  meta.cams.forEach((c, i) => { arr[3 * i] = c[0]; arr[3 * i + 1] = c[1]; arr[3 * i + 2] = c[2]; });
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(arr, 3));
  camPoints = new THREE.Points(g, new THREE.PointsMaterial({ color: 0x4fc3f7, size: 6, sizeAttenuation: false, fog: false }));
  camPoints.frustumCulled = false;
  pathGroup.add(camPoints);
}

// Mei: a cone pointing where she looks, a ring on the floor under her, and her view direction.
const mei = new THREE.Group();
{
  const body = new THREE.Mesh(new THREE.ConeGeometry(0.22, 0.7, 16), new THREE.MeshBasicMaterial({ color: 0x4fc3f7, fog: false }));
  body.rotation.x = Math.PI / 2;           // cone axis (+y) -> +z (forward)
  mei.add(body);
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.38, 32), new THREE.MeshBasicMaterial({ color: 0x4fc3f7, side: THREE.DoubleSide, fog: false }));
  ring.rotation.x = -Math.PI / 2; ring.name = 'ring';
  mei.add(ring);
  const dir = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, 3)]),
    new THREE.LineBasicMaterial({ color: 0xffffff, fog: false }));
  dir.name = 'dir'; mei.add(dir);
  mei.visible = false; root.add(mei);
}
function placeMei() {
  const m = S.mei;
  mei.position.set(m.x, m.y, m.z);
  mei.rotation.set(0, m.yaw, 0);           // Ry(yaw) maps local +z to (sin yaw, 0, cos yaw) = forward
  mei.getObjectByName('ring').position.y = -(S.meiTarget && S.meiTarget.floor_y !== undefined ? m.y - S.meiTarget.floor_y : m.y) + 0.02;
  mei.getObjectByName('dir').rotation.x = -m.pitch;
  mei.visible = m.have;
}

// The relocalizer's answer: where the mapped landmarks put Mei (purple), with the arrow from
// the odometry's position; the gap between the two is the odometry's drift.
const reloc = new THREE.Group();
{
  const col = 0xe040fb;
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.38, 32), new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, fog: false }));
  ring.rotation.x = -Math.PI / 2; ring.name = 'ring'; reloc.add(ring);
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.12, 12, 8), new THREE.MeshBasicMaterial({ color: col, fog: false }));
  dot.name = 'dot'; reloc.add(dot);
  const arrow = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: col, fog: false }));
  arrow.name = 'arrow'; arrow.frustumCulled = false; reloc.add(arrow);
  reloc.visible = false; root.add(reloc);
}
function compass(dx, dz) {
  if (Math.hypot(dx, dz) < 1e-6) return '';
  const a = (Math.atan2(dx, dz) * 180 / Math.PI + 360) % 360;
  return ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.floor(((a + 22.5) % 360) / 45)];
}
function updateReloc(r, floorY) {
  const el = $('reloc');
  if (!r) { reloc.visible = false; el.textContent = '—'; return; }
  if (!r.ok) { reloc.visible = false; el.textContent = `no fix · ${r.matches} matches to ${r.candidates} keyframes · ${Math.round(r.age_s)} s`; return; }
  reloc.getObjectByName('dot').position.set(r.x, r.y, r.z);
  reloc.getObjectByName('ring').position.set(r.x, (floorY !== undefined ? floorY : 0) + 0.02, r.z);
  const pos = reloc.getObjectByName('arrow').geometry.attributes.position;
  pos.setXYZ(0, r.ox, r.oy, r.oz); pos.setXYZ(1, r.x, r.y, r.z); pos.needsUpdate = true;
  reloc.visible = S.showPath;
  const h = Math.hypot(r.dx, r.dz);
  el.innerHTML = `<span style="color:#e040fb">Δ ${h.toFixed(2)} m ${compass(r.dx, r.dz)}</span>${Math.abs(r.dy) >= 0.3 ? ` ${r.dy >= 0 ? '+' : ''}${r.dy.toFixed(1)} up` : ''}`
    + ` · ${r.n} pts · ${r.kfs} kf${r.yaw_diff_deg !== null && r.yaw_diff_deg !== undefined ? ` · yaw ${r.yaw_diff_deg >= 0 ? '+' : ''}${r.yaw_diff_deg.toFixed(1)}°` : ''} · ${Math.round(r.age_s)} s`;
}

const wpGroup = new THREE.Group(); root.add(wpGroup);
let wpKey = '';
function labelSprite(text) {
  const c = document.createElement('canvas'); c.width = 256; c.height = 64;
  const ctx = c.getContext('2d'); ctx.font = 'bold 36px ui-monospace, Consolas, monospace'; ctx.textAlign = 'center';
  ctx.fillStyle = 'rgba(0,0,0,0.55)'; ctx.fillRect(0, 0, 256, 64); ctx.fillStyle = '#ffb030'; ctx.fillText(text, 128, 46);
  const tex = new THREE.CanvasTexture(c);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, fog: false, depthTest: false }));
  s.scale.set(2.4, 0.6, 1); return s;
}
function updateWaypoints(wps) {
  const key = JSON.stringify(wps || []);
  if (key === wpKey) return;
  wpKey = key;
  while (wpGroup.children.length) { const c = wpGroup.children.pop(); c.traverse(o => { o.geometry && o.geometry.dispose(); }); }
  const list = $('wps'); list.innerHTML = '';
  $('wpsec').style.display = wps && wps.length ? '' : 'none';
  if (!wps || !wps.length) return;
  $('wpn').textContent = wps.length;
  const pts = [];
  wps.forEach((w, i) => {
    const x = +w.x || 0, z = +w.z || 0, y = (w.y !== undefined ? +w.y : 0);
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 2.0, 8), new THREE.MeshBasicMaterial({ color: i === 0 ? 0xffb030 : 0xc8c8d2, fog: false }));
    post.position.set(x, y + 1.0, z); wpGroup.add(post);
    const disc = new THREE.Mesh(new THREE.RingGeometry(0.4, 0.55, 32), new THREE.MeshBasicMaterial({ color: i === 0 ? 0xffb030 : 0xc8c8d2, side: THREE.DoubleSide, fog: false }));
    disc.rotation.x = -Math.PI / 2; disc.position.set(x, y + 0.03, z); wpGroup.add(disc);
    const lab = labelSprite(w.label || String(i + 1)); lab.position.set(x, y + 2.4, z); wpGroup.add(lab);
    pts.push(new THREE.Vector3(x, y + 0.2, z));
    const li = document.createElement('li'); li.textContent = `${w.label || ''} (${x.toFixed(1)}, ${z.toFixed(1)})${w.note ? ' ' + w.note : ''}`;
    if (i === 0) li.className = 'next';
    list.appendChild(li);
  });
  if (pts.length > 1) {
    const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: 0xffb030, dashSize: 0.4, gapSize: 0.25, fog: false }));
    l.computeLineDistances(); wpGroup.add(l);
  }
}

// ---------------------------------------------------------------- navigation (nav_live.py through /api/nav)
const navGroup = new THREE.Group(); root.add(navGroup);
const NAV = { version: null, cells: null, flags: null, header: null, points: null, front: null, runsGroup: new THREE.Group(), pathLine: null, goalMark: null, show: true, loading: false };
navGroup.add(NAV.runsGroup);
function navDispose(o) { if (!o) return; navGroup.remove(o); o.traverse && o.traverse(c => { c.geometry && c.geometry.dispose(); c.material && c.material.dispose && c.material.dispose(); }); }
function buildNav(buf) {
  const dv = new DataView(buf); const hl = dv.getUint32(0, true); const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl))); let off = 4 + hl;
  const cells = new Float32Array(buf.slice(off, off + hdr.n_cells * 12)); off += hdr.n_cells * 12;
  const flags = new Uint8Array(buf.slice(off, off + hdr.n_cells)); off += hdr.n_cells;
  const runs = new Float32Array(buf.slice(off, off + hdr.n_runs * 20)); off += hdr.n_runs * 20;
  const path = new Float32Array(buf.slice(off, off + hdr.n_path * 12));
  NAV.header = hdr; NAV.cells = cells; NAV.flags = flags;
  navDispose(NAV.points); navDispose(NAV.front); navDispose(NAV.pathLine); navDispose(NAV.goalMark);
  while (NAV.runsGroup.children.length) { const c = NAV.runsGroup.children.pop(); c.traverse(o => { o.geometry && o.geometry.dispose(); }); }
  // ground cells: the main piece green, the rest grey; drawn a hand above the ground so the tiles do not swallow them
  const pos = new Float32Array(hdr.n_cells * 3), col = new Float32Array(hdr.n_cells * 3); let nf = 0;
  for (let i = 0; i < hdr.n_cells; i++) {
    pos[3 * i] = cells[3 * i]; pos[3 * i + 1] = cells[3 * i + 1] + 0.06; pos[3 * i + 2] = cells[3 * i + 2];
    const main = flags[i] & 1; col[3 * i] = main ? 0.25 : 0.5; col[3 * i + 1] = main ? 0.85 : 0.5; col[3 * i + 2] = main ? 0.35 : 0.55;
    if (flags[i] & 2) nf++;
  }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  NAV.points = new THREE.Points(g, new THREE.PointsMaterial({ size: 0.22, vertexColors: true, sizeAttenuation: true, transparent: true, opacity: 0.8, fog: false, depthWrite: false })); navGroup.add(NAV.points);
  const fp = new Float32Array(nf * 3); let j = 0;
  for (let i = 0; i < hdr.n_cells; i++) if (flags[i] & 2) { fp[3 * j] = cells[3 * i]; fp[3 * j + 1] = cells[3 * i + 1] + 0.12; fp[3 * j + 2] = cells[3 * i + 2]; j++; }
  const gf = new THREE.BufferGeometry(); gf.setAttribute('position', new THREE.BufferAttribute(fp, 3));
  NAV.front = new THREE.Points(gf, new THREE.PointsMaterial({ color: 0xff40e8, size: 0.3, sizeAttenuation: true, fog: false, depthWrite: false })); navGroup.add(NAV.front);
  // the biggest frontier runs: a numbered label and a line the way to look
  for (let r = 0; r < Math.min(hdr.n_runs, 10); r++) {
    const e = runs[5 * r], n = runs[5 * r + 1], h = runs[5 * r + 2], b = runs[5 * r + 3] * Math.PI / 180;
    const lab = labelSprite(`${r + 1}`); lab.position.set(e, h + 1.6, n); lab.scale.set(1.2, 0.6, 1); NAV.runsGroup.add(lab);
    const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(e, h + 0.3, n), new THREE.Vector3(e + 3 * Math.sin(b), h + 0.3, n + 3 * Math.cos(b))]), new THREE.LineBasicMaterial({ color: 0x40f0ff, fog: false }));
    NAV.runsGroup.add(l);
  }
  if (hdr.n_path > 1) {
    const pts = []; for (let i = 0; i < hdr.n_path; i++) pts.push(new THREE.Vector3(path[3 * i], path[3 * i + 1] + 0.15, path[3 * i + 2]));
    NAV.pathLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xffe040, linewidth: 2, fog: false })); navGroup.add(NAV.pathLine);
  }
  if (hdr.goal && hdr.goal.length >= 2) {
    const gy = hdr.goal.length > 2 ? hdr.goal[2] : (hdr.n_path ? path[3 * (hdr.n_path - 1) + 1] : S.mei.y - 1.3);
    NAV.goalMark = new THREE.Mesh(new THREE.RingGeometry(0.35, 0.5, 32), new THREE.MeshBasicMaterial({ color: 0xffe040, side: THREE.DoubleSide, fog: false }));
    NAV.goalMark.rotation.x = -Math.PI / 2; NAV.goalMark.position.set(hdr.goal[0], gy + 0.05, hdr.goal[1]); navGroup.add(NAV.goalMark);
  }
  navGroup.visible = NAV.show;
  const list = $('navruns'); if (list) { list.innerHTML = ''; for (let r = 0; r < Math.min(hdr.n_runs, 5); r++) { const li = document.createElement('li'); li.textContent = `${runs[5 * r + 4]} cells at (${runs[5 * r].toFixed(1)}, ${runs[5 * r + 1].toFixed(1)}) look ${runs[5 * r + 3].toFixed(0)}°`; list.appendChild(li); } }
  if ($('navsec')) { $('navsec').style.display = ''; $('navn').textContent = `${hdr.n_cells.toLocaleString()} cells, ${nf.toLocaleString()} frontier, ${hdr.n_kf} kf`; $('navnote').textContent = hdr.note || (hdr.goal && hdr.goal.length ? 'planning' : 'no goal (N sets one where you look, X clears)'); }
}
// ---------------------------------------------------------------- the owned-points world (nav_live through /api/points)
const PTS = { version: null, obj: null, n: 0, show: true, loading: false, preferred: true };
function buildPoints(buf) {
  const dv = new DataView(buf); const hl = dv.getUint32(0, true); const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl))); let off = 4 + hl;
  const q = new Int16Array(buf.slice(off, off + hdr.n * 6)); off += hdr.n * 6; const col = new Uint8Array(buf.slice(off, off + hdr.n * 3));
  const pos = new Float32Array(hdr.n * 3), c = new Float32Array(hdr.n * 3);
  for (let i = 0; i < hdr.n * 3; i++) { pos[i] = q[i] / 100 + hdr.origin[i % 3]; c[i] = col[i] / 255; }
  if (PTS.obj) { root.remove(PTS.obj); PTS.obj.geometry.dispose(); PTS.obj.material.dispose(); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(c, 3));
  PTS.obj = new THREE.Points(g, new THREE.PointsMaterial({ size: 0.16, vertexColors: true, sizeAttenuation: true })); PTS.obj.visible = PTS.show; root.add(PTS.obj); PTS.n = hdr.n;
  if (tiles && tiles.mesh && PTS.preferred) tiles.mesh.visible = false;                 // the owned points are the world; the planes stay a key away
  const el = $('points'); if (el) el.textContent = `${hdr.n.toLocaleString()} cells from ${hdr.n_kf} kf`;
}
async function loadPoints() {
  if (PTS.loading) return; PTS.loading = true;
  try {
    const r = await fetch('/api/points' + (PTS.version !== null ? '?v=' + PTS.version : ''), { cache: 'no-store' });
    if (r.status === 200) { const buf = await r.arrayBuffer(); buildPoints(buf); PTS.version = +r.headers.get('X-Points-Version') || PTS.version; }
  } catch (e) { console.warn('points', e); }
  finally { PTS.loading = false; }
}
function togglePoints() {
  // K cycles: points only -> planes only -> both
  const havePts = !!PTS.obj, haveTiles = !!(tiles && tiles.mesh);
  if (!havePts) { toast('no owned points yet (nav_live writes them)'); return; }
  const state = (PTS.show ? 1 : 0) + ((haveTiles && tiles.mesh.visible) ? 2 : 0); const next = state === 1 ? 2 : state === 2 ? 3 : 1;
  PTS.show = !!(next & 1); PTS.preferred = PTS.show && !(next & 2); PTS.obj.visible = PTS.show; if (haveTiles) tiles.mesh.visible = !!(next & 2);
  toast(next === 1 ? 'owned points' : next === 2 ? 'plane world' : 'points over planes');
}
if (!STILL) setInterval(loadPoints, 2000); loadPoints();

async function loadNav() {
  if (NAV.loading) return; NAV.loading = true;
  try {
    const r = await fetch('/api/nav' + (NAV.version !== null ? '?v=' + NAV.version : ''), { cache: 'no-store' });
    if (r.status === 200) { const buf = await r.arrayBuffer(); buildNav(buf); NAV.version = +r.headers.get('X-Nav-Version') || NAV.version; }
  } catch (e) { console.warn('nav', e); }
  finally { NAV.loading = false; }
}
function toggleNav() { NAV.show = !NAV.show; navGroup.visible = NAV.show; toast(NAV.show ? 'navigation layer on' : 'navigation layer off'); }
async function setGoal(clear) {
  if (clear) { await fetch('/api/nav/goal', { method: 'POST', body: '{}' }); toast('goal cleared'); return; }
  // the goal: where the view's centre meets the model (or the ground cells); the planner answers at its next rebuild
  const ray = new THREE.Raycaster(); ray.setFromCamera(new THREE.Vector2(0, 0), camera); ray.params.Points.threshold = 0.3;
  const targets = []; if (tiles && tiles.mesh) targets.push(tiles.mesh); if (NAV.points) targets.push(NAV.points);
  const hits = ray.intersectObjects(targets, false);
  if (!hits.length) return toast('nothing under the crosshair');
  const p = root.worldToLocal(hits[0].point.clone());                     // back to the map frame (east, up, north)
  await fetch('/api/nav/goal', { method: 'POST', body: JSON.stringify({ east: p.x, north: p.z, height: p.y }) });
  toast(`goal (${p.x.toFixed(1)}, ${p.z.toFixed(1)})`);
}
if (!STILL) setInterval(loadNav, 1500); loadNav();

// ---------------------------------------------------------------- polling
async function poll() {
  try {
    const r = await fetch('/api/state', { cache: 'no-store' });
    if (!r.ok) throw new Error(r.status);
    const st = await r.json();
    $('title').textContent = `overslam · ${st.map}`;
    document.title = `${st.map} · overslam map`;
    if (st.pose) {
      S.meiTarget = st.pose;
      if (!S.mei.have) { Object.assign(S.mei, { x: st.pose.x, y: st.pose.y, z: st.pose.z, yaw: st.pose.yaw, pitch: st.pose.pitch, have: true }); }
      const p = st.pose;
      $('mei').textContent = `x ${p.x.toFixed(1)}  z ${p.z.toFixed(1)}${p.floor_y !== undefined && Math.abs(p.floor_y) > 0.05 ? `  floor ${p.floor_y >= 0 ? '+' : ''}${p.floor_y.toFixed(1)}` : ''}  yaw ${(THREE.MathUtils.radToDeg(p.yaw) % 360 + 360).toFixed(0) % 360}°  pitch ${THREE.MathUtils.radToDeg(p.pitch).toFixed(0)}°${p.tilt_deg ? `  slope ${p.tilt_deg.toFixed(0)}°` : ''}`;
      $('odo').innerHTML = `<span class="src-${p.source}">${p.source}</span>${p.score !== undefined ? ` · score ${(+p.score).toFixed(2)}` : ''}${p.frame !== undefined ? ` · frame ${p.frame}` : ''}`;
      updateReloc(p.reloc, p.floor_y);
    }
    const s = st.status || {};
    const parts = [];
    if (s.mode) parts.push(s.mode);
    if (s.keyframes_total !== undefined && s.keyframes_total !== null) parts.push(`keyframes ${s.keyframes_done ?? 0}/${s.keyframes_total}`);
    if (s.backlog) parts.push(`${s.backlog} waiting`);
    if (s.building) parts.push('merging…');
    if (s.last_build_s !== undefined && s.last_build_s !== null) parts.push(`${Math.round(s.last_build_s)} s ago`);
    $('build').textContent = parts.join(' · ') || '—';
    $('status').innerHTML = Object.entries(s).filter(([k]) => !['mode', 'keyframes_total', 'keyframes_done', 'backlog', 'building', 'last_build_s', 'reloc'].includes(k) && s[k] !== null && s[k] !== '' && s[k] !== undefined)
      .map(([k, v]) => `<div class="row"><span>${k}</span><span>${typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(2)) : v}</span></div>`).join('');
    if (st.model && st.model.version && st.model.version !== S.modelVersion && !S.loadingModel) loadModel(st.model.version);
    if (st.path_len !== undefined && st.path_len !== S.pathLen && performance.now() - S.lastPathFetch > 2000) {
      S.lastPathFetch = performance.now();
      fetch('/api/path', { cache: 'no-store' }).then(r => r.json()).then(updatePath).catch(() => {});
    }
    updateWaypoints(st.waypoints);
  } catch (e) { $('build').textContent = 'server unreachable'; }
}
const pollTimer = setInterval(poll, 333); poll();
if (!STILL) setInterval(() => { if (S.showFrame) $('frame').src = '/api/frame.jpg?t=' + Date.now(); }, 1000);

// ---------------------------------------------------------------- controls
function toast(msg) { const t = $('toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('show'), 1800); }
function setBtn(id, on) { $(id).classList.toggle('on', !!on); }
function snapToMei() { const m = S.mei; if (!m.have) return toast('no pose yet'); S.pos.set(m.x, m.y, m.z); S.yaw = m.yaw; S.pitch = m.pitch; S.overhead = null; setBtn('bOver', false); toast('at Mei'); }
function toggleFollow() { S.follow = !S.follow; setBtn('bFollow', S.follow); if (S.follow) { S.overhead = null; setBtn('bOver', false); snapToMei(); } toast(S.follow ? 'following Mei (any move key leaves)' : 'free flight'); }
function toggleOverhead() {
  if (S.overhead) { S.pos.copy(S.overhead.pos); S.yaw = S.overhead.yaw; S.pitch = S.overhead.pitch; S.fog = S.overhead.fog; S.overhead = null; }
  else {
    S.overhead = { pos: S.pos.clone(), yaw: S.yaw, pitch: S.pitch, fog: S.fog };
    const m = S.mei.have ? S.mei : { x: S.pos.x, y: 0, z: S.pos.z };
    S.pos.set(m.x, (S.mei.have ? m.y : 0) + 45, m.z); S.pitch = THREE.MathUtils.degToRad(-89.5); S.fog = false; S.follow = false; setBtn('bFollow', false);
  }
  setBtn('bOver', !!S.overhead); setBtn('bFog', S.fog);
}
function toggleFog() { S.fog = !S.fog; setBtn('bFog', S.fog); }
function togglePath() { S.showPath = !S.showPath; setBtn('bPath', S.showPath); }
function toggleFrame() { S.showFrame = !S.showFrame; $('frame').classList.toggle('show', S.showFrame); setBtn('bFrame', S.showFrame); if (S.showFrame) $('frame').src = '/api/frame.jpg?t=' + Date.now(); }
function toSpawn() { S.pos.set(0, 1.6, 0); S.yaw = 0; S.pitch = 0; S.follow = false; setBtn('bFollow', false); S.overhead = null; setBtn('bOver', false); }
function copyPose() {
  const s = `#x=${S.pos.x.toFixed(2)}&y=${S.pos.y.toFixed(2)}&z=${S.pos.z.toFixed(2)}&yaw=${THREE.MathUtils.radToDeg(S.yaw).toFixed(1)}&pitch=${THREE.MathUtils.radToDeg(S.pitch).toFixed(1)}`;
  location.hash = s; navigator.clipboard && navigator.clipboard.writeText(location.href).catch(() => {});
  toast(`pose ${s.slice(1).replace(/&/g, '  ')}`);
}
function jumpKeyframe(i) {
  const m = S.meta; if (!m || !m.cams || i >= m.cams.length) return toast(`no keyframe ${i + 1}`);
  const c = m.cams[i]; S.pos.set(c[0], c[1], c[2]); S.yaw = m.yaws[i] || 0; S.pitch = m.pitches[i] || 0; S.follow = false; setBtn('bFollow', false);
  toast(`keyframe ${i + 1} (burst ${m.bursts && m.bursts[i] !== undefined ? m.bursts[i] : i})`);
}
$('bSnap').onclick = snapToMei; $('bFollow').onclick = toggleFollow; $('bOver').onclick = toggleOverhead;
$('bMode').onclick = () => { S.mode = (S.mode + 1) % 4; recolour(); };
$('bFog').onclick = toggleFog; $('bPath').onclick = togglePath; $('bFrame').onclick = toggleFrame; $('bSpawn').onclick = toSpawn;
$('bHelp').onclick = () => $('help').classList.toggle('show');
setBtn('bFog', S.fog); setBtn('bPath', S.showPath); setBtn('bFollow', S.follow);

canvas.addEventListener('click', () => { if (!S.locked) canvas.requestPointerLock(); });
document.addEventListener('pointerlockchange', () => { S.locked = document.pointerLockElement === canvas; });
document.addEventListener('mousemove', (e) => {
  if (!S.locked || S.follow) return;
  S.yaw += e.movementX * 0.0025; S.pitch = THREE.MathUtils.clamp(S.pitch - e.movementY * 0.0025, -1.55, 1.55);
});
canvas.addEventListener('wheel', (e) => { S.speed = THREE.MathUtils.clamp(S.speed * Math.pow(1.25, -Math.sign(e.deltaY)), 0.2, 60); toast(`speed ${S.speed.toFixed(1)} m/s`); e.preventDefault(); }, { passive: false });
window.addEventListener('keydown', (e) => {
  if (e.target && e.target.tagName === 'INPUT') return;
  const k = e.key.toLowerCase();
  S.keys[k] = true;
  if (['w', 'a', 's', 'd', ' ', 'c'].includes(k) && S.follow) { S.follow = false; setBtn('bFollow', false); toast('free flight'); }
  if (k === 't') snapToMei(); else if (k === 'g') toggleFollow(); else if (k === 'o') toggleOverhead();
  else if (k === 'm') { S.mode = (S.mode + 1) % 4; recolour(); } else if (k === 'f') toggleFog(); else if (k === 'p') togglePath();
  else if (k === 'v') toggleFrame(); else if (k === 'r') toSpawn(); else if (k === 'h') copyPose(); else if (k === '?') $('help').classList.toggle('show');
  else if (k === 'b') { S.cull = !S.cull; material.side = S.cull ? THREE.FrontSide : THREE.DoubleSide; material.needsUpdate = true; toast(S.cull ? 'back faces culled' : 'both faces'); }
  else if (k === 'n') setGoal(false); else if (k === 'x') setGoal(true); else if (k === 'l') toggleNav(); else if (k === 'k') togglePoints();
  else if (/^[0-9]$/.test(k)) jumpKeyframe((parseInt(k) + 9) % 10);
  if (k === ' ') e.preventDefault();
});
window.addEventListener('keyup', (e) => { S.keys[e.key.toLowerCase()] = false; });
window.addEventListener('blur', () => { for (const k in S.keys) S.keys[k] = false; });

// ---------------------------------------------------------------- frame loop
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  }
}
const fwd = new THREE.Vector3(), right = new THREE.Vector3(), look = new THREE.Vector3();
let last = performance.now(), frames = 0, fpsT = last;
function lerpAngle(a, b, t) { let d = ((b - a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI; return a + d * t; }
function frame(now) {
  if (!STILL) requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  resize();
  // Mei glides toward the last reported pose (the server is polled 3x per second)
  if (S.meiTarget) {
    const m = S.mei, tg = S.meiTarget, a = Math.min(1, dt * 8);
    m.x += (tg.x - m.x) * a; m.y += (tg.y - m.y) * a; m.z += (tg.z - m.z) * a;
    m.yaw = lerpAngle(m.yaw, tg.yaw, a); m.pitch += (tg.pitch - m.pitch) * a;
    placeMei();
  }
  if (S.follow && S.mei.have) { S.pos.set(S.mei.x, S.mei.y, S.mei.z); S.yaw = S.mei.yaw; S.pitch = S.mei.pitch; }
  else {
    const v = S.speed * (S.keys['shift'] ? 4 : 1) * dt;
    fwd.set(Math.sin(S.yaw) * Math.cos(S.pitch), Math.sin(S.pitch), Math.cos(S.yaw) * Math.cos(S.pitch));
    right.set(Math.cos(S.yaw), 0, -Math.sin(S.yaw));
    if (S.keys['w']) S.pos.addScaledVector(fwd, v);
    if (S.keys['s']) S.pos.addScaledVector(fwd, -v);
    if (S.keys['d']) S.pos.addScaledVector(right, v);
    if (S.keys['a']) S.pos.addScaledVector(right, -v);
    if (S.keys[' ']) S.pos.y += v;
    if (S.keys['c']) S.pos.y -= v;
  }
  camera.position.set(-S.pos.x, S.pos.y, S.pos.z);
  look.set(-Math.sin(S.yaw) * Math.cos(S.pitch), Math.sin(S.pitch), Math.cos(S.yaw) * Math.cos(S.pitch)).add(camera.position);
  camera.up.set(0, 1, 0); camera.lookAt(look);
  scene.fog = S.fog ? FOG : null;
  pathGroup.visible = S.showPath;
  mei.visible = S.mei.have && !(S.follow);
  renderer.render(scene, camera);
  frames++;
  if (now - fpsT > 500) {
    $('cam').textContent = `x ${S.pos.x.toFixed(1)} y ${S.pos.y.toFixed(1)} z ${S.pos.z.toFixed(1)} · yaw ${((THREE.MathUtils.radToDeg(S.yaw) % 360) + 360).toFixed(0) % 360}° · ${Math.round(frames * 1000 / (now - fpsT))} fps`;
    frames = 0; fpsT = now;
  }
}
if (!STILL) requestAnimationFrame(frame);
if (S.follow) setBtn('bFollow', true);
window.__S = S;  // for debugging from the console
