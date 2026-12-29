// The scene replays training from saved snapshots. Opening a photo runs the real model in the browser.
const NAMES = ['Annual crop', 'Forest', 'Wild grass', 'Highway', 'Industrial', 'Pasture', 'Orchard or vineyard', 'Residential', 'River', 'Sea or lake'];
const $ = id => document.getElementById(id), num = n => n.toLocaleString('en-GB'), low = i => NAMES[i].toLowerCase();
const pct = (v, d = 0) => (Math.floor(v * 100 * 10 ** d + 1e-9) / 10 ** d).toFixed(d) + '%';   // always rounds down
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const still = matchMedia('(prefers-reduced-motion:reduce)').matches;
let D, R, N, LAST;                       // page data, replay, number of photos, index of the last snapshot

/* ---------- the scene ---------- */
const FOCAL = 3.4, SIZE = .0178, COLS = 75;
const VS = `#version 300 es
precision highp float;in vec3 a,b;in float id,bad;uniform float t,yaw,pit,dist,asp,h,only,pick,rows;uniform vec3 at;uniform vec2 str;out vec2 tile;out float wrong,hit,fog;
void main(){vec3 p=mix(a,b,t*t*(3.-2.*t));p.xy*=str;p-=at;float c=cos(yaw),s=sin(yaw);p=vec3(c*p.x+s*p.z,p.y,-s*p.x+c*p.z);c=cos(pit);s=sin(pit);p=vec3(p.x,c*p.y-s*p.z,s*p.y+c*p.z);
float z=dist-p.z;gl_Position=vec4(p.x*${FOCAL}/asp,p.y*${FOCAL},(z-.02)/16.*z*2.-z,z);wrong=bad;hit=abs(id-pick)<.5?1.:0.;if(only>.5&&bad<.5)gl_Position.z=.49*gl_Position.z+.5*gl_Position.w;else if(only>.5)gl_Position.z=.49*gl_Position.z-.49*gl_Position.w;if(hit>.5)gl_Position.z=-.99*gl_Position.w;
gl_PointSize=z<.05?0.:max(2.,${SIZE}*(1.+hit*1.6+only*bad*.7)*${FOCAL}*h/z);tile=vec2(mod(id,${COLS}.),floor(id/${COLS}.));fog=clamp((z-dist)/2.4,0.,.45);}`;
const FS = `#version 300 es
precision highp float;uniform sampler2D atlas;uniform float only,rows;in vec2 tile;in float wrong,hit,fog;out vec4 o;
void main(){vec2 q=gl_PointCoord;vec3 c=texture(atlas,(tile+mix(vec2(.03),vec2(.97),q))/vec2(${COLS}.,rows)).rgb;c=pow(c,vec3(.8))*1.25*(1.-fog);
float e=max(abs(q.x-.5),abs(q.y-.5));if(only>.5&&wrong<.5&&hit<.5)c*=.2;if(only>.5&&wrong>.5&&e>.45)c=vec3(1.,.353,.165);if(hit>.5&&e>.43)c=vec3(1.);o=vec4(c,1);}`;
let gl, U = {}, L, P, cur = 0, playing = true, last = 0, base = 0, yaw = 0, pit = .16, dist, home, at = [0, 0, 0], goal = null, only = 0, pick = -1, clock = 0, bufs, loaded = -1, recall, core, W = 1, H = 1, str = [1, 1], half, mids, onscreen = true, tidy = 0, middle;
const spots = NAMES.map(() => ({ on: false }));

function program() {
  const p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) { const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(h)); gl.attachShader(p, h); }
  ['a', 'b', 'id', 'bad'].forEach((n, i) => gl.bindAttribLocation(p, i, n)); gl.linkProgram(p); gl.useProgram(p);
  for (const n of ['t', 'yaw', 'pit', 'dist', 'asp', 'h', 'only', 'pick', 'rows', 'at', 'str']) U[n] = gl.getUniformLocation(p, n);
}
function fill(i, data, size, type, norm) { gl.bindBuffer(gl.ARRAY_BUFFER, bufs[i]); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); gl.vertexAttribPointer(i, size, type, norm, 0, 0); }

// Fit the finished layout to the space there is. UMAP's axes mean nothing, so stretching one is fair.
function fit() {
  const r = $('view').getBoundingClientRect(); W = Math.max(1, r.width); H = Math.max(1, r.height); const asp = W / H;
  const [ex, ey] = half; str = asp > ex / ey ? [Math.min(2.2, asp * ey / ex * .92), 1] : [1, Math.min(1.8, ex / asp / ey * .85)];
  middle = [mids[0] * str[0], mids[1] * str[1], mids[2]];
  const keep = [yaw, pit, dist, at]; pit = .16; at = middle; home = 2;   // step back until every photo fits, at both ends of the sway
  const out = () => [-.42, 0, .42].some(v => { yaw = v; for (let i = 0; i < N; i += 3) { const [x, y, w] = project(where(i, LAST - 1, 1)); if (w < .3 || x < 14 || x > W - 14 || y < 18 || y > H - 22) return true; } return false; });
  for (dist = home; dist < 12 && out(); dist += .1); home = dist; [yaw, pit, dist, at] = keep; if (pick < 0) { dist = home; at = middle.slice(); goal = null; }
}
function segment(k) {   // load the two snapshots we're between, and which photos are wrong at the nearer one
  const near = Math.round(cur), key = k * 100 + near; if (key === loaded) return; loaded = key;
  fill(0, L.subarray(k * N * 3, (k + 1) * N * 3), 3, gl.SHORT, true); fill(1, L.subarray((k + 1) * N * 3, (k + 2) * N * 3), 3, gl.SHORT, true);
  fill(3, Float32Array.from({ length: N }, (_, i) => P[near * N + i] !== R.label[i]), 1, gl.FLOAT, false);
  $('right').textContent = num(R.right[near]); $('step').textContent = near ? `Training step ${num(R.steps[near])} of ${num(R.steps[LAST])}` : 'Before training';
}
function where(i, k, f) { const m = f * f * (3 - 2 * f), g = d => { const a = L[(k * N + i) * 3 + d]; return (a + (L[((k + 1) * N + i) * 3 + d] - a) * m) / 32767; }; return [g(0) * str[0], g(1) * str[1], g(2)]; }
function project(q) { let x = q[0] - at[0], y = q[1] - at[1], z = q[2] - at[2], c = Math.cos(yaw), s = Math.sin(yaw), u = c * x + s * z; z = -s * x + c * z; x = u; c = Math.cos(pit); s = Math.sin(pit); u = c * y - s * z; z = s * y + c * z; y = u; const w = dist - z; return [(x * FOCAL * H / W / w * .5 + .5) * W, (.5 - y * FOCAL / w * .5) * H, w]; }

// Put each land type's name in empty space beside its photos, with a line to the nearest one.
function place(k, f) {
  const C = 10, gw = Math.ceil(W / C), gh = Math.ceil(H / C), full = new Uint8Array(gw * gh), front = new Float32Array(gw * gh).fill(1e9), zs = new Float32Array(N), near = Math.round(cur), xs = new Float32Array(N), ys = new Float32Array(N), mid = NAMES.map(() => [[], []]);
  for (let i = 0; i < N; i++) {
    const [x, y, w] = project(where(i, k, f)); xs[i] = w > .05 ? x : -1e4; ys[i] = y; zs[i] = w; if (w < .05) continue; const s = SIZE * FOCAL * H / w / 2 + 3;
    for (let a = Math.max(0, Math.floor((x - s) / C)); a <= Math.min(gw - 1, (x + s) / C); a++) for (let b = Math.max(0, Math.floor((y - s) / C)); b <= Math.min(gh - 1, (y + s) / C); b++) { full[b * gw + a] = 1; front[b * gw + a] = Math.min(front[b * gw + a], w); }
    mid[R.label[i]][0].push(x); mid[R.label[i]][1].push(y);
  }
  const used = [[W - 130, H - 62, 130, 62]], wires = [], med = v => v.sort((a, b) => a - b)[v.length >> 1];
  if (pick >= 0) { const [x, y, z] = project(where(pick, k, f)), s = SIZE * 2.7 * FOCAL * H / z / 2; used.push([x - s, y - s, 2 * s, 2 * s]); }
  const free = (x, y, w, h) => { if (x < 12 || y < 4 || x + w > W - 12 || y + h > H - 4) return false; for (const u of used) if (x < u[0] + u[2] + 8 && x + w + 8 > u[0] && y < u[1] + u[3] + 4 && y + h + 4 > u[1]) return false; for (let a = Math.floor(x / C); a <= (x + w) / C; a++) for (let b = Math.floor(y / C); b <= (y + h) / C; b++) if (full[b * gw + a]) return false; return true; };
  const hits = ([x1, y1, x2, y2], [x, y, w, h]) => { for (let q = 0; q <= 12; q++) { const u = x1 + (x2 - x1) * q / 12, v = y1 + (y2 - y1) * q / 12; if (u > x - 4 && u < x + w + 4 && v > y - 2 && v < y + h + 2) return true; } return false; };
  NAMES.forEach((_, c) => {
    const S = spots[c], e = $('labels').children[c], w = e.offsetWidth, h = e.offsetHeight; if (recall[near][c] < .7 || !mid[c][0].length) { S.on = false; return; }
    const own = []; for (const i of core[near][c]) { const a = Math.floor(xs[i] / C), b = Math.floor(ys[i] / C); if (a >= 0 && b >= 0 && a < gw && b < gh && zs[i] < front[b * gw + a] + .06) own.push(i); }   // in the thick of the group, and not hidden
    if (!own.length) { S.on = false; return; }
    const cx = med(mid[c][0]), cy = med(mid[c][1]); let best = null;
    for (let a = 0; a < 24; a++) for (let r = 10; r < 330; r += 8) {
      const an = a / 24 * 6.2832, x = cx + Math.cos(an) * (r + w / 2) - w / 2, y = cy + Math.sin(an) * (r + h / 2) - h / 2; if (!free(x, y, w, h)) continue;
      let d = 1e9, to = -1; for (const i of own) { const u = Math.max(x, Math.min(x + w, xs[i])) - xs[i], v = Math.max(y, Math.min(y + h, ys[i])) - ys[i], q = u * u + v * v; if (q < d) { d = q; to = i; } }
      d = Math.sqrt(d); const wire = [Math.max(x, Math.min(x + w, xs[to])), Math.max(y, Math.min(y + h, ys[to])), xs[to], ys[to]], box = [x, y, w, h];
      if (d < 110 && !used.some(u => hits(wire, u)) && !wires.some(u => hits(u, box))) { const score = d - (S.on && S.a === a ? 30 : 0); if (!best || score < best.score) best = { score, x, y, a, to, wire, box }; break; }
    }
    if (!best) { S.on = false; return; } used.push(best.box); wires.push(best.wire);
    if (!S.on || Math.hypot(S.x - best.x, S.y - best.y) > 70) { S.x = best.x; S.y = best.y; } Object.assign(S, { on: true, tx: best.x, ty: best.y, a: best.a, to: best.to, w, h });
  });
}
function draw(k, f, dt) {
  spots.forEach((S, c) => {
    const e = $('labels').children[c], l = $('lines').children[c]; e.style.opacity = S.on ? 1 : 0; if (!S.on) { l.style.opacity = 0; return; }
    const m = Math.min(1, dt * 7); S.x += (S.tx - S.x) * m; S.y += (S.ty - S.y) * m; e.style.transform = `translate(${S.x}px,${S.y}px)`;
    const [px, py] = project(where(S.to, k, f)), x = Math.max(S.x - 3, Math.min(S.x + S.w + 3, px)), y = Math.max(S.y, Math.min(S.y + S.h, py)); l.style.opacity = Math.hypot(px - x, py - y) > 8 ? 1 : 0;
    for (const [n, v] of [['x1', x], ['y1', y], ['x2', px], ['y2', py]]) l.setAttribute(n, v.toFixed(1));
  });
}
function frame(now) {
  requestAnimationFrame(frame); const dt = Math.min(.05, (now - last) / 1000); last = now; if (!onscreen) return;
  if (playing) { cur = Math.min(LAST, cur + dt * .8); $('t').value = cur; if (cur >= LAST) { playing = false; $('play').textContent = 'Replay'; document.body.dataset.done = 1; } }
  if (!still && pick < 0) clock += dt; yaw = base + Math.sin(clock * .32) * .42;
  if (goal) { const m = Math.min(1, dt * 5); at = at.map((v, d) => v + (goal.at[d] - v) * m); dist += (goal.dist - dist) * m; if (Math.abs(goal.dist - dist) < .002) goal = null; }
  const c = gl.canvas, d = Math.min(2, devicePixelRatio), w = Math.round(W * d), h = Math.round(H * d); if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const k = Math.min(LAST - 1, Math.floor(cur)), f = cur - k; segment(k); gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  for (const [n, v] of Object.entries({ t: f, yaw, pit, dist, asp: w / h, h, only, pick, rows: Math.ceil(N / COLS) })) gl.uniform1f(U[n], v); gl.uniform3f(U.at, ...at); gl.uniform2f(U.str, ...str); gl.drawArrays(gl.POINTS, 0, N);
  if (now > tidy) { tidy = now + 160; place(k, f); } draw(k, f, dt);
}
function hitTest(x, y) {
  const k = Math.min(LAST - 1, Math.floor(cur)), f = cur - k, near = Math.round(cur); let best = -1, bz = 1e9;
  for (let i = 0; i < N; i++) { if (only && P[near * N + i] === R.label[i]) continue; const [X, Y, w] = project(where(i, k, f)); if (w < .05 || w > bz) continue; const s = Math.max(6, SIZE * (1 + only * .7) * FOCAL * H / w / 2 + 2); if (Math.abs(X - x) < s && Math.abs(Y - y) < s) { best = i; bz = w; } }
  return best;
}
function hands() {
  const c = $('gl'), pts = new Map(); let moved = 0, gap = 0;
  c.onpointerdown = e => { c.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.offsetX, e.offsetY]); if (pts.size === 1) moved = 0; gap = 0; };
  c.onpointermove = e => { const q = pts.get(e.pointerId); if (!q) return; const dx = e.offsetX - q[0], dy = e.offsetY - q[1]; pts.set(e.pointerId, [e.offsetX, e.offsetY]); moved += Math.abs(dx) + Math.abs(dy); if (pts.size === 2) { const [a, b] = [...pts.values()], g = Math.hypot(a[0] - b[0], a[1] - b[1]); if (gap) zoom(gap / g); gap = g; } else { base += dx * .006; pit = Math.max(-1.3, Math.min(1.3, pit + dy * .006)); } };
  c.onpointerup = e => { pts.delete(e.pointerId); gap = 0; if (moved < 7) { const i = hitTest(e.offsetX, e.offsetY); if (i >= 0) open(i); } }; c.onpointercancel = e => pts.delete(e.pointerId);
  c.addEventListener('wheel', e => { if (!e.ctrlKey && !e.metaKey) return; e.preventDefault(); zoom(Math.exp(e.deltaY * .006)); }, { passive: false });   // a plain wheel scrolls the page
  $('in').onclick = () => { goal = { at: goal?.at || at, dist: Math.max(.6, (goal?.dist || dist) * .72) }; }; $('out').onclick = () => { const d = Math.min(home, (goal?.dist || dist) / .72); goal = { at: d > home * .8 ? middle : at, dist: d }; };
  $('t').oninput = e => { playing = false; cur = +e.target.value; $('play').textContent = cur >= LAST ? 'Replay' : 'Play'; };
  $('play').onclick = () => { if (playing) { playing = false; $('play').textContent = 'Play'; return; } if (cur >= LAST) { cur = 0; if (pick >= 0) shut(); else goal = { at: middle, dist: home }; } playing = true; $('play').textContent = 'Pause'; };
  $('wrong').onclick = () => { only = only ? 0 : 1; $('wrong').setAttribute('aria-pressed', !!only); $('any').textContent = only ? 'Open a mistake' : 'Open a photo'; };
  $('any').onclick = () => { if (only) { playing = false; cur = LAST; $('t').value = cur; $('play').textContent = 'Replay'; } const o = R.label.map((l, i) => i).filter(i => !only || P[LAST * N + i] !== R.label[i]); open(o[Math.floor(Math.random() * o.length)]); };
  $('close').onclick = () => { shut(); $('any').focus({ preventScroll: true }); };
  const zoom = f => { goal = null; dist = Math.max(.6, Math.min(home * 1.3, dist * f)); };
}

/* ---------- one photo, read live ---------- */
let session, loading, files, result, shown = 0;
const packs = new Map();
function script(src) { return new Promise((ok, no) => document.head.append(el('script', { src, onload: ok, onerror: () => no(Error(src + ' didn’t load')) }))); }
async function model() {
  await script('ort/ort.wasm.min.js'); ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
  session = await ort.InferenceSession.create('model.onnx', { executionProviders: ['wasm'] });
}
async function original(i) {   // the untouched EuroSAT JPEG
  files ||= await (await fetch('scene/photos.json')).json(); const k = Math.floor(i / files.pack);
  if (!packs.has(k)) packs.set(k, fetch(`scene/photos/${k}.bin`).then(r => { if (!r.ok) throw Error('photo didn’t load'); return r.arrayBuffer(); }));
  const buf = await packs.get(k); let s = 0; for (let j = k * files.pack; j < i; j++) s += files.bytes[j];
  return createImageBitmap(new Blob([new Uint8Array(buf, s, files.bytes[i])], { type: 'image/jpeg' }), { colorSpaceConversion: 'none' });
}
async function read(i) {
  const c = el('canvas', { width: 64, height: 64 }), g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(await original(i), 0, 0);
  const d = g.getImageData(0, 0, 64, 64).data, x = new Float32Array(12288); for (let p = 0; p < 4096; p++) for (let ch = 0; ch < 3; ch++) x[ch * 4096 + p] = d[p * 4 + ch];
  if (pick === i) { const q = $('photo').getContext('2d'); q.imageSmoothingQuality = 'high'; q.drawImage(c, 0, 0, 512, 512); }
  await (loading ||= model().catch(e => { loading = null; throw e; }));
  const t0 = performance.now(), out = await session.run({ pixels: new ort.Tensor('float32', x, [1, 3, 64, 64]) }), ms = performance.now() - t0;
  const s = Array.from(out.scores.data, v => v / D.shipped.temperature), top = Math.max(...s), e = s.map(v => Math.exp(v - top)), sum = e.reduce((a, b) => a + b);
  return { p: e.map(v => v / sum), map: Float32Array.from(out.map.data), w: out.map.dims[3], ms };
}
async function open(i) {
  const first = pick < 0; pick = i; const k = Math.min(LAST - 1, Math.floor(cur));
  $('panel').hidden = false; $('stage').classList.add('open'); fit(); goal = { at: where(i, k, cur - k), dist: Math.min(dist, home * .5) }; $('which').textContent = `Photo ${num(i + 1)}, 640 m across`; $('heat').getContext('2d').clearRect(0, 0, 512, 512); $('photo').getContext('2d').clearRect(0, 0, 512, 512);
  $('answer').textContent = session ? '' : 'Loading the model'; $('verdict').textContent = session ? '' : 'It runs on your device, so the first photo takes a moment.'; $('classes').replaceChildren(); $('speed').textContent = ''; history(i);
  if (first && innerWidth <= 800) $('panel').scrollIntoView({ behavior: still ? 'auto' : 'smooth', block: 'start' });
  try { const r = await read(i); if (pick !== i) return; result = r; shown = r.p.indexOf(Math.max(...r.p)); report(i); bars(); heat(); }
  catch (e) { console.error(e); if (pick === i) { $('answer').textContent = 'The model didn’t load'; $('verdict').textContent = 'Check your connection, then select the photo again.'; } }
}
function shut() { pick = -1; $('panel').hidden = true; $('stage').classList.remove('open'); fit(); }
function report(i) {
  const best = result.p.indexOf(Math.max(...result.p)), t = R.label[i]; $('answer').textContent = `${NAMES[best]}, ${pct(result.p[best])} sure`;
  $('verdict').replaceChildren(...(best === t ? ['Right. EuroSAT has the same label.'] : [el('b', { textContent: 'Wrong.' }), ` EuroSAT labels it ${low(t)}.`])); $('speed').textContent = `Read on your device in ${Math.max(1, Math.round(result.ms))} ms.`;
}
function bars() {
  $('classes').replaceChildren(...result.p.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 4).map(([p, i]) => {
    const bar = el('i'); bar.style.width = pct(p, 1); const b = el('button', { className: 'cls', type: 'button', onclick: () => { shown = i; bars(); heat(); $('classes').querySelector('[aria-pressed=true]').focus(); } }, el('span', { textContent: NAMES[i] }), el('span', {}, bar), el('b', { textContent: p < .01 ? '<1%' : pct(p) }));
    b.setAttribute('aria-pressed', i === shown); return b;
  }));
}
function heat() {   // evidence for this land type compared with the average type, region by region
  const w = result.w, n = w * w, v = Array.from({ length: n }, (_, r) => { let m = 0; for (let c = 0; c < 10; c++) m += result.map[c * n + r]; return result.map[shown * n + r] - m / 10; });
  const lo = Math.min(...v), hi = Math.max(...v), small = el('canvas', { width: w, height: w }), g = small.getContext('2d'), im = g.createImageData(w, w);
  v.forEach((s, r) => im.data.set([255, 90, 42, 200 * Math.pow((s - lo) / (hi - lo || 1), 2.4)], r * 4)); g.putImageData(im, 0, 0);
  const h = $('heat').getContext('2d'); h.clearRect(0, 0, 512, 512); h.imageSmoothingQuality = 'high'; h.drawImage(small, 0, 0, 512, 512); $('heatname').textContent = `Show where it saw ${low(shown)}`;
}
function history(i) {   // what it answered at each saved moment, listing only the changes
  const rows = []; R.steps.forEach((s, k) => { const p = P[k * N + i]; if (!rows.length || rows.at(-1)[1] !== p) rows.push([s, p]); });
  $('past').replaceChildren(el('h3', { textContent: 'Its answer during training' }), el('ol', {}, ...rows.map(([s, p]) => el('li', {}, el('span', { textContent: s ? `From step ${num(s)}` : 'Before training' }), el('span', { textContent: NAMES[p] })))));
}

/* ---------- results ---------- */
function row(name, v, on, tip) { const i = el('i'); i.style.width = pct(v, 2); return el('div', { className: 'row' + (on ? ' on' : ''), title: tip || '' }, el('span', { textContent: name }), el('span', {}, i), el('b', { textContent: pct(v, 1) })); }
function results() {
  const s = D.shipped, test = D.phase === 'test', kind = test ? 'test' : 'validation', right = Math.round(s.accuracy * D.images); $('draft').hidden = test; $('acc').textContent = pct(s.accuracy, 1);
  $('acctext').textContent = `It got ${num(right)} of ${num(D.images)} ${kind} photos right, all from regions it never trained on. ` + (test ? 'The test ran once, after every choice was fixed. The 3D view shows a separate set, the validation photos. It scored higher there, probably because those photos helped choose the model and lie closer to its training region.' : 'These photos also helped choose the model, so the final test may come out lower.');
  $('compare').replaceChildren(row('Colour only', D.compare.colour_baseline.accuracy), row('Small, from scratch', D.compare.small_cnn.accuracy), row('This model, 4 MB', s.accuracy, true), row('Larger model, 12 MB', D.compare.large.accuracy), ...(test ? [row('Random split', D.random_split.accuracy)] : []));
  $('comparenote').textContent = 'Colour only is a simple statistical model that sees the mix of colours, not shapes.' + (test ? ' Random split is this model’s recipe tested the usual way, with training and test photos mixed across the same places.' : '');
  $('recall').replaceChildren(...s.recall.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).map(([v, i]) => { const n = s.confusion[i].reduce((a, b) => a + b); return row(NAMES[i], v, false, `${num(s.confusion[i][i])} of ${num(n)} photos`); }));
  const pairs = []; s.confusion.forEach((r, i) => r.forEach((n, j) => { if (i !== j) pairs.push([n, i, j]); })); pairs.sort((a, b) => b[0] - a[0]);
  $('pairs').textContent = 'Most common mix-ups: ' + pairs.slice(0, 3).map(([n, i, j]) => `${low(i)} read as ${low(j)} (${n})`).join(', ') + '.';
  new ResizeObserver(calibration).observe($('calib').parentElement);
}
function calibration() {
  const s = $('calib'), w = s.clientWidth, h = 300, l = 44, X = v => l + v * (w - l - 14), Y = v => 12 + (1 - v) * (h - 56), ns = 'http://www.w3.org/2000/svg'; s.setAttribute('height', h); s.replaceChildren();
  const add = (t, a, text) => { const e = document.createElementNS(ns, t); for (const k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; s.append(e); return e; };
  for (const v of [0, .5, 1]) { add('line', { x1: X(0), x2: X(1), y1: Y(v), y2: Y(v), stroke: '#262626' }); add('text', { x: l - 10, y: Y(v) + 4, 'text-anchor': 'end' }, pct(v)); add('text', { x: X(v), y: h - 24, 'text-anchor': v === 1 ? 'end' : v ? 'middle' : 'start' }, pct(v)); }
  add('text', { x: X(.5), y: h - 4, 'text-anchor': 'middle' }, 'How sure it said it was'); add('line', { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: '#6b6b6b', 'stroke-dasharray': '3 4' });
  const r = D.shipped.reliability, rest = 'Height is how often it was right. Dots below the dashed line mean it was too sure of itself. Faint dots rest on fewer than 30 photos.'; $('calibsay').textContent = rest;
  add('polyline', { points: r.filter(q => q.n >= 30).map(q => `${X(q.confidence)},${Y(q.accuracy)}`).join(' '), fill: 'none', stroke: '#ededed', 'stroke-width': 2 });
  for (const q of r) { const say = () => { $('calibsay').textContent = `${pct(q.confidence)} sure on average, right ${pct(q.accuracy, 1)} of the time, across ${num(q.n)} photos.`; }, back = () => { $('calibsay').textContent = rest; }; add('circle', { cx: X(q.confidence), cy: Y(q.accuracy), r: 5, fill: q.n < 30 ? '#6b6b6b' : '#ededed', stroke: '#000', 'stroke-width': 2 }); const c = add('circle', { cx: X(q.confidence), cy: Y(q.accuracy), r: 14, fill: 'transparent', tabindex: 0, role: 'img', 'aria-label': `${pct(q.confidence)} sure, right ${pct(q.accuracy, 1)}, ${q.n} photos` }); c.onpointerenter = c.onfocus = say; c.onpointerleave = c.onblur = back; }
}

/* ---------- start ---------- */
async function start() {
  D = await (await fetch('data.json')).json(); results();
  const bin = async u => (await fetch(u)).arrayBuffer(), atlas = new Image(); atlas.src = 'scene/atlas.jpg';
  [R, L, P] = await Promise.all([fetch('scene/replay.json').then(r => r.json()), bin('scene/layout.bin').then(b => new Int16Array(b)), bin('scene/preds.bin').then(b => new Uint8Array(b)), atlas.decode()]);
  N = R.label.length; LAST = R.steps.length - 1; $('t').max = LAST;
  const count = Array(10).fill(0); R.label.forEach(l => count[l]++); recall = R.steps.map((_, k) => { const r = Array(10).fill(0); R.label.forEach((l, i) => { if (P[k * N + i] === l) r[l]++; }); return r.map((v, c) => v / count[c]); });
  core = R.steps.map((_, k) => NAMES.map((_, c) => {   // the 70% of a land type's photos nearest its middle, so names don't point at strays
    const own = []; R.label.forEach((l, i) => { if (l === c && P[k * N + i] === c) own.push(i); }); const at = (i, d) => L[(k * N + i) * 3 + d], m = [0, 1, 2].map(d => own.map(i => at(i, d)).sort((a, b) => a - b)[own.length >> 1]);
    return own.map(i => [Math.hypot(at(i, 0) - m[0], at(i, 1) - m[1], at(i, 2) - m[2]), i]).sort((a, b) => a[0] - b[0]).slice(0, Math.ceil(own.length * .7)).map(q => q[1]);
  }));
  const ends = [0, 1, 2].map(d => { const v = Array.from({ length: N }, (_, i) => L[(LAST * N + i) * 3 + d] / 32767).sort((a, b) => a - b); return [v[Math.floor(N * .003)], v[Math.floor(N * .997)]]; });
  half = ends.map(([a, b]) => (b - a) / 2); mids = ends.map(([a, b]) => (a + b) / 2);
  $('labels').append(...NAMES.map(n => el('div', { textContent: n }))); $('lines').append(...NAMES.map(() => document.createElementNS('http://www.w3.org/2000/svg', 'line')));
  gl = $('gl').getContext('webgl2', { antialias: false, powerPreference: 'high-performance' }); if (!gl) throw Error('WebGL 2 is missing');
  program(); gl.enable(gl.DEPTH_TEST); bufs = [0, 1, 2, 3].map(i => { gl.enableVertexAttribArray(i); return gl.createBuffer(); }); fill(2, Float32Array.from({ length: N }, (_, i) => i), 1, gl.FLOAT, false);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, atlas); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  fit(); new ResizeObserver(fit).observe($('view')); new IntersectionObserver(e => { onscreen = e[0].isIntersecting; }).observe($('view')); hands();
  $('showheat').onchange = e => { $('heat').style.opacity = e.target.checked ? 1 : 0; };
  if (still) { playing = false; cur = LAST; $('t').value = cur; $('play').textContent = 'Replay'; }
  requestAnimationFrame(t => { last = t; frame(t); document.body.dataset.ready = 1; });
}
start().catch(e => { console.error(e); $('step').textContent = 'The 3D view needs a browser with WebGL 2.'; });
