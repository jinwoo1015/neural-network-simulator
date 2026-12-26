const { ConvNet, LSTM, Autoencoder, trainBatch, digits, average, load } = NN;
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const all = digits(MNIST), trainSet = all.slice(0, 2500), testSet = all.slice(2500), meanDigit = average(trainSet);
const batchOf = make => Array.from({ length: 16 }, make);
const maxOf = a => a.reduce((m, v) => Math.max(m, v), -Infinity);
const maxAbs = a => a.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-6);
const fmt = v => { const s = Math.abs(v).toFixed(2); return (v < 0 && s !== '0.00' ? '−' : '') + s; };

// ---------- One color scale for the whole app: blue below zero, white at zero, orange above ----------
const RGB = Array.from({ length: 201 }, (_, k) => {
  const v = k / 100 - 1, end = v < 0 ? [23, 85, 159] : [201, 58, 6], m = Math.abs(v) ** 0.8;
  return [249, 251, 252].map((c, j) => Math.round(c + (end[j] - c) * m));
});
const shade = v => Math.round(Math.max(-1, Math.min(1, v || 0)) * 100) + 100;
const css = v => `rgb(${RGB[shade(v)]})`;
const inkOn = v => Math.abs(v) > 0.5 ? '#fff' : '#14242b';
$('#key i').style.background = `linear-gradient(90deg, ${css(-1)}, ${css(-0.5)}, ${css(0)}, ${css(0.5)}, ${css(1)})`;

function paint(canvas, vals, width, scale = 1) {
  const height = vals.length / width, ctx = canvas.getContext('2d'), img = new ImageData(width, height);
  vals.forEach((v, k) => img.data.set([...RGB[shade(v / scale)], 255], k * 4));
  canvas.width = width;
  canvas.height = height;
  ctx.putImageData(img, 0, 0);
}

// ---------- Pieces of the explanation panel ----------
let pictures = []; // canvases in the panel can only be painted once its HTML is in place
function picture(vals, width, scale, caption) {
  pictures.push([vals, width, scale]);
  return `<figure><canvas class="pic"></canvas><figcaption>${caption}</figcaption></figure>`;
}
function cells(vals, cols, scale, { mini, hot } = {}) {
  return `<div class="cells${mini ? ' mini' : ''}" style="grid-template-columns:repeat(${cols},auto)">` + Array.from(vals, (v, k) =>
    `<i${k === hot ? ' class="hot"' : ''} title="${fmt(v)}" style="background:${css(v / scale)};color:${inkOn(v / scale)}">${mini ? '' : fmt(v)}</i>`).join('') + '</div>';
}
const matrix = (vals, scale, caption) => `<figure class="mat">${cells(vals, 3, scale)}<figcaption>${caption}</figcaption></figure>`;

// Weighted sum as a table. Shows the 6 terms that matter most and folds the rest into one row.
function sumTable(terms, bias, heads = ['Value', 'Weight']) {
  terms = terms.map(t => ({ ...t, p: t.x * t.w })).sort((a, b) => Math.abs(b.p) - Math.abs(a.p));
  const top = terms.slice(0, 6), rest = terms.slice(6);
  const rows = top.map(t => [t.name, fmt(t.x), fmt(t.w), t.p]);
  if (rest.length) rows.push([`${rest.length} smaller terms`, '', '', rest.reduce((s, t) => s + t.p, 0)]);
  if (bias !== undefined) rows.push(['Bias', '', '', bias]);
  const scale = maxAbs(rows.map(r => r[3])), total = rows.reduce((s, r) => s + r[3], 0);
  return `<table><tr><th>From</th><th>${heads[0]}</th><th>× ${heads[1]}</th><th>=</th><th></th></tr>` + rows.map(([name, x, w, p]) =>
    `<tr><td>${name}</td><td>${x}</td><td>${w}</td><td>${fmt(p)}</td><td class="bar"><i style="width:${Math.abs(p) / scale * 64}px;background:${css(p < 0 ? -1 : 1)}"></i></td></tr>`).join('') +
    `<tr class="total"><td>Sum</td><td></td><td></td><td>${fmt(total)}</td><td></td></tr></table>`;
}

const ACT = {
  ReLU: [v => Math.max(0, v), 0, 4, 'ReLU keeps positive sums and turns negative ones into 0.'],
  sigmoid: [v => 1 / (1 + Math.exp(-v)), 0, 1, 'Sigmoid squeezes any sum into 0 to 1.'],
  tanh: [Math.tanh, -1, 1, 'Tanh squeezes any sum into −1 to 1.'],
};
function activation(kind, z) {
  const [f, lo, hi, note] = ACT[kind], X = v => 60 + Math.max(-4, Math.min(4, v)) * 14, Y = v => 64 - (Math.min(hi, v) - lo) / (hi - lo) * 56;
  const curve = Array.from({ length: 41 }, (_, k) => k / 5 - 4).map(v => `${X(v)} ${Y(f(v))}`).join('L');
  return `<div class="act"><svg viewBox="0 0 120 72" aria-hidden="true"><line x1="4" x2="116" y1="${Y(0)}" y2="${Y(0)}"/><line x1="60" x2="60" y1="4" y2="68"/>
    <path d="M${curve}"/><circle cx="${X(z)}" cy="${Y(f(z))}" r="5"/></svg>
    <div><div class="num">${kind}(${fmt(z)}) = ${fmt(f(z))}</div><p class="soft">${note}</p></div></div>`;
}

function explain({ title, where, value, scale = 1, what, how }) {
  $('#why').innerHTML = `<div><div><h2>${title}</h2><p class="soft">${where}</p></div>
    <div class="big"><i style="background:${css(value / scale)}"></i>${fmt(value)}</div><p>${what}</p></div>` + (how ? `<div class="how"><h3>How this number is made</h3>${how}</div>` : '');
  $$('#why canvas').forEach((c, k) => paint(c, ...pictures[k]));
  pictures = [];
}

// ---------- 3D view: every cube is one neuron, its color is its value, its height is how strong it is ----------
const view = new THREE.WebGLRenderer({ antialias: true });
view.setPixelRatio(Math.min(devicePixelRatio, 2));
$('#net').prepend(view.domElement);
const camera = new THREE.PerspectiveCamera(26, 2, 1, 2000);
const orbit = new THREE.OrbitControls(camera, view.domElement);
Object.assign(orbit, { enableZoom: false, enablePan: false, minAzimuthAngle: -1.1, maxAzimuthAngle: 1.1, minPolarAngle: 0.6, maxPolarAngle: 2.2 });
orbit.addEventListener('change', () => net3d && net3d.draw());
if (matchMedia('(pointer: coarse)').matches) { // on touch, let a swipe scroll the page
  orbit.enabled = false;
  view.domElement.style.touchAction = 'auto';
}
const three = RGB.map(c => new THREE.Color().setRGB(...c.map(v => v / 255), THREE.SRGBColorSpace));
let net3d;

const cube = new THREE.BoxGeometry(0.9, 0.9, 1).translate(0, 0, 0.5);
{ // darken the sides so height reads, while front faces keep the exact scale color
  const n = cube.attributes.normal, tone = [];
  for (let k = 0; k < n.count; k++) { const t = n.getZ(k) > 0 ? 1 : n.getY(k) > 0 ? 0.8 : n.getY(k) < 0 ? 0.5 : 0.62; tone.push(t, t, t); }
  cube.setAttribute('color', new THREE.Float32BufferAttribute(tone, 3));
}

// layers: { name, sub, maps, side: [rows, cols], perRow, size, get() -> values, fixed?: true to skip rescaling }
class Net3D {
  constructor(model, layers) {
    this.model = model;
    this.layers = layers;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#dde5e8');
    this.pos = [];
    let x = 0, tall = 0;
    for (const L of layers) {
      const [R, C] = L.side, gap = L.maps > 1 ? 2 : 0, down = Math.ceil(L.maps / L.perRow);
      const w = L.perRow * C * L.size + (L.perRow - 1) * gap, h = down * R * L.size + (down - 1) * gap;
      L.first = this.pos.length;
      for (let m = 0; m < L.maps; m++) for (let r = 0; r < R; r++) for (let c = 0; c < C; c++)
        this.pos.push([x + (m % L.perRow) * (C * L.size + gap) + (c + 0.5) * L.size, h / 2 - (m / L.perRow | 0) * (R * L.size + gap) - (r + 0.5) * L.size, L.size]);
      L.count = this.pos.length - L.first;
      L.mid = x + w / 2;
      x += w + model.gap;
      tall = Math.max(tall, h);
    }
    this.size = [x - model.gap, tall];
    for (const p of this.pos) p[0] -= this.size[0] / 2;
    for (const L of layers) L.mid -= this.size[0] / 2;

    this.mesh = new THREE.InstancedMesh(cube, new THREE.MeshBasicMaterial({ vertexColors: true }), this.pos.length);
    this.plates = new THREE.InstancedMesh(cube, new THREE.MeshBasicMaterial({ color: '#14242b' }), 80);
    this.lines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ vertexColors: true, transparent: true }));
    for (const o of [this.mesh, this.plates, this.lines]) { o.frustumCulled = false; this.scene.add(o); }

    this.tags = layers.map((L, k) => {
      const b = document.createElement('button');
      b.className = 'tag';
      b.innerHTML = `${L.name}<small>${L.sub}</small>`;
      b.onclick = () => { model.sel = [k, model.start(k)]; show(); };
      return b;
    });
    this.names = (model.outNames || []).map(t => Object.assign(document.createElement('span'), { className: 'cls', textContent: t }));
  }
  // A lesson step can show only some layers, and only one map of the last one.
  shown(li, k) {
    const f = this.focus, [R, C] = this.layers[li].side;
    return !f || (li >= f[0] && li <= f[1] && (f[2] === undefined || li < f[1] || (k / (R * C) | 0) === f[2]));
  }
  update() {
    const m = new THREE.Matrix4();
    this.height = [];
    for (const L of this.layers) {
      const vals = L.get(), scale = L.fixed ? 1 : maxAbs(vals);
      L.scale = scale;
      for (let k = 0; k < L.count; k++) {
        const [x, y, s] = this.pos[L.first + k], v = vals[k] / scale, z = s * (0.25 + 1.6 * Math.min(1, Math.abs(v)));
        this.height.push(z);
        if (this.shown(this.layers.indexOf(L), k)) m.makeScale(s, s, z).setPosition(x, y, 0);
        else m.makeScale(1e-3, 1e-3, 1e-3).setPosition(0, 0, -1500);
        this.mesh.setMatrixAt(L.first + k, m);
        this.mesh.setColorAt(L.first + k, three[shade(v)]);
      }
    }
    this.mesh.instanceMatrix.needsUpdate = this.mesh.instanceColor.needsUpdate = true;

    // Dark plates behind the chosen neuron and the neurons it reads, and a line for each input.
    const [li, idx] = this.model.sel, L = this.layers[li], at = L.first + idx, [sx, sy] = this.pos[at];
    const src = li && this.shown(li - 1, 0) ? this.model.sources(li, idx) : [], from = li ? this.layers[li - 1].first : 0, strongest = maxAbs(src.map(s => s[1]));
    const plated = [at, ...(src.length <= 72 ? src.map(s => from + s[0]) : [])];
    plated.forEach((k, n) => { const [x, y, s] = this.pos[k]; this.plates.setMatrixAt(n, m.makeScale(s * 1.35, s * 1.35, s * 0.2).setPosition(x, y, -0.05)); });
    this.plates.count = plated.length;
    this.plates.instanceMatrix.needsUpdate = true;
    const p = [], c = [];
    for (const [k, amount] of src) {
      const [x, y] = this.pos[from + k], { r, g, b } = three[amount < 0 ? 0 : 200], a = 0.1 + 0.9 * Math.abs(amount) / strongest;
      p.push(x, y, this.height[from + k], sx, sy, this.height[at]);
      c.push(r, g, b, a, r, g, b, a);
    }
    this.lines.geometry.dispose();
    this.lines.geometry = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(p, 3)).setAttribute('color', new THREE.Float32BufferAttribute(c, 4));
    this.tags.forEach((t, k) => t.setAttribute('aria-pressed', k === li));
    this.draw();
  }
  fit(glide) {
    const { clientWidth: w, clientHeight: h } = $('#net'), t = Math.tan(camera.fov / 2 * Math.PI / 180);
    if (!w) return;
    view.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    const b = [Infinity, -Infinity, Infinity, -Infinity];
    this.layers.forEach((L, li) => { for (let k = 0; k < L.count; k++) if (this.shown(li, k)) {
      const [x, y, s] = this.pos[L.first + k];
      b[0] = Math.min(b[0], x - s / 2); b[1] = Math.max(b[1], x + s / 2); b[2] = Math.min(b[2], y - s / 2); b[3] = Math.max(b[3], y + s / 2);
    } });
    this.floor = b[2];
    const wide = b[1] - b[0], tall = b[3] - b[2], d = Math.max((wide * 1.12 + 9) / camera.aspect, tall * 1.2 + 13) / 2 / t;
    const target = new THREE.Vector3((b[0] + b[1]) / 2, (b[2] + b[3]) / 2 - 0.07 * tall - 1, 0);
    const spot = new THREE.Vector3(-0.14, 0.12, 1).normalize().multiplyScalar(d).add(target);
    const target0 = orbit.target.clone(), spot0 = camera.position.clone(), t0 = performance.now();
    cancelAnimationFrame(this.gliding);
    const go = () => {
      const k = glide && !matchMedia('(prefers-reduced-motion: reduce)').matches ? Math.min(1, (performance.now() - t0) / 700) : 1, ease = 1 - (1 - k) ** 3;
      orbit.target.lerpVectors(target0, target, ease);
      camera.position.lerpVectors(spot0, spot, ease);
      orbit.update();
      this.draw();
      if (k < 1) this.gliding = requestAnimationFrame(go);
    };
    go();
  }
  place(el, x, y, z, shift) {
    const v = new THREE.Vector3(x, y, z).project(camera), { clientWidth: w, clientHeight: h } = $('#net');
    el.style.transform = `translate(${(v.x + 1) / 2 * w}px, ${(1 - v.y) / 2 * h}px) ${shift}`;
  }
  draw() {
    if (!this.height) return;
    view.render(this.scene, camera);
    const f = this.focus;
    this.layers.forEach((L, k) => {
      this.tags[k].hidden = !!f && (k < f[0] || k > f[1]);
      this.tags[k].lastChild.textContent = f && f[2] !== undefined && k === f[1] ? `only map ${f[2] + 1} of ${L.maps}` : L.sub;
      const cells = L.side[0] * L.side[1], first = L.first + (f?.[2] ?? 0) * cells;
      const mid = f && f[2] !== undefined && k === f[1] ? (this.pos[first][0] + this.pos[first + cells - 1][0]) / 2 : L.mid;
      this.place(this.tags[k], mid, this.floor - 1.5, 0, 'translate(-50%, 0)');
    });
    const last = this.layers.at(-1);
    this.names.forEach(n => n.hidden = !!f && f[1] < this.layers.length - 1);
    this.names.forEach((n, k) => { const [x, y, s] = this.pos[last.first + k]; this.place(n, x + s * 0.8, y, 0, 'translate(4px, -50%)'); });
  }
  hit(e) {
    const box = view.domElement.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((e.clientX - box.left) / box.width * 2 - 1, 1 - (e.clientY - box.top) / box.height * 2), camera);
    this.mesh.computeBoundingSphere();
    const id = ray.intersectObject(this.mesh)[0]?.instanceId;
    if (id === undefined) return null;
    const li = this.layers.findIndex(L => id < L.first + L.count);
    return [li, id - this.layers[li].first];
  }
  // Arrow keys: nearest neuron of the same layer in that direction.
  move(dx, dy) {
    const [li, idx] = this.model.sel, L = this.layers[li], [x, y] = this.pos[L.first + idx];
    let best = idx, near = Infinity;
    for (let k = 0; k < L.count; k++) {
      if (!this.shown(li, k)) continue;
      const [px, py] = this.pos[L.first + k], ahead = (px - x) * dx + (py - y) * dy, aside = Math.abs((px - x) * dy) + Math.abs((py - y) * dx);
      if (ahead > 0.01 && ahead + 3 * aside < near) { near = ahead + 3 * aside; best = k; }
    }
    this.model.sel = [li, best];
  }
}

let down;
view.domElement.addEventListener('pointerdown', e => down = [e.clientX, e.clientY]);
view.domElement.addEventListener('pointerup', e => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return; // that was an orbit drag
  const hit = net3d.hit(e);
  if (hit) { net3d.model.sel = hit; show(); }
});
view.domElement.addEventListener('pointermove', e => {
  const hit = e.buttons ? null : net3d.hit(e), tip = $('#tip');
  tip.hidden = !hit;
  view.domElement.style.cursor = hit ? 'pointer' : 'grab';
  if (!hit) return;
  tip.textContent = `${net3d.layers[hit[0]].name}: ${fmt(net3d.layers[hit[0]].get()[hit[1]])}`;
  const left = Math.min(e.offsetX + 14, $('#net').clientWidth - tip.offsetWidth - 4);
  tip.style.transform = `translate(${left}px, ${Math.max(4, e.offsetY - 30)}px)`;
});
view.domElement.addEventListener('pointerleave', () => $('#tip').hidden = true);
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
$('#net').addEventListener('keydown', e => {
  if (!ARROWS[e.key]) return;
  e.preventDefault();
  net3d.move(...ARROWS[e.key]);
  show();
});
new ResizeObserver(() => net3d && net3d.fit()).observe($('#net'));

// ---------- ConvNN ----------
let digit = 8; // which test digit both image models are looking at (8 is a clear "2")
const cnn = {
  key: 'cnn',
  lead: 'Reads a handwritten digit. Small filters slide over the picture looking for strokes, pooling shrinks the result, and the last layer votes for 0 to 9.',
  playName: 'Slide the filter', speed: 260, lr: '0.003', gap: 9, outNames: [...'0123456789'],
  scoreName: 'Test accuracy', sel: [1, 144 + 5 * 12 + 7], x: testSet[0][0],
  make: () => new ConvNet(),
  batch: () => batchOf(() => trainSet[Math.random() * trainSet.length | 0]),
  score() {
    const right = testSet.filter(([x, y]) => { const p = this.net.forward(x).y; return p.indexOf(maxOf(p)) === y; }).length;
    return (right / testSet.length * 100).toFixed(1) + '%';
  },
  start(k) { return [90, 53, 14, 5, 0, this.net.a.y.indexOf(maxOf(this.net.a.y))][k]; },
  // Split a neuron's index into map, row, column.
  spot([li, idx]) { const s = [14, 12, 6, 4, 2, 1][li]; return { s, m: idx / (s * s) | 0, r: (idx / s | 0) % s, c: idx % s }; },
  // The 3x3 window a conv neuron reads: one entry per input map.
  windows(li, idx) {
    const { m, r, c } = this.spot([li, idx]), { net } = this, first = li === 1;
    const from = first ? net.a.x : net.a.p1, S = first ? 14 : 6, C = first ? 1 : ConvNet.F1, W = first ? net.W1 : net.W2;
    return Array.from({ length: C }, (_, ch) => {
      const at = Array.from({ length: 9 }, (_, k) => (ch * S + r + (k / 3 | 0)) * S + c + k % 3);
      return { at, x: at.map(k => from[k]), w: [...W.w.subarray((m * C + ch) * 9, (m * C + ch) * 9 + 9)] };
    });
  },
  // The 2x2 block a pool neuron reads.
  block(li, idx) {
    const { m, r, c } = this.spot([li, idx]), S = li === 2 ? 12 : 4, at = (m * S + 2 * r) * S + 2 * c;
    return [at, at + 1, at + S, at + S + 1];
  },
  sources(li, idx) {
    const { net } = this, a = net.a;
    if (li === 1 || li === 3) return this.windows(li, idx).flatMap(w => w.at.map((k, n) => [k, w.x[n] * w.w[n]]));
    if (li === 2 || li === 4) return this.block(li, idx).map(k => [k, k === (li === 2 ? a.from1 : a.from2)[idx] ? 1 : 0]);
    if (li === 5) return Array.from(a.p2, (v, k) => [k, v * net.W3.w[idx * 48 + k]]);
    return [];
  },
  explain() {
    const { net, sel } = this, a = net.a, [li, idx] = sel, { m, r, c } = this.spot(sel), L = this.view.layers[li];
    const base = { title: L.name, value: L.get()[idx], scale: L.scale };
    const place = `row ${r + 1}, column ${c + 1}`;
    if (li === 0) return explain({ ...base, where: `Pixel at ${place}`, what: 'One pixel of the picture: 0 is blank paper, 1 is full ink. Everything after this is computed from these 196 numbers.' });
    if (li === 2 || li === 4) {
      const vals = this.block(li, idx).map(k => (li === 2 ? a.c1 : a.c2)[k]);
      return explain({ ...base, where: `Map ${m + 1}, ${place}`,
        what: 'Pooling keeps only the strongest of 4 neighbors. The map gets half as wide and half as tall, and a stroke that shifts by a pixel often gives the same result. There is nothing to learn here.',
        how: `<div class="sum">max of ${cells(vals, 2, L.scale, { hot: vals.indexOf(maxOf(vals)) })} = ${fmt(base.value)}</div>` });
    }
    if (li === 5) return explain({ ...base, where: `Vote for digit ${idx}`,
      what: `The network gives this picture a ${(base.value * 100).toFixed(0)}% chance of being a ${idx}. This neuron reads all 48 pooled values. The layer has 490 weights and biases.`,
      how: sumTable(Array.from(a.p2, (v, k) => ({ name: `Map ${(k >> 2) + 1}, spot ${k % 4 + 1}`, x: v, w: net.W3.w[idx * 48 + k] })), net.b3.w[idx]) +
        `<p>Softmax turns the 10 sums into shares that add up to 1: each becomes e<sup>sum</sup>, divided by the total for all 10.</p><div class="num">e^${fmt(a.z3[idx])} ÷ total = ${fmt(base.value)}</div>` });
    // convolution
    const win = this.windows(li, idx), z = (li === 1 ? a.z1 : a.z2)[idx], b = (li === 1 ? net.b1 : net.b2).w[m];
    const products = win.map(w => w.x.map((v, k) => v * w.w[k])), subs = products.map(p => p.reduce((s, v) => s + v, 0));
    const wScale = maxAbs(win.flatMap(w => w.w)), xScale = maxAbs(win.flatMap(w => w.x)), pScale = maxAbs(products.flat());
    const how = li === 1
      ? `<div class="sum">${matrix(win[0].x, 1, 'Pixels')} × ${matrix(win[0].w, wScale, 'Filter')}</div><div class="sum">= ${matrix(products[0], pScale, 'Products')}</div>`
      : `<table><tr><th>Input map</th><th>Values</th><th>Filter</th><th>Sum of products</th></tr>${win.map((w, k) =>
          `<tr><td>Map ${k + 1}</td><td>${cells(w.x, 3, xScale, { mini: true })}</td><td>${cells(w.w, 3, wScale, { mini: true })}</td><td>${fmt(subs[k])}</td></tr>`).join('')}</table>`;
    explain({ ...base, where: `Filter ${m + 1}, ${place}`,
      what: li === 1
        ? 'The filter is laid over a 3 × 3 patch of pixels. Where ink meets orange weights, the neuron lights up. All 144 neurons in this map share the same 9 weights, so the filter finds its stroke anywhere. The layer has 80 weights and biases.'
        : 'Same idea, one level up: this filter looks at a 3 × 3 patch in all 8 pooled maps at once, so it can combine simple strokes into corners and curves. The layer has 876 weights and biases.',
      how: how + `<p class="num">products ${fmt(subs.reduce((s, v) => s + v, 0))} + bias ${fmt(b)} = ${fmt(z)}</p>` + activation('ReLU', z) });
  },
  tick() {
    let [li, idx] = this.sel;
    if (li === 0) [li, idx] = [1, -1];
    const { s } = this.spot([li, 0]), n = li === 5 ? 10 : s * s, from = Math.floor(Math.max(0, idx) / n) * n;
    this.sel = [li, from + (idx + 1 - from) % n];
  },
  show() {
    this.net.forward(this.x);
    this.view.update();
    this.explain();
    const p = this.net.a.y, best = p.indexOf(maxOf(p));
    $('#answer h3').textContent = `Reads this as ${best} (${(p[best] * 100).toFixed(0)}% sure)`;
    $('#answer .bars').innerHTML = Array.from(p, (v, k) => `<span>${k}</span><i style="width:${v * 100}%"></i><span>${(v * 100).toFixed(0)}%</span>`).join('');
    $$('#filters button').forEach((el, f) => {
      const w = this.net.W1.w.subarray(f * 9, f * 9 + 9);
      paint(el.firstChild, [...w], 3, maxAbs(this.net.W1.w));
      el.setAttribute('aria-pressed', this.sel[0] === 1 && this.spot(this.sel).m === f);
    });
  },
};
for (let f = 0; f < ConvNet.F1; f++) {
  const b = document.createElement('button');
  b.setAttribute('aria-label', `Filter ${f + 1}`);
  b.append(document.createElement('canvas'));
  b.onclick = () => { cnn.sel = [1, f * 144 + (cnn.sel[0] === 1 ? cnn.sel[1] % 144 : 53)]; show(); };
  $('#filters').append(b);
}

// Drawing pad. MNIST digits are scaled into a 20-pixel box and centered by weight, so a drawing gets the same treatment.
const pad = $('#pad').getContext('2d', { willReadFrequently: true });
let pen = null, padIsMine = false;
Object.assign(pad, { lineWidth: 26, lineCap: 'round', lineJoin: 'round', strokeStyle: css(1) });
function readPad() {
  const px = pad.getImageData(0, 0, 280, 280).data;
  let x0 = 280, y0 = 280, x1 = -1, y1 = -1, mass = 0, mx = 0, my = 0;
  for (let y = 0; y < 280; y++) for (let x = 0; x < 280; x++) {
    const a = px[(y * 280 + x) * 4 + 3];
    if (!a) continue;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    mass += a; mx += a * x; my += a * y;
  }
  if (!mass) return new Float64Array(196);
  const k = 10 / Math.max(x1 - x0, y1 - y0, 60); // 20 of 28 pixels is 10 of 14
  const small = Object.assign(document.createElement('canvas'), { width: 14, height: 14 }).getContext('2d');
  small.imageSmoothingQuality = 'high';
  small.drawImage($('#pad'), 7 - mx / mass * k, 7 - my / mass * k, 280 * k, 280 * k);
  const out = small.getImageData(0, 0, 14, 14).data;
  return Float64Array.from({ length: 196 }, (_, n) => out[n * 4 + 3] / 255);
}
const padXY = e => { const b = $('#pad').getBoundingClientRect(); return [(e.clientX - b.left) / b.width * 280, (e.clientY - b.top) / b.height * 280]; };
function clearPad() { pad.clearRect(0, 0, 280, 280); padIsMine = true; cnn.x = new Float64Array(196); }
$('#pad').onpointerdown = e => {
  if (!padIsMine) clearPad();
  $('#pad').setPointerCapture(e.pointerId);
  pen = padXY(e);
  $('#pad').onpointermove(e);
};
$('#pad').onpointermove = e => {
  if (!pen) return;
  pad.beginPath();
  pad.moveTo(...pen);
  pad.lineTo(...(pen = padXY(e)));
  pad.stroke();
  cnn.x = readPad();
  show();
};
$('#pad').onpointerup = $('#pad').onpointercancel = () => pen = null;
$('#clear').onclick = () => { clearPad(); show(); };
function loadDigit() {
  cnn.x = ae.x = testSet[digit][0];
  ae.pick = null;
  const small = document.createElement('canvas');
  paint(small, cnn.x, 14);
  pad.imageSmoothingEnabled = false;
  pad.drawImage(small, 0, 0, 280, 280);
  padIsMine = false;
}
$$('[data-next]').forEach(b => b.onclick = () => { digit = (digit + 1) % testSet.length; loadDigit(); show(); });

// ---------- Autoencoder ----------
const ae = {
  get key() { return 'ae' + this.code; },
  lead: 'Squeezes a picture of 196 pixels into a short code, then rebuilds the picture from that code alone. A longer code gives a sharper copy: compare 2, 8 and 32 numbers.',
  playName: 'Wander the map', speed: 60, lr: '0.003', gap: 13, scoreName: 'Error per pixel', sel: [2, 0], x: testSet[0][0], pick: null, mode: 'digits', turn: 0, code: 2,
  make: () => new Autoencoder(meanDigit, ae.code),
  batch: () => batchOf(() => trainSet[Math.random() * trainSet.length | 0]),
  score() { return (testSet.reduce((s, [x]) => { const y = this.net.forward(x).h[4]; return s + x.reduce((a, v, k) => a + Math.abs(v - y[k]), 0); }, 0) / testSet.length / 196).toFixed(3); },
  start(k) { return k === 1 || k === 3 ? this.h[k].indexOf(maxOf(this.h[k])) : k === 2 ? 0 : 90; },
  count(l) { return `The layer has ${(this.net.W[l].w.length + this.net.b[l].w.length).toLocaleString()} weights and biases.`; },
  weight(l, to, from) { return this.net.W[l].w[to * this.net.sizes[l] + from]; },
  sources(li, idx) {
    if (!li || (li === 2 && this.pick)) return [];
    return Array.from(this.h[li - 1], (v, k) => [k, v * this.weight(li - 1, idx, k)]);
  },
  explain() {
    const [li, idx] = this.sel, L = this.view.layers[li], value = this.h[li][idx];
    const base = { title: L.name, value, scale: L.scale };
    const place = `row ${(idx / 14 | 0) + 1}, column ${idx % 14 + 1}`;
    if (li === 0) return explain({ ...base, where: `Pixel at ${place}`, what: 'One pixel of the picture going in. No labels are used anywhere: the picture itself is the correct answer the network is trained to give back.' });
    const terms = Array.from(this.h[li - 1], (x, k) => ({ x, w: this.weight(li - 1, idx, k), name: li === 1 ? `Pixel ${(k / 14 | 0) + 1}, ${k % 14 + 1}` : li === 3 ? `Code ${k + 1}` : `Neuron ${k + 1}` }));
    const table = sumTable(terms, this.net.b[li - 1].w[idx]), z = this.z[li]?.[idx]; // a code picked on the map has no sum
    if (li === 1) {
      const w = terms.map(t => t.w), p = terms.map(t => t.w * t.x);
      return explain({ ...base, where: `Neuron ${idx + 1} of 64`,
        what: 'Each encoder neuron reads all 196 pixels through its own weight picture. Ink on orange pushes it up, ink on blue pushes it down. ' + this.count(0),
        how: `<div class="sum">${picture(w, 14, maxAbs(w), 'Its weights')}${picture(p, 14, maxAbs(p), 'Pixels × weights')}</div>${table}${activation('ReLU', z)}` });
    }
    if (li === 2) {
      const what = 'The bottleneck. Everything the decoder will ever know about the picture is in ' + (this.code === 2 ? 'these 2 numbers, so similar digits end up close together on the map.' : `these ${this.code} numbers.`);
      return explain(this.pick ? { ...base, where: `Code number ${idx + 1} of ${this.code}`, what: what + ' You chose this value on the map, so the encoder is not being used right now.' }
        : { ...base, where: `Code number ${idx + 1} of ${this.code}`, what: what + ' ' + this.count(1), how: table + activation('tanh', z) });
    }
    if (li === 3) {
      const w = Array.from({ length: 196 }, (_, k) => this.weight(3, k, idx));
      return explain({ ...base, where: `Neuron ${idx + 1} of 64`,
        what: 'Each decoder neuron reads only the code, then adds its own faint picture to the output, scaled by its value. ' + this.count(2),
        how: table + activation('ReLU', z) + `<div class="sum">${picture(w, 14, maxAbs(w), 'The picture it adds')}</div>` });
    }
    explain({ ...base, where: `Pixel at ${place}`,
      what: (this.pick ? 'One rebuilt pixel for the point you chose on the map.' : `One rebuilt pixel. The original was ${fmt(this.x[idx])}, so it is off by ${fmt(Math.abs(value - this.x[idx]))}. Training makes these misses smaller.`) + ' ' + this.count(3),
      how: table + activation('sigmoid', z) });
  },
  tick() { // drift along a loop that visits most of the map
    this.turn += 0.03;
    this.pick = [0.85 * Math.sin(this.turn), 0.85 * Math.sin(this.turn * 1.62)];
  },
  show(slow) {
    const run = this.net.forward(this.x);
    this.h = run.h;
    this.z = run.z;
    if (this.pick) {
      const d = this.net.decode(this.pick);
      this.h = [run.h[0], run.h[1], ...d.h.slice(2)];
      this.z = [, run.z[1], , ...d.z.slice(3)];
    }
    this.view.update();
    this.explain();
    paint($('#aeIn'), this.x, 14);
    paint($('#aeOut'), this.h[4], 14);
    paint($('#aeErr'), this.h[4].map((v, k) => v - this.x[k]), 14);
    $('#errCap').textContent = 'Rebuilt − input';
    $('#unpick').hidden = !this.pick;
    const flat = this.code === 2;
    $('#mapBox').hidden = $('#play').disabled = !flat;
    $('#noMap').hidden = flat;
    if (flat && slow) this.survey();
    if (flat) this.drawMap();
  },
  // The costly part of the map: encode every test digit, decode a grid of points. Only redone when the weights changed.
  survey() {
    this.spots = testSet.map(([x, y]) => [...this.net.encode(x), y]);
    const N = 15, tile = new Float64Array(N * N * 196);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++)
      this.net.decode([(c + 0.5) / N * 2 - 1, 1 - (r + 0.5) / N * 2]).h[4].forEach((v, k) => tile[((r * 14 + (k / 14 | 0)) * N + c) * 14 + k % 14] = v);
    this.atlas ||= document.createElement('canvas');
    paint(this.atlas, tile, N * 14);
  },
  drawMap() {
    const g = $('#map').getContext('2d'), X = v => (v + 1) * 400, Y = v => (1 - v) * 400, mine = testSet[digit][1];
    g.clearRect(0, 0, 800, 800);
    if (this.mode === 'decoded') g.drawImage(this.atlas, 0, 0, 800, 800);
    else {
      g.font = '22px Spline, monospace';
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      for (const own of [false, true]) {
        g.fillStyle = own ? '#14242b' : '#9fb0b8';
        for (const [a, b, y] of this.spots) if ((y === mine) === own) g.fillText(y, Math.max(12, Math.min(788, X(a))), Math.max(14, Math.min(786, Y(b))));
      }
    }
    for (const [w, color] of [[10, '#fff'], [5, '#14242b']]) {
      g.beginPath();
      g.arc(X(this.h[2][0]), Y(this.h[2][1]), 17, 0, 7);
      g.lineWidth = w;
      g.strokeStyle = color;
      g.stroke();
    }
  },
};
const clamp1 = v => Math.max(-1, Math.min(1, v));
$('#map').onpointerdown = e => { $('#map').setPointerCapture(e.pointerId); $('#map').onpointermove(e); };
$('#map').onpointermove = e => {
  if (!e.buttons) return;
  const b = $('#map').getBoundingClientRect();
  ae.pick = [clamp1((e.clientX - b.left) / b.width * 2 - 1), clamp1(1 - (e.clientY - b.top) / b.height * 2)];
  show();
};
$('#map').onkeydown = e => {
  if (!ARROWS[e.key]) return;
  e.preventDefault();
  ae.pick = ARROWS[e.key].map((d, k) => clamp1(ae.h[2][k] + d * 0.05));
  show();
};
$('#unpick').onclick = () => { ae.pick = null; setPlaying(false); show(); };
$$('[name=mode]').forEach(r => r.onchange = () => { ae.mode = r.value; ae.drawMap(); });

// ---------- LSTM ----------
const NAMES = { f: 'Forget gate', i: 'Input gate', g: 'Candidate', o: 'Output gate', c: 'Memory', h: 'Output' };
const lstm = {
  key: 'lstm',
  lead: 'Reads a sequence one step at a time. The job: when “write” is on, remember that value, and keep answering with it until the next write. Watch the gates learn when to keep and when to replace.',
  playName: 'Play through time', speed: 900, lr: '0.01', scoreName: 'Recall error', sel: ['f', 0], t: 1,
  seq: [[0.3, 0], [0.8, 1], [-0.4, 0], [0.1, 0], [-0.6, 0], [-0.7, 1], [0.5, 0], [0.9, 0], [0.2, 1], [-0.9, 0], [-0.3, 0], [0.6, 0]],
  tests: Array.from({ length: 100 }, () => LSTM.sample()),
  make: () => new LSTM(),
  batch: () => batchOf(() => LSTM.sample()),
  score() { return (this.tests.reduce((s, [x, y]) => s + this.net.forward(x).reduce((a, st, t) => a + Math.abs(st.y - y[t]), 0) / 12, 0) / this.tests.length).toFixed(3); },
  tick() { this.t = (this.t + 1) % 12; },
  values(q, t = this.t) {
    const s = this.net.a[t];
    return q === 'x' ? this.seq[t] : q === 'y' ? [s.y] : s[q];
  },
  explain() {
    const { net, t } = this, [q, u] = this.sel, s = net.a[t], step = `Step ${t + 1}`, want = LSTM.targets(this.seq);
    const value = this.values(q)[u], unit = `${step}, unit ${u + 1} of 4`, pct = v => Math.round(v * 100) + '%';
    const inputs = ['Value', 'Write', 'Output 1 before', 'Output 2 before', 'Output 3 before', 'Output 4 before'];
    const row = (W, b) => sumTable(inputs.map((name, k) => ({ name, x: s.in[k], w: W.w[u * 6 + k] })), b.w[u]);
    const gate = (title, what) => explain({ title, value, where: unit, what: what + ' It has 7 weights and biases of its own, 28 for all 4 units.', how: row(net['W' + q], net['b' + q]) + activation(q === 'g' ? 'tanh' : 'sigmoid', s['z' + q][u]) });
    if (q === 'f') return gate('Forget gate', `Decides how much old memory survives. Here it keeps ${pct(value)} of it. To hold a value for many steps this has to stay close to 1.`);
    if (q === 'i') return gate('Input gate', `Decides how much of the new candidate is let into memory. Here it lets in ${pct(value)}. After training it should open mainly when “write” is on.`);
    if (q === 'g') return gate('Candidate', 'The new content that could be stored. It is only a proposal: the input gate decides how much of it gets in.');
    if (q === 'o') return gate('Output gate', `Decides how much of the memory is shown outside the cell. Here it shows ${pct(value)}. The memory itself is not changed by this.`);
    if (q === 'c') return explain({ title: 'Memory', value, scale: this.mem, where: unit,
      what: 'The long-term memory. It only passes through one multiply and one add per step, which is why an LSTM can hold on to something for a long time.',
      how: sumTable([{ name: 'Forget gate × old memory', x: s.f[u], w: s.cPrev[u] }, { name: 'Input gate × candidate', x: s.i[u], w: s.g[u] }], undefined, ['Gate', 'content']) });
    if (q === 'h') return explain({ title: 'Output', value, where: unit,
      what: 'What the cell shows to the outside, and what the gates get to read at the next step.',
      how: activation('tanh', s.c[u]) + `<p class="num">output gate ${fmt(s.o[u])} × ${fmt(Math.tanh(s.c[u]))} = ${fmt(value)}</p>` });
    if (q === 'y') return explain({ title: 'Answer', value, where: step,
      what: `The network's answer at this step. The correct answer is ${fmt(want[t])}, so it is off by ${fmt(Math.abs(value - want[t]))}.`,
      how: sumTable(Array.from(s.h, (x, k) => ({ name: `Output ${k + 1}`, x, w: net.Wy.w[k] })), net.by.w[0]) });
    if (q === 'x') return explain({ title: u ? 'Write flag' : 'Value', value, where: step,
      what: u ? 'When this is 1, the network should store the value arriving now. When it is 0, it should ignore it. You can switch it below.' : 'The number arriving at this step. It only matters if “write” is on. You can drag it below.' });
    explain({ title: q === 'cPrev' ? 'Memory before' : 'Output before', value, scale: q === 'cPrev' ? this.mem : 1, where: unit,
      what: t ? `Carried over unchanged from step ${t}. Go back one step to see how it was made.` : 'This is the first step, so it starts at 0.' });
  },
  show() {
    this.net.forward(this.seq);
    this.mem = maxAbs(this.net.a.flatMap(st => [...st.c])); // memory has no fixed range, so scale its color to this sequence
    const [q, u] = this.sel, a = this.net.a, s = a[this.t], unit = q === 'x' || q === 'y' ? this.unit || 0 : this.unit = u;
    for (const v of vecs) {
      const val = this.values(v.q)[v.u], shown = val / (v.q[0] === 'c' ? this.mem : 1);
      v.rect.style.fill = css(shown);
      v.text.style.fill = inkOn(shown);
      v.text.textContent = fmt(val);
      v.g.setAttribute('aria-label', `${v.label}: ${fmt(val)}`);
      v.g.setAttribute('class', 'v' + (v.q === q && v.u === u ? ' on' : v.u === unit && v.q !== 'x' && v.q !== 'y' ? ' unit' : ''));
    }
    for (const k of ['f', 'i', 'o']) pipes[k].style.strokeWidth = 1 + 7 * s[k][unit];
    $('#unitName').textContent = gatesShown() ? `The whole sequence, seen by unit ${unit + 1}` : 'The sequence';
    heat.forEach(({ el, q: hq, t }) => {
      const val = a[t][hq][unit], shown = val / (hq === 'c' ? this.mem : 1);
      el.style.background = css(shown);
      el.style.color = inkOn(shown);
      el.textContent = fmt(val);
      el.className = 'heat' + (t === this.t ? hq === q ? ' on' : ' now' : '');
    });
    $$('#time .step').forEach((b, t) => b.setAttribute('aria-pressed', t === this.t));
    const Y = v => 1.25 - Math.max(-1.2, Math.min(1.2, v)), want = LSTM.targets(this.seq);
    const flat = vals => vals.map((v, t) => `${t ? 'L' : 'M'}${t} ${Y(v)}L${t + 1} ${Y(v)}`).join('');
    $('#track .want').setAttribute('d', flat(want));
    $('#track .got').setAttribute('d', flat(a.map(st => st.y)));
    this.explain();
  },
};

// The cell diagram is built once and then only recolored, so clicks and focus survive while training runs.
const svg = (tag, attrs, parent, text) => {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  if (text) el.textContent = text;
  parent.append(el);
  return el;
};
const cell = $('#cell'), vecs = [], pipes = {};
for (const [d, key, gate] of [
  ['M70 80H203', 'cPrev'], ['M227 80H388', 'f', 1], ['M412 80H500', 'c'], ['M550 80H945', 'c'],
  ['M215 228V92', 'f'], ['M345 228V165H388', 'i'], ['M455 228V165H412', 'g'], ['M400 153V92', 'i', 1],
  ['M740 80V153', 'h'], ['M665 228V165H728', 'o'], ['M752 165H800', 'o', 1], ['M850 165H895', 'y'],
  ['M70 230H120V376', 'in'], ['M70 350H120', 'in'], ['M120 376H455', 'in'], ['M455 376H665V316', 'o'], ['M215 376V316', 'f'], ['M345 376V316', 'i'], ['M455 376V316', 'g'],
]) { const p = svg('path', { d, 'data-of': key }, cell); if (gate) pipes[key] = p; }
for (const [x, y, t, key] of [[215, 80, '×', 'f'], [400, 80, '+', 'c'], [400, 165, '×', 'i'], [740, 165, '×', 'h']]) {
  const g = svg('g', { class: 'op', 'data-of': key }, cell);
  svg('circle', { cx: x, cy: y, r: 12 }, g);
  svg('text', { x, y }, g, t);
}
{ const g = svg('g', { class: 'op', 'data-of': 'h' }, cell); svg('rect', { x: 718, y: 107, width: 44, height: 22, rx: 11 }, g); svg('text', { x: 740, y: 119 }, g, 'tanh'); }
svg('text', { x: 945, y: 70, 'text-anchor': 'end', class: 'small' }, cell, 'to the next step');
svg('text', { x: 945, y: 372, 'text-anchor': 'end', class: 'small' }, cell, 'Thicker line: gate more open');
for (const [q, label, x, y, n, lx = x, ly = y - 9] of [
  ['cPrev', 'Memory before', 20, 36, 4], ['hPrev', 'Output before', 20, 186, 4], ['x', 'Input now', 20, 328, 2],
  ['f', 'Forget gate', 190, 228, 4, 222, 219], ['i', 'Input gate', 320, 228, 4, 352, 219], ['g', 'Candidate', 430, 228, 4, 462, 219], ['o', 'Output gate', 640, 228, 4, 672, 219],
  ['c', 'Memory now', 500, 36, 4], ['h', 'Output now', 800, 121, 4], ['y', 'Answer', 895, 154, 1],
]) {
  const box = svg('g', { 'data-of': q }, cell);
  svg('text', { x: lx, y: ly }, box, label);
  for (let u = 0; u < n; u++) {
    const g = svg('g', { class: 'v', tabindex: 0, role: 'button' }, box);
    const rect = svg('rect', { x, y: y + u * 22, width: 50, height: 22, rx: 4 }, g);
    const text = svg('text', { x: x + 25, y: y + u * 22 + 11.5 }, g, ' ');
    if (q === 'x') svg('text', { x: x + 55, y: y + u * 22 + 15, class: 'small', style: 'text-anchor:start;dominant-baseline:auto;font:13px Schibsted' }, g, u ? 'write' : 'value');
    g.onclick = () => { lstm.sel = [q, u]; show(); };
    g.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); g.onclick(); } };
    vecs.push({ q, u, g, rect, text, label: q === 'x' ? ['Value', 'Write flag'][u] : n === 1 ? label : `${label}, unit ${u + 1}` });
  }
}

// Timeline under the diagram: editable inputs, answer against target, and one row per gate.
const heat = [];
{
  const time = $('#time'), add = (tag, props, text) => { const el = Object.assign(document.createElement(tag), props); if (text) el.innerHTML = text; time.append(el); return el; };
  const twelve = f => { for (let t = 0; t < 12; t++) f(t); };
  add('span', {}, 'Step');
  twelve(t => add('button', { className: 'step', onclick() { lstm.t = t; show(); } }, t + 1));
  add('span', {}, 'Value<br><span class="soft">drag to change</span>');
  twelve(t => add('input', { type: 'range', min: -1, max: 1, step: 0.05, ariaLabel: `Value at step ${t + 1}`, oninput() { lstm.seq[t][0] = +this.value; lstm.t = t; show(); } }));
  add('span', {}, 'Write');
  twelve(t => add('input', { type: 'checkbox', ariaLabel: `Write at step ${t + 1}`, onchange() { lstm.seq[t][1] = +this.checked; lstm.t = t; show(); } }));
  add('span', {}, '<i class="swatch"></i>Answer<br><i class="swatch want"></i>Correct');
  time.insertAdjacentHTML('beforeend', '<svg id="track" viewBox="0 0 12 2.5" preserveAspectRatio="none" role="img" aria-label="Network answer against the correct answer"><path class="want"/><path class="got"/></svg>');
  for (const q in NAMES) {
    add('span', {}, NAMES[q]).dataset.part = 'gates';
    twelve(t => heat.push({ q, t, el: add('button', { tabIndex: -1, onclick() { lstm.t = t; lstm.sel = [q, lstm.unit || 0]; show(); } }) }));
  }
  heat.forEach(({ el }) => el.dataset.part = 'gates');
}
const gatesShown = () => !heat[0].el.hidden;
function syncSequence() {
  $$('#time [type=range]').forEach((el, t) => el.value = lstm.seq[t][0]);
  $$('#time [type=checkbox]').forEach((el, t) => el.checked = lstm.seq[t][1]);
}
$('#reseq').onclick = () => { [lstm.seq] = LSTM.sample(); syncSequence(); show(); };

// ---------- Training, playing, switching ----------
const models = { cnn, lstm, ae }; // course.js adds the basics
let now, training = false, playing = 0, lastSlow = 0;

function reset(m) { Object.assign(m, { net: m.make(), seen: 0, history: [], every: 1, smooth: null }); }
function useTrained(m) {
  reset(m);
  load(m.net, TRAINED[m.key]);
  m.seen = TRAINED[m.key].seen;
}
function step() {
  const loss = trainBatch(now.net, now.batch(), +$('#lr').value);
  now.seen += 16;
  now.smooth = now.smooth === null ? loss : now.smooth * 0.95 + loss * 0.05;
  if (now.seen / 16 % now.every === 0) now.history.push(now.smooth);
  if (now.history.length > 800) { now.history = now.history.filter((_, k) => k % 2); now.every *= 2; } // keep the chart light
}
function lossChart(at) {
  const h = now.history, note = $('#loss span');
  if (!h.length) { $('#loss path').setAttribute('d', ''); note.textContent = now.seen ? 'Already trained. Press Reset to start from zero.' : 'Loss: press Train to start'; return; }
  const lo = h.reduce((m, v) => Math.min(m, v)), hi = maxOf(h), range = hi - lo || 1;
  $('#loss path').setAttribute('d', 'M' + h.map((v, k) => `${h.length > 1 ? k / (h.length - 1) * 100 : 0} ${38 - (v - lo) / range * 34}`).join('L'));
  const k = at === undefined ? h.length - 1 : Math.round(at * (h.length - 1));
  note.textContent = at === undefined ? `Loss ${now.smooth.toFixed(3)}` : `Loss ${h[k].toFixed(3)} after ${((k + 1) * now.every * 16).toLocaleString()} examples`;
}
$('#loss').onpointermove = e => { const b = $('#loss').getBoundingClientRect(); lossChart(Math.max(0, Math.min(1, (e.clientX - b.left) / b.width))); };
$('#loss').onpointerleave = () => lossChart();

// Redraw. `weightsChanged` also refreshes the test score and the code map, at most twice a second while training.
function show(weightsChanged) {
  let slow = false;
  if (weightsChanged && now.net) {
    slow = !training || performance.now() - lastSlow > 500;
    if (slow) { $('#score').textContent = now.score(); lastSlow = performance.now(); }
    $('#seen').textContent = now.seen.toLocaleString();
    lossChart();
  }
  now.show(slow);
}
function frame() {
  if (!training) return;
  const end = performance.now() + 9; // leave the rest of the frame for drawing
  do step(); while (performance.now() < end);
  show(true);
  requestAnimationFrame(frame);
}
function setTraining(on) {
  training = on;
  $('#train').textContent = on ? 'Pause' : 'Train';
  if (on) requestAnimationFrame(frame);
}
function setPlaying(on) {
  clearInterval(playing);
  playing = on ? setInterval(() => { now.tick(); show(); }, now.speed) : 0;
  $('#play').textContent = on ? 'Stop' : now.playLabel;
}
$('#train').onclick = () => { setTraining(!training); if (!training) show(true); };
$('#once').onclick = () => { setTraining(false); step(); show(true); };
$('#reset').onclick = () => { setTraining(false); reset(now); show(true); };
$('#play').onclick = () => setPlaying(!playing);
$('#lr').onchange = () => now.lr = $('#lr').value;

Object.values(models).forEach(useTrained);
const L = (name, sub, maps, side, perRow, size, get, fixed) => ({ name, sub, maps, side, perRow, size, get, fixed });
cnn.view = new Net3D(cnn, [
  L('Input image', '14 × 14 pixels', 1, [14, 14], 1, 1.9, () => cnn.x, true),
  L('Convolution 1', '8 maps, 12 × 12', 8, [12, 12], 2, 1, () => cnn.net.a.c1),
  L('Max pool 1', '8 maps, 6 × 6', 8, [6, 6], 2, 1.3, () => cnn.net.a.p1),
  L('Convolution 2', '12 maps, 4 × 4', 12, [4, 4], 3, 1.7, () => cnn.net.a.c2),
  L('Max pool 2', '12 maps, 2 × 2', 12, [2, 2], 3, 2.2, () => cnn.net.a.p2),
  L('Output', '10 digits', 10, [1, 1], 1, 3.2, () => cnn.net.a.y, true),
]);
const buildAE = () => ae.view = new Net3D(ae, [
  L('Input image', '14 × 14 pixels', 1, [14, 14], 1, 2.2, () => ae.x, true),
  L('Encoder', '64 neurons', 1, [16, 4], 1, 1.9, () => ae.h[1]),
  L('Code', `${ae.code} numbers`, 1, { 2: [2, 1], 8: [4, 2], 32: [8, 4] }[ae.code], 1, 5 - Math.log2(ae.code) / 2, () => ae.h[2], true),
  L('Decoder', '64 neurons', 1, [16, 4], 1, 1.9, () => ae.h[3]),
  L('Rebuilt image', '14 × 14 pixels', 1, [14, 14], 1, 2.2, () => ae.h[4], true),
]);
buildAE();
loadDigit();
syncSequence();
