// The guided part of the page: the one-neuron demo for the basics, and moving through the steps in lessons.js.

// ---------- Basics: a single neuron you can turn by hand ----------
const RIGHT = 0.7; // the beach was 70% full
const sig = z => 1 / (1 + Math.exp(-z));
const START = { sun: 0.9, wind: 0.4, wSun: 1.2, wWind: -0.8, bias: 0.2 };
const LOSS = { sun: 0.9, wind: 0.4, wSun: 0.4, wWind: -2, bias: -0.6 };
const HILL = { sun: 0.9, wind: 0.4, wSun: -1.5, wWind: -0.6, bias: 0.2 };
const basics = {
  v: { ...START }, trail: [], level: 1,
  sum(w = this.v.wSun) { const v = this.v; return v.sun * w + v.wind * v.wWind + v.bias; },
  loss(w) { return (sig(this.sum(w)) - RIGHT) ** 2; },
  slope() { const y = sig(this.sum()); return 2 * (y - RIGHT) * y * (1 - y) * this.v.sun; }, // chain rule, one factor per stage
  show() { this.level === 4 ? this.hill() : this.knobs(); this.draw(); },
  draw() {
    const v = this.v, z = this.sum(), y = sig(z), lv = this.level, node = (x, cy, r, val, shown = val) =>
      `<circle cx="${x}" cy="${cy}" r="${r}" style="fill:${css(shown)}"/><text class="n" x="${x}" y="${cy}" style="fill:${inkOn(shown)}">${fmt(val)}</text>`;
    const wire = (d, w) => `<path d="${d}" style="stroke:${css(w < 0 ? -1 : 1)};stroke-width:${1 + 4 * Math.abs(w)}"/>`;
    const curve = Array.from({ length: 41 }, (_, k) => k / 4 - 5).map(q => `${525 + q * 11} ${215 - sig(q) * 80}`).join('L');
    const loss = (y - RIGHT) ** 2, px = 525 + Math.max(-5, Math.min(5, z)) * 11;
    $('#neuron').innerHTML = `
      ${wire('M104 90L322 165', v.wSun)}${wire('M104 255L322 185', v.wWind)}<path d="M360 288V213"/>
      <text x="70" y="42">Sunshine</text>${node(70, 90, 34, v.sun)}
      <text x="70" y="312">Wind</text>${node(70, 255, 34, v.wind)}
      <text x="222" y="100">× ${fmt(v.wSun)} = ${fmt(v.sun * v.wSun)}</text>
      <text x="222" y="262">× ${fmt(v.wWind)} = ${fmt(v.wind * v.wWind)}</text>
      <text x="360" y="118">Sum</text>${node(360, 175, 38, z, z / 3)}
      ${node(360, 310, 22, v.bias, v.bias / 3)}<text x="388" y="315" style="text-anchor:start">Bias</text>
      ${lv < 2 ? '' : `<path d="M398 175H460M590 175H682"/><rect x="460" y="125" width="130" height="100" rx="8"/><text x="525" y="112">Sigmoid</text>
        <path d="M${curve}"/><circle cx="${px}" cy="${215 - sig(z) * 80}" r="6" style="fill:var(--ink);stroke:#fff"/>
        <text x="720" y="118">Answer</text>${node(720, 175, 38, y)}`}
      ${lv < 3 ? '' : `<text x="720" y="250" class="soft">Correct answer: ${fmt(RIGHT)}</text>
        <text x="720" y="276">Loss: (${fmt(y)} − ${fmt(RIGHT)})² = ${loss.toFixed(4)}</text>
        <rect x="620" y="290" width="200" height="12" rx="4" style="stroke:var(--line)"/><rect x="620" y="290" width="${Math.max(2, loss / 0.49 * 200)}" height="12" rx="4" style="fill:var(--ink);stroke:none"/>`}`;
  },
  knobs() {
    $$('#knobs label').forEach(l => {
      const val = this.v[l.dataset.k];
      l.children[1].textContent = fmt(val);
      l.lastElementChild.value = val;
    });
  },
  hill() {
    const X = w => 60 + (w + 3) / 10 * 740, Y = l => 205 - l / 0.5 * 180, w = this.v.wSun, l = this.loss(w), g = this.slope(), reach = 0.9;
    const seen = x => Math.max(-3, Math.min(7, x));
    const curve = Array.from({ length: 101 }, (_, k) => k / 10 - 3).map(q => `${X(q)} ${Y(this.loss(q))}`).join('L');
    $('#hill').innerHTML = `<path d="M60 205H800" style="stroke:var(--line)"/><text x="430" y="238" class="soft">Sunshine weight</text>
      <text x="64" y="20" class="soft" style="text-anchor:start">Loss</text>
      ${[-2, 0, 2, 4, 6].map(t => `<text x="${X(t)}" y="222" class="soft" style="font-size:13px">${t < 0 ? '−' : ''}${Math.abs(t)}</text>`).join('')}
      <path d="M${curve}"/>
      <path d="M${X(w - reach)} ${Y(l - g * reach)}L${X(w + reach)} ${Y(l + g * reach)}" style="stroke:var(--pos);stroke-width:3"/>
      ${this.trail.map(t => `<circle cx="${X(seen(t))}" cy="${Y(this.loss(t))}" r="4" style="fill:#7f929b"/>`).join('')}
      <circle cx="${X(seen(w))}" cy="${Y(l)}" r="9" style="fill:var(--ink);stroke:#fff;stroke-width:2"/>
      <text x="800" y="24" style="text-anchor:end">Weight ${fmt(w)} &#160; Slope ${g < 0 ? '−' : ''}${Math.abs(g).toFixed(3)} &#160; Loss ${l.toFixed(4)} &#160; Steps ${this.trail.length}</text>`;
  },
};
models.basics = basics;
for (const [k, name, lo] of [['sun', 'Sunshine', 0], ['wind', 'Wind', 0], ['wSun', 'Weight for sunshine', -3], ['wWind', 'Weight for wind', -3], ['bias', 'Bias', -3]]) {
  const l = document.createElement('label');
  l.dataset.k = k;
  l.innerHTML = `<span>${name}</span><span class="num"></span><input type="range" min="${lo}" max="${lo ? 3 : 1}" step="0.05">`;
  l.lastElementChild.oninput = e => { basics.v[k] = +e.target.value; basics.show(); };
  $('#knobs').append(l);
}
$('#stepDown').onclick = () => { basics.trail.push(basics.v.wSun); basics.v.wSun -= +$('#hillRate').value * basics.slope(); basics.show(); };
$('#hillReset').onclick = () => { basics.trail = []; basics.v = { ...HILL }; basics.show(); };
for (const [name, title, about] of [
  ['cnn', 'ConvNN', 'Small filters slide over a picture. Made for images, where neighbors matter.'],
  ['lstm', 'LSTM', 'A cell passes notes to itself from step to step. Made for sequences such as text, sound or prices.'],
  ['ae', 'Autoencoder', 'Everything must fit through a narrow middle. Made for compressing and exploring data without labels.'],
]) {
  const b = document.createElement('button');
  b.innerHTML = `<b>${title}</b><span>${about}</span><span>Start this lesson</span>`;
  b.onclick = () => location.hash = `${name}/1`;
  $('#cards').append(b);
}

// ---------- Steps. The address holds the place (#cnn/3), so Back, reload and shared links all work. ----------
const ORDER = ['basics', 'cnn', 'lstm', 'ae'], TITLES = { basics: 'Basics', cnn: 'ConvNN', lstm: 'LSTM', ae: 'Autoencoder' };
const FREE = { // what "Explore freely" shows
  cnn: ['stage', 'why', 'train', 'lr', 'pad', 'answer', 'filters'],
  lstm: ['stage', 'why', 'train', 'lr', 'seq', 'gates', 'newseq'],
  ae: ['stage', 'why', 'train', 'lr', 'code', 'trio', 'map'],
};
const DEMO = JSON.stringify(lstm.seq);
let watching = true; // the cartoon or the real network, kept from step to step
let place; // [lesson name, step number], or [name, 'explore']

function setCode(n) {
  Object.assign(ae, { code: n, sel: [2, 0], pick: null });
  $('#code').value = n;
  buildAE();
}
$('#code').onchange = () => { setCode(+$('#code').value); useTrained(ae); mount(); };

function quiz({ q, a, ok, why }) {
  $('#check').innerHTML = `<h3>Quick check</h3><p>${q}</p><div>${a.map(t => `<button>${t}</button>`).join('')}</div><p role="status"></p>`;
  $$('#check button').forEach((b, k) => b.onclick = () => {
    $$('#check button').forEach(o => o.className = '');
    b.className = k === ok ? 'right' : 'wrong';
    $('#check [role=status]').innerHTML = k === ok ? `<b>Right.</b> ${why}` : '<b>Not quite.</b> Have another look and try again.';
  });
}

// Show the parts this step needs, attach the right 3D view, and redraw.
function mount(glide) {
  const [name, n] = place, free = n === 'explore', s = free ? {} : LESSONS[name][n - 1], parts = free ? FREE[name] : s.show || [];
  $$('[data-part]').forEach(el => el.hidden = !parts.includes(el.dataset.part));
  const film = CARTOONS[name][n - 1], on = !!film && watching;
  $('#tabs').hidden = !film;
  $$('#tabs button').forEach(b => b.setAttribute('aria-pressed', !!b.dataset.watch === on));
  $('#tabs').lastElementChild.textContent = s.tryIt ? 'Try it yourself' : 'Words and models';
  $('#after').lastElementChild.textContent = $('#tabs').lastElementChild.textContent;
  $('#toon').hidden = !on;
  $('#work').classList.toggle('watch', on);
  $('#try').hidden = on || !s.tryIt;
  on ? toon.open(film) : toon.close();
  $('#bar').hidden = on || !parts.includes('train') && !parts.includes('code');
  $$('[data-view]').forEach(el => el.hidden = el.dataset.view !== name);
  $('#neuron').style.display = name === 'basics' ? '' : 'none';
  $('#net').hidden = name === 'basics' || name === 'lstm';
  cell.style.display = name === 'lstm' ? '' : 'none';
  $$('#cell [data-of]').forEach(el => el.classList.toggle('dim', !!s.lit && !s.lit.includes(el.dataset.of)));
  $$('.tag, .cls').forEach(el => el.remove());
  net3d = now.view;
  if (net3d) {
    net3d.focus = s.focus;
    $('#net').style.width = s.focus ? '100%' : ''; // a close-up fits a phone, the whole network has to scroll
    $('#net').append(...net3d.tags, ...net3d.names);
    show(true);
    net3d.fit(glide);
  } else show(true);
}

function render() {
  let [name, n] = location.hash.slice(1).split('/');
  if (!LESSONS[name]) name = 'basics';
  const steps = LESSONS[name], free = n === 'explore' && !!FREE[name];
  n = free ? 'explore' : Math.max(1, Math.min(steps.length, Math.floor(+n) || 1));
  const s = free ? {} : steps[n - 1], sameView = place && place[0] === name;
  if (now) { setTraining(false); setPlaying(false); }
  place = [name, n];
  now = models[name];

  // Every step starts from the same known state, so the text always matches the picture.
  if (name === 'basics') {
    basics.level = s.level || 1;
    basics.trail = [];
    basics.v = { ...(s.level === 4 ? HILL : s.level === 3 ? LOSS : START) };
  } else if (!free) {
    if (name === 'ae' && ae.code !== 2) setCode(2);
    s.fresh ? reset(now) : useTrained(now);
    digit = 8;
    loadDigit();
    lstm.seq = JSON.parse(DEMO);
    syncSequence();
    if (s.t !== undefined) lstm.t = s.t;
    if (s.sel) now.sel = [...s.sel];
    if (now === lstm && s.sel) lstm.unit = s.sel[0] === 'x' ? 2 : s.sel[1];
  }
  if (now.net) {
    $('#scoreName').textContent = now.scoreName;
    $('#lr').value = now.lr;
    now.playLabel = typeof s.play === 'string' ? s.play : now.playName;
    $('#play').textContent = now.playLabel;
    $('#play').disabled = false;
    if (s.sel?.[1] === -1) { now.sel[1] = 0; now.show(true); now.sel[1] = now.start(s.sel[0]); }
  }

  document.title = `${free ? 'Explore' : s.title} | ${TITLES[name]} | Neural network simulator`;
  $$('nav button').forEach(b => b.setAttribute('aria-pressed', b.dataset.model === name));
  $('main').className = free ? 'free' : s.qa ? 'practice' : '';
  $('#mode').hidden = !FREE[name];
  $('#mode').textContent = free ? 'Back to the lesson' : 'Explore freely';
  $('#key').hidden = !!s.qa || !!s.show?.includes('choose');
  $('#lead').hidden = !free;
  $('#lead p').textContent = now.lead || '';
  $('#lead').append($('#play'));
  free ? $('#side').append($('#why')) : $('.scroll').after($('#why')); // next to the picture while exploring, under it in a lesson

  if (!free) {
    $('#welcome').hidden = name !== 'basics' || n > 1;
    $('#dots').innerHTML = steps.map((t, k) => `<li><button aria-label="Step ${k + 1}: ${t.title}" title="${t.title}"${k + 1 === n ? ' aria-current="step"' : k + 1 < n ? ' class="done"' : ''}></button></li>`).join('');
    $$('#dots button').forEach((b, k) => b.onclick = () => location.hash = `${name}/${k + 1}`);
    $('#count').textContent = `${TITLES[name]}, step ${n} of ${steps.length}`;
    $('#lesson h2').textContent = s.title;
    $('#say').innerHTML = s.qa
      ? '<p>Say your answer out loud first, then open the question and compare. The second part is what a good interviewer may ask next.</p>' +
        s.qa.map(([q, a, more]) => `<details><summary>${q}</summary><div><p>${a}</p><p class="soft"><b>If they go deeper:</b> ${more}</p></div></details>`).join('')
      : s.say;
    $('#try p').innerHTML = s.tryIt || '';
    if (s.play) $('#try').append($('#play'));
    $('#check').innerHTML = '';
    if (s.check) quiz(s.check);
    const after = ORDER[ORDER.indexOf(name) + 1];
    $('#back').hidden = n === 1;
    $('#next').textContent = n < steps.length ? `Next: ${steps[n].title}` : after ? `Next lesson: ${TITLES[after]}` : 'Explore freely';
    $('#next').onclick = () => location.hash = n < steps.length ? `${name}/${n + 1}` : after ? `${after}/1` : `${name}/explore`;
    $('#back').onclick = () => location.hash = `${name}/${n - 1}`;
  }
  mount(sameView);
  $('#lesson').scrollTop = 0;
  scrollTo(0, 0);
  if (!free && sameView) $('#lesson h2').focus({ preventScroll: true }); // so screen readers start at the new step
}
const lastStep = {}; // where to return after exploring
$('#mode').onclick = () => {
  const [name, n] = place;
  if (n !== 'explore') lastStep[name] = n;
  location.hash = n === 'explore' ? `${name}/${lastStep[name] || 1}` : `${name}/explore`;
};
$$('[data-watch]').forEach(b => b.onclick = () => {
  watching = !!b.dataset.watch;
  setTraining(false);
  setPlaying(false);
  mount();
});
$$('nav button').forEach(b => b.onclick = () => location.hash = `${b.dataset.model}/1`);
addEventListener('hashchange', render);
render();
