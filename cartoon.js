// The cartoons: one short scene for each lesson step, drawn as SVG and played like a video.
// A scene is { say: [captions], draw(b, t) }. Each caption is one beat, timed by its length.
// draw is a pure function of time, so pausing and dragging the bar need no extra code:
//   b(k) goes from 0 to 1 while beat k plays, b(k, from, to) does it within part of the beat, t is seconds.
// Pictures, weights and results come from the trained networks, so they match the lessons.
// The captions quote some of these numbers as text: check them if you ever retrain with train.js.
const CARTOONS = (() => {
  const INK = '#14242b', SAND = '#ece2cb', SUN = '#f2c14e', GROUND = 318;
  const mix = (a, b, u) => a + (b - a) * u, clip = u => Math.max(0, Math.min(1, u));
  const range = (n, f) => Array.from({ length: n }, (_, k) => f(k)), each = (n, f) => range(n, f).join('');
  const pct = v => Math.round(v * 100) + '%';

  // ---------- Real data ----------
  const two = testSet[8][0], bitmap = rows => Float64Array.from(rows.join(''), c => +(c === '#'));
  const face = bitmap(['..............', '....######....', '...#......#...', '..#........#..', '.#..#....#..#.', '.#..........#.', '.#..........#.',
    '.#..#....#..#.', '.#...####...#.', '..#........#..', '...#......#...', '....######....', '..............', '..............']);
  const conv = load(new ConvNet(), TRAINED.cnn), odd = conv.forward(face).y, oddTop = odd.indexOf(maxOf(odd)), seen = conv.forward(two);
  const filter = m => conv.W1.w.slice(m * 9, m * 9 + 9), map1 = m => seen.c1.slice(m * 144, m * 144 + 144), pool1 = m => seen.p1.slice(m * 36, m * 36 + 36);
  const TOP = maxOf(seen.c1); // one color scale for all feature maps
  const seq = [[0.3, 0], [0.8, 1], [-0.4, 0], [0.1, 0], [-0.6, 0], [-0.7, 1], [0.5, 0], [0.9, 0], [0.2, 1], [-0.9, 0], [-0.3, 0], [0.6, 0]];
  const steps = load(new LSTM(), TRAINED.lstm).forward(seq), U = 2; // follow unit 3, like the lesson
  const autos = Object.fromEntries([2, 8, 32].map(n => [n, load(new Autoencoder(meanDigit, n), TRAINED['ae' + n])]));
  const ae2 = autos[2], run2 = ae2.forward(two), rebuilt = run2.h[4], code = run2.h[2], faceBack = ae2.forward(face).h[4];
  const spots = testSet.slice(0, 150).map(([x, y]) => [...ae2.encode(x), y]);
  const readerPic = j => ae2.W[0].w.slice(j * 196, j * 196 + 196), sheetPic = j => range(196, k => ae2.W[3].w[k * 64 + j] * run2.h[3][j]);
  const sheets = range(64, j => j).sort((a, b) => run2.h[3][b] - run2.h[3][a]);
  const stacked = n => range(196, k => { let z = ae2.b[3].w[k]; for (const j of sheets.slice(0, n)) z += ae2.W[3].w[k * 64 + j] * run2.h[3][j]; return 1 / (1 + Math.exp(-z)); });

  // ---------- Drawing kit ----------
  const T = (x, y, s, size = 20, o = '') => `<text x="${x}" y="${y}" font-size="${size}" ${o}>${s}</text>`;
  const N = (x, y, s, size = 20, o = '') => T(x, y, s, size, `class="n" ${o}`);
  const line = (d, color = INK, w = 3, o = '') => `<path d="${d}" fill="none" stroke="${color}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" ${o}/>`;
  const rect = (x, y, w, h, fill = '#fff', o = '') => `<rect x="${x}" y="${y}" width="${Math.max(0, w)}" height="${Math.max(0, h)}" rx="6" fill="${fill}" stroke="${INK}" stroke-width="3" ${o}/>`;
  const dot = (x, y, r, fill = INK, o = '') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" ${o}/>`;
  const fade = (u, s) => u <= 0 ? '' : u >= 1 ? s : `<g opacity="${u.toFixed(3)}">${s}</g>`;
  const pop = (u, x, y, s) => { // grow in around a point, with a little bounce
    if (u <= 0) return '';
    const k = u >= 1 ? 1 : 1 + 2.7 * (u - 1) ** 3 + 1.7 * (u - 1) ** 2;
    return `<g transform="translate(${x} ${y}) scale(${Math.max(0.01, k).toFixed(3)}) translate(${-x} ${-y})">${s}</g>`;
  };
  const chip = (x, y, v, scale = 1, label = '') => rect(x - 34, y - 17, 68, 34, css(v / scale)) + N(x, y, fmt(v), 19, `fill="${inkOn(v / scale)}"`) + (label && T(x, y - 26, label, 17));
  const arrow = (x1, y1, x2, y2, color = INK, w = 4) => {
    const a = Math.atan2(y2 - y1, x2 - x1), p = s => `${x2 - 13 * Math.cos(a + s)} ${y2 - 13 * Math.sin(a + s)}`;
    return line(`M${x1} ${y1}L${x2} ${y2}M${p(0.5)}L${x2} ${y2}L${p(-0.5)}`, color, w);
  };
  const bubble = (x, y, s, tx, ty, size = 21) => { // (tx, ty): who is speaking
    const w = s.length * size * 0.56 + 30, d = Math.sign(tx - x) * Math.min(Math.abs(tx - x), w / 2 - 24);
    return `<path d="M${x + d - 9} ${y + 18}L${tx} ${ty}L${x + d + 9} ${y + 18}" fill="#fff" stroke="${INK}" stroke-width="3" stroke-linejoin="round"/><rect x="${x - w / 2}" y="${y - 21}" width="${w}" height="42" rx="21" fill="#fff" stroke="${INK}" stroke-width="3"/>
      <path d="M${x + d - 7} ${y + 18}h14" stroke="#fff" stroke-width="5"/>${T(x, y + size * 0.36, s, size)}`;
  };
  // A picture made of numbers. nums writes the values, upTo stops early, lines draws the grid.
  const grid = (x, y, cell, vals, cols, scale = 1, { nums, upTo = Infinity, lines } = {}) => {
    const rows = vals.length / cols, w = cols * cell, h = rows * cell;
    let s = `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="#fff"/>`;
    vals.forEach((v, k) => {
      if (k >= upTo) return;
      const cx = x + k % cols * cell, cy = y + (k / cols | 0) * cell;
      if (Math.abs(v / scale) > 0.02) s += `<rect x="${cx}" y="${cy}" width="${cell + 0.3}" height="${cell + 0.3}" fill="${css(v / scale)}"/>`;
      if (nums) s += N(cx + cell / 2, cy + cell / 2, fmt(v), nums, `fill="${inkOn(v / scale)}"`);
    });
    if (lines) s += line(each(cols - 1, k => `M${x + (k + 1) * cell} ${y}v${h}`) + each(rows - 1, k => `M${x} ${y + (k + 1) * cell}h${w}`), INK, 1, `opacity="${0.25 * lines}"`);
    return s + `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="${INK}" stroke-width="3" stroke-linejoin="round"/>`;
  };
  const frame = (x, y, w, h, color = INK) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="#fff" stroke-width="7"/><rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="${color}" stroke-width="3.5"/>`;
  const floor = (fill = '#cbd6da') => `<rect x="-900" y="${GROUND - 4}" width="2440" height="400" fill="${fill}"/>`;

  // The hero. v colors the body, L and R are where the hands reach, y is the middle of the body.
  function pip(x, y, r, t, { v = 0, mood = 'smile', look = [0, 0], L, R, walk = 0, legs = true, beret, num } = {}) {
    const ink = inkOn(v), lean = Math.sin(t * 2.2 + x) * 1.2, sw = Math.sin(walk * 9) * r * 0.3 * !!walk, w = Math.max(2, r * 0.085), foot = y + r + r * 0.36;
    y += lean * 0.6;
    const hand = (to, side) => {
      const [hx, hy] = to || [x + side * r * 1.38, y + r * 0.5 + lean], sx = x + side * r * 0.9, sy = y + r * 0.2;
      return line(`M${sx} ${sy}Q${(sx + hx) / 2 + side * r * 0.12} ${(sy + hy) / 2 + r * 0.22} ${hx} ${hy}`, INK, w * 1.25) + dot(hx, hy, r * 0.12);
    };
    const eye = s => {
      const ex = x + s * r * 0.34, ey = y - r * 0.14;
      return (t * 0.31 + x * 0.017) % 1 < 0.035 ? line(`M${ex - r * 0.16} ${ey}h${r * 0.32}`, ink, w)
        : dot(ex, ey, r * 0.2, '#fff', `stroke="${INK}" stroke-width="${w * 0.7}"`) + dot(ex + look[0] * r * 0.09, ey + look[1] * r * 0.09, r * 0.1);
    };
    const my = y + r * 0.34, q = r * 0.24, mouth = {
      smile: line(`M${x - q} ${my}Q${x} ${my + q * 1.1} ${x + q} ${my}`, ink, w), flat: line(`M${x - q} ${my + 3}h${q * 2}`, ink, w),
      sad: line(`M${x - q} ${my + q * 0.6}Q${x} ${my - q * 0.6} ${x + q} ${my + q * 0.6}`, ink, w), oh: `<ellipse cx="${x}" cy="${my + 2}" rx="${q * 0.5}" ry="${q * 0.7}" fill="${ink}"/>`,
      grin: `<path d="M${x - q * 1.2} ${my - 2}h${q * 2.4}Q${x} ${my + q * 2} ${x - q * 1.2} ${my - 2}Z" fill="${INK}" stroke="${ink}" stroke-width="${w * 0.5}" stroke-linejoin="round"/>`,
    }[mood];
    const hair = beret ? `<ellipse cx="${x - r * 0.1}" cy="${y - r * 0.88}" rx="${r * 0.72}" ry="${r * 0.26}" fill="${INK}"/>${line(`M${x - r * 0.05} ${y - r * 1.05}v${-r * 0.2}`, INK, w * 1.3)}`
      : [-0.55, 0, 0.55].map((a, k) => { // dendrites
        const a2 = a * 1.25 + Math.sin(t * 2 + k) * 0.06, px = x + Math.sin(a2) * r * 1.42, py = y - Math.cos(a2) * r * 1.42;
        return line(`M${x + Math.sin(a) * r * 0.95} ${y - Math.cos(a) * r * 0.95}L${px} ${py}`, INK, w) + dot(px, py, r * 0.09);
      }).join('');
    return (legs ? `<ellipse cx="${x}" cy="${foot + 2}" rx="${r * 0.85}" ry="${r * 0.13}" fill="${INK}" opacity=".14"/>` +
      [-1, 1].map(s => line(`M${x + s * r * 0.36} ${y + r * 0.85}L${x + s * r * 0.36 + s * sw} ${foot - Math.max(0, s * sw) * 0.4}h${r * 0.16}`, INK, w * 1.25)).join('') : '') +
      hair + hand(L, -1) + hand(R, 1) + dot(x, y, r, css(v), `stroke="${INK}" stroke-width="${w}"`) + eye(-1) + eye(1) + mouth + (num === undefined ? '' : chip(x, y - r - 42, num, 1.3));
  }
  const stand = (x, r, t, o) => pip(x, GROUND - r * 1.36, r, t, o);

  // ---------- Places and props ----------
  const beach = t => `<rect x="-900" y="236" width="2440" height="90" fill="#bcd2d4"/>` + each(9, k => line(`M${-60 + k * 95 + Math.sin(t + k) * 6} ${252 + k % 3 * 16}q12 -7 24 0`, '#fff', 3)) + floor(SAND);
  const sunIcon = (x, y, r, t) => each(8, k => { const a = k * Math.PI / 4 + t * 0.4; return line(`M${x + Math.cos(a) * r * 1.35} ${y + Math.sin(a) * r * 1.35}L${x + Math.cos(a) * r * 1.7} ${y + Math.sin(a) * r * 1.7}`, INK, 3); }) + dot(x, y, r, SUN, `stroke="${INK}" stroke-width="3"`);
  const windIcon = (x, y, t) => [[-12, 26], [0, 38], [12, 22]].map(([dy, w], k) => line(`M${x - 20 + Math.sin(t * 3 + k) * 4} ${y + dy}h${w}q9 0 7 -8`, INK, 3)).join('');
  const umbrellas = (n, u) => each(10, k => pop(k < n ? clip(u * n - k) : 0, 262 + k * 38, 316, line(`M${262 + k * 38} 316v-34`) + `<path d="M${244 + k * 38} 284a18 18 0 0 1 36 0Z" fill="${k % 2 ? '#fff' : SUN}" stroke="${INK}" stroke-width="3" stroke-linejoin="round"/>`));
  const bar = (x, y, w, u, label, val) => T(x - 12, y + 19, label, 19, 'text-anchor="end"') + rect(x, y, w, 26) + rect(x, y, w * u, 26, INK) + N(x + w + 40, y + 14, val);
  const letter = (x, y, k, color = '#fff') => { const w = 46 * k, h = 32 * k; return rect(x - w / 2, y - h / 2, w, h, color, `style="stroke-width:${Math.max(1, 3 * k)}"`) + line(`M${x - w / 2} ${y - h / 2}L${x} ${y + h * 0.12}L${x + w / 2} ${y - h / 2}`, INK, Math.max(1, 3 * k)); };
  const board = (x, y, v, label = 'Memory', o = 1) => rect(x - 50, y - 38, 100, 76, '#fff') + T(x, y - 14, label, 17) + fade(o, rect(x - 34, y - 6, 68, 34, css(v / 0.3)) + N(x, y + 11, fmt(v), 19, `fill="${inkOn(v / 0.3)}"`));
  const flag = (x, y, t) => line(`M${x} ${y}v-44`) + `<path d="M${x} ${y - 44}q22 ${-6 + Math.sin(t * 4) * 3} 46 2v24q-24 ${-6 + Math.sin(t * 4) * 3} -46 0Z" fill="${INK}" stroke="${INK}" stroke-width="3" stroke-linejoin="round"/>` + T(x + 23, y - 27, 'Write', 15, 'fill="#fff"');
  const belt = (pos, t) => rect(-900, 262, 2440, 22, '#fff') + each(18, k => { const x = -40 + k * 44 - (pos * 150 % 44); return dot(x, 273, 6, '#fff', `stroke="${INK}" stroke-width="3"`); }) +
    seq.slice(0, 8).map(([v, w], k) => { const x = 320 + (k - pos) * 150; return x < -80 || x > 720 ? '' : (w ? flag(x + 28, 226, t) : '') + chip(x, 244, v); }).join('');
  // A tank of memory, a pipe, and a gate plate in the pipe that is open by the given share.
  const tank = (x, level, label) => rect(x, 110, 120, 130) + (level > 0.01 ? `<rect x="${x + 3}" y="${238 - 124 * level}" width="114" height="${124 * level}" rx="4" fill="${css(0.55)}"/>` : '') + T(x + 60, 98, label, 19) + N(x + 60, 178, pct(level), 24);
  const hill = w => (1 / (1 + Math.exp(0.04 - 0.9 * w)) - 0.7) ** 2, hx = w => 60 + (w + 3) * 52, hy = w => 292 - hill(w) * 430;
  const descend = (rate, n) => { const p = [-1.5]; for (let k = 0; k < n; k++) { const w = p[k], y = 1 / (1 + Math.exp(0.04 - 0.9 * w)); p.push(Math.min(7.4, w - rate * 2 * (y - 0.7) * y * (1 - y) * 0.9)); } return p; };
  const good = descend(5, 10), wild = descend(40, 3);
  const hop = (path, u, high) => { const q = Math.min(path.length - 1.0001, u * (path.length - 1)), k = q | 0, f = q - k, w = mix(path[k], path[k + 1], f); return [hx(w), mix(hy(path[k]), hy(path[k + 1]), f) - Math.sin(f * Math.PI) * high, w]; };
  const codeMap = (x, y, S, spread = 1, own) => rect(x, y, S, S) + spots.map(([a, b, d]) => N(x + (a * spread + 1) / 2 * (S - 24) + 12, y + (1 - b * spread) / 2 * (S - 24) + 12, d, 13, `fill="${own === undefined || own === d ? INK : '#a9b8bf'}"`)).join('');

  return {
    basics: [
      { say: ['This is Pip. Pip is a neuron, and guesses how full the beach will be.', 'Two numbers come in: sunshine 0.90 and wind 0.40.', 'Pip multiplies each one by a weight. Sunshine helps, so its weight is positive. Wind hurts, so its weight is negative.', 'Then Pip adds everything up, plus a bias of 0.20. The sum is 0.96, and Pip lights up.'],
        draw(b, t) {
          const come = b(1, 0, 0.5), mul = b(2, 0.25, 0.8), go = b(3, 0, 0.55), px = 470, py = 230;
          const card = (y, icon, v, w, u) => { const x = mix(-140, 120, come), cx = mix(x + 6, px, go), cy = mix(y, py, go); return fade(come, icon(x - 62, y)) + (b(2) > 0 && go < 1 ? fade(b(2, 0, 0.2) * (1 - go), line(`M${x + 44} ${y}L${px - 50} ${py - 6}`, css(Math.sign(w)), 2 + Math.abs(w) * 4) + T(280, y < 150 ? 118 : 244, `× ${fmt(w)}`, 24)) : '') + (go < 1 ? chip(cx, cy, mix(v, v * w, mul)) : ''); };
          return beach(t) + stand(px, 48, t, { v: 0.75 * b(3, 0.5, 0.8), mood: b(3, 0.55, 0.6) ? 'grin' : 'smile', R: b(1) ? null : [px + 74, 170 + Math.sin(t * 9) * 12], look: b(1) ? [-1, -0.4] : [0, 0], num: b(3, 0.6, 0.7) ? 0.96 : undefined }) +
            card(80, (x, y) => sunIcon(x, y, 15, t), 0.9, 1.2) + card(190, (x, y) => windIcon(x, y, t), 0.4, -0.8) + (b(3) && go < 1 ? chip(px, mix(40, py, go), 0.2, 1, 'Bias') : '');
        } },
      { say: ['The sum is 0.96 this time. But a sum can be anything, even 40, or −7.', 'The beach question needs an answer from 0 (empty) to 1 (full).', 'So Pip sends the sum through a bent curve. This is the activation function. This one is called sigmoid.', '0.96 goes in and 0.72 comes out. Pip says: 72% full!'],
        draw(b, t) {
          const big = b(0, 0.45, 0.55) - b(0, 0.7, 0.8), low = b(0, 0.7, 0.8) - b(0, 0.95, 1), num = b(0) < 1 && big > 0.5 ? 40 : b(0) < 1 && low > 0.5 ? -7 : 0.96, r = 44 + 20 * big - 14 * low;
          const X = z => 420 + z * 26, Y = z => 206 - 130 * sig(z), z = mix(-6, 0.96, b(2, 0.3, 1)), out = b(3, 0, 0.35);
          return beach(t) + fade(b(1, 0, 0.3), rect(264, 60, 312, 160) + N(250, 80, '1', 20) + N(250, 202, '0', 20) + T(306, 46, 'full', 18) + T(312, 240, 'empty', 18) + line('M268 76H572M268 206H572', '#c6d1d6', 2)) +
            fade(b(2, 0, 0.25), line('M' + range(61, k => `${X(k / 5 - 6)} ${Y(k / 5 - 6)}`).join('L'), INK, 5) + (b(2, 0.25, 0.3) ? dot(X(z), Y(z), 11, css(0.75), `stroke="${INK}" stroke-width="3"`) : '')) +
            fade(out, line(`M${X(0.96)} ${Y(0.96)}H576`, INK, 3, 'stroke-dasharray="2 8"') + N(606, Y(0.96), '0.72', 21)) + umbrellas(7, b(3, 0.3, 0.9)) +
            stand(120, r, t, { v: num < 0 ? -0.8 : num > 1 ? 1 : 0.72, mood: big > 0.5 ? 'oh' : low > 0.5 ? 'sad' : out ? 'grin' : 'smile', look: [b(1) ? 1 : 0, 0], num: out ? undefined : num }) + pop(b(3, 0.15, 0.4), 130, 160, bubble(130, 160, '72% full!', 124, 204));
        } },
      { say: ['A new Pip starts with random weights. So the guess is poor: 26% full.', 'Then the real answer arrives. The beach was 70% full.', 'The gap is 0.44. Squared, that gives 0.19. This number is the loss: how wrong Pip was.', 'With better weights the gap gets smaller. No gap, no loss!'],
        draw(b, t) {
          const u = b(3, 0.1, 0.7), g = mix(0.261, 0.7, u), l = (g - 0.7) ** 2;
          return beach(t) + umbrellas(7, b(1, 0.1, 0.7)) + stand(120, 44, t, { v: g, mood: u > 0.9 ? 'grin' : b(2) ? 'sad' : b(1) ? 'oh' : 'smile', look: b(1) ? [1, -0.3] : [0, 0] }) +
            (u < 1 && b(1) < 0.5 ? pop(b(0, 0.35, 0.55), 130, 160, bubble(130, 160, '26% full?', 124, 204)) : '') +
            fade(b(0, 0.6, 0.8), bar(330, 40, 200, g, 'Guess', fmt(g))) + fade(b(1, 0.1, 0.3), bar(330, 80, 200, 0.7, 'Truth', '0.70')) +
            fade(b(2, 0.05, 0.25), u < 0.98 ? rect(330 + 200 * g, 118, 200 * (0.7 - g), 14, css(-0.8)) + T(330 + 100 * (g + 0.7), 156, 'gap', 19) : '') + pop(b(2, 0.4, 0.6), 430, 192, rect(330, 170, 240, 44) + T(400, 199, 'Loss', 22) + N(500, 193, fmt(l), 26));
        } },
      { say: ['Every weight gives a loss. Picture it as a hill: high up means very wrong.', 'It is foggy, so Pip cannot see the valley. But Pip can feel the slope underfoot. That slope is the gradient.', 'So Pip takes a step downhill, feels the slope again, and takes the next step.', 'How big are the steps? That is the learning rate. Too big, and Pip flies right over the valley!', 'With a good step size Pip arrives at the bottom: the smallest loss.'],
        draw(b, t) {
          const [x, y, w] = b(4) ? hop(good, mix(0.7, 1, b(4, 0, 0.4)), 12) : b(3) ? hop(wild, b(3, 0.25, 0.95), 80) : hop(good, b(2, 0.05, 1) * 0.7, 18), fog = b(1, 0, 0.3) * (1 - b(4, 0, 0.3)), sl = (hy(w + 0.1) - hy(w - 0.1)) / (hx(w + 0.1) - hx(w - 0.1));
          const jump = b(3) && !b(4);
          return `<path d="M-900 ${hy(-3)}L${range(61, k => `${hx(k / 6 - 3)} ${hy(k / 6 - 3)}`).join('L')}L1540 ${hy(7)}V700H-900Z" fill="#cbd6da" stroke="${INK}" stroke-width="4"/>` +
            T(320, 342, 'Sunshine weight', 18) + T(24, 60, 'Loss', 18, 'text-anchor="start"') + arrow(40, 200, 40, 72, INK, 3) +
            (b(4) ? pop(b(4, 0.3, 0.6), hx(good.at(-1)) + 40, 290, line(`M${hx(good.at(-1)) + 40} ${hy(1.6)}v-60`) + `<path d="M${hx(good.at(-1)) + 40} ${hy(1.6) - 60}l34 12l-34 12Z" fill="${SUN}" stroke="${INK}" stroke-width="3"/>`) : '') +
            pip(x, y - 30, 22, t, { mood: b(4) ? 'grin' : jump ? 'oh' : 'smile', look: [jump ? 1 : 0.6, 1], v: clip(hill(w) * 2), L: jump ? [x - 34, y - 58] : null, R: jump ? [x + 34, y - 58] : null }) +
            fade(b(1, 0.35, 0.6) * (1 - b(3, 0, 0.1)), line(`M${x - 44} ${y - sl * 44}L${x + 44} ${y + sl * 44}`, css(1), 6) + T(x + 64, y - 34, 'slope', 20, 'text-anchor="start"')) +
            (fog > 0 ? each(6, k => `<ellipse cx="${x + 150 + k * 78 + Math.sin(t * 0.7 + k) * 14}" cy="${150 + k % 3 * 58}" rx="96" ry="42" fill="#fff" opacity="${fog * 0.75}"/>`) : '');
        } },
      { say: ['One Pip can only weigh up a few numbers.', 'Put many Pips side by side, and you have a layer.', 'Each layer hands its numbers to the next one. Now it is a network.', 'The three models use the same Pips. Only the wiring is different: a sliding window, a memory, or a narrow middle.'],
        draw(b, t) {
          const end = b(3, 0, 0.2), cols = [[110, 3], [320, 4], [530, 2]], at = (c, k) => [cols[c][0], 60 + (k + 0.5) * 240 / cols[c][1]];
          const glow = (c, k) => b(2) ? clip(Math.sin(t * 2.4 - c * 1.3 + k * 0.5)) * 0.8 : 0, show = (c, k) => c === 1 ? k === 1 ? 1 : b(1, 0.1 * k, 0.3 + 0.1 * k) : b(2, 0.05 + 0.1 * k, 0.3 + 0.1 * k);
          let wires = '';
          for (const c of [0, 1]) for (let i = 0; i < cols[c][1]; i++) for (let j = 0; j < cols[c + 1][1]; j++) {
            const [x1, y1] = at(c, i), [x2, y2] = at(c + 1, j), u = (t * 0.6 + i * 0.13 + j * 0.2) % 1;
            wires += line(`M${x1 + 28} ${y1}L${x2 - 28} ${y2}`, '#7f929b', 2) + dot(mix(x1 + 28, x2 - 28, u), mix(y1, y2, u), 4, css(0.9));
          }
          const three = [['ConvNN', 110, grid(50, 90, 8.6, two, 14) + frame(50 + ((t * 1.2 | 0) % 11) * 8.6, 90 + 5 * 8.6, 25.8, 25.8) + pip(110, 256, 24, t, { v: 0.4, legs: false })],
            ['LSTM', 320, line('M270 120h100', INK, 4) + rect(290, 92, 60, 56) + T(320, 127, 'note', 18) + line(`M356 108q50 -40 0 -56h-72q-50 16 0 56`, INK, 4) + dot(320 + Math.cos(t * 2) * 50, 72 + Math.sin(t * 2) * 18, 7, css(0.9)) + pip(320, 256, 24, t, { v: 0.2, L: [296, 168], R: [344, 168], legs: false })],
            ['Autoencoder', 530, `<path d="M455 88L522 122V146L455 180ZM605 88L538 122V146L605 180Z" fill="#fff" stroke="${INK}" stroke-width="3" stroke-linejoin="round"/>` + dot(mix(465, 595, t * 0.5 % 1), 134, 7, css(0.9)) + pip(505, 256, 24, t, { legs: false }) + pip(562, 256, 24, t, { legs: false, beret: true })]];
          return fade(1 - end, fade(b(2, 0.2, 0.5), wires) + cols.map(([, n], c) => each(n, k => { const [x, y] = at(c, k); return pop(show(c, k), x, y, pip(x, y, 24, t, { v: glow(c, k), legs: false })); })).join('') + fade(b(1, 0.4, 0.7), T(320, 336, 'one layer', 20))) +
            three.map(([name, x, art], k) => pop(b(3, 0.15 + k * 0.2, 0.4 + k * 0.2), x, 170, art + T(x, 326, name, 23))).join('');
        } },
    ],

    cnn: [
      { say: ['You look at this and see a 2 right away.', 'A computer only gets a grid of numbers: 14 rows with 14 numbers each.', '0 is blank paper and 1 is full ink.', 'That makes 196 numbers. One wire from every number to every neuron? What a mess!'],
        draw(b, t) {
          const part = range(25, k => two[(3 + (k / 5 | 0)) * 14 + 5 + k % 5]), mess = b(3, 0.2, 0.8);
          return floor() + grid(40, 50, 15, two, 14, 1, { lines: b(1, 0, 0.3) }) + stand(560, 42, t, { mood: b(3) ? 'sad' : b(1) ? 'oh' : 'smile', look: [-1, -0.4], v: b(3) ? 0.6 * mess : 0 }) +
            (b(1) ? '' : pop(b(0, 0.3, 0.5), 500, 150, bubble(500, 150, 'A two!', 548, 212))) +
            fade(b(1, 0.2, 0.5) * (1 - b(3, 0, 0.15)), frame(40 + 5 * 15, 50 + 3 * 15, 75, 75) + line('M190 95L290 40M190 170L290 240', INK, 2) + grid(290, 40, 40, part, 5, 1, { nums: 14, lines: 1 })) +
            fade(b(2, 0, 0.25) * (1 - b(3, 0, 0.15)), chip(280, 284, 0) + T(322, 290, 'paper', 18, 'text-anchor="start"') + chip(412, 284, 1) + T(454, 290, 'ink', 18, 'text-anchor="start"')) +
            (b(3) ? each(90, k => k / 90 < mess ? line(`M${47 + k * 5 % 14 * 15} ${57 + k * 3 % 14 * 15}C${300 + Math.sin(k * 7) * 90} ${60 + k * 37 % 240} ${400 + Math.cos(k * 5) * 70} ${40 + k * 53 % 260} ${524 + k % 5 * 4} ${238 + k % 7 * 6}`, INK, 1.3, 'opacity=".6"') : '') : '');
        } },
      { say: ['So this Pip looks through a small window: only 3 × 3 pixels at a time.', 'Each pixel is multiplied by the weight on top of it. These 9 weights are the filter.', 'Add it all up: 3.49. That is a strong match! Pip writes it down on a new sheet.', 'Then the window slides on by one pixel, again and again. The new sheet is called a feature map.'],
        draw(b, t) {
          const slide = b(3, 0.08, 0.95), k = slide ? Math.min(143, slide * 144 | 0) : 9 * 12 + 7, r = k / 12 | 0, c = k % 12, wx = 30 + c * 12, wy = 34 + r * 12, px = range(9, q => two[(r + (q / 3 | 0)) * 14 + c + q % 3]), sum = seen.c1[4 * 144 + k], fly = b(2, 0.45, 0.8);
          return floor() + grid(30, 34, 12, two, 14) + grid(462, 46, 12, map1(4), 12, TOP, { upTo: slide ? k + 1 : 0 }) + (!slide && fly >= 1 ? `<rect x="${462 + 84}" y="${46 + 108}" width="12" height="12" fill="${css(1)}"/>` : '') + fade(b(2, 0.1, 0.3), T(534, 216, 'Feature map', 19)) +
            pop(b(0, 0.25, 0.5), wx + 18, wy + 18, frame(wx, wy, 36, 36)) + stand(mix(90, 150, slide ? c / 12 : 0.5), 32, t, { v: clip(sum / TOP) * (b(2) ? 1 : 0), L: b(0, 0.25, 0.5) ? [wx + 18, wy + 40] : null, look: [0, -1], mood: b(2) && !slide ? 'grin' : 'smile' }) +
            fade(b(1, 0, 0.2), T(308, 26, 'Pixels', 18) + grid(248, 34, 40, px, 3, 1, { nums: 13, lines: 1 }) + T(308, 174, '× filter', 18) + grid(248, 182, 40, filter(4), 3, 1.4, { nums: 13, lines: 1 })) +
            (slide ? chip(415, 170, sum, TOP) : b(2) && fly < 1 ? pop(b(2, 0.1, 0.3), 412, 170, chip(mix(412, 552, fly), mix(170, 160, fly), 3.49, TOP)) : '');
        } },
      { say: ['This Pip has filter 5: orange on top, blue below. It lights up at the bottom edge of flat strokes.', 'This one has filter 6: blue on the left, orange on the right. It lights up at the left edge of upright strokes.', 'Eight filters give eight maps of the same picture.', 'Nobody designed these filters. The network found them by training.'],
        draw(b, t) {
          const one = (m, x, u, glad) => fade(u, stand(x, 38, t, { v: 0.7 * glad, mood: glad > 0.5 ? 'grin' : 'smile', L: [x - 62, 196], R: [x + 62, 206], look: [0, -0.6] }) + grid(x - 100, 120, 24, filter(m), 3, 1.4, { lines: 1 }) + T(x - 64, 110, `Filter ${m + 1}`, 18) + grid(x + 4, 92, 9, map1(m), 12, TOP, { upTo: glad * 144 }));
          const all = b(2, 0, 0.2);
          return floor() + fade(1 - all, grid(264, 14, 8, two, 14) + one(4, 130, b(0, 0, 0.2), b(0, 0.35, 0.8)) + one(5, 510, b(1, 0, 0.2), b(1, 0.35, 0.8))) +
            (all ? each(8, m => { const x = 84 + m % 4 * 158, y = m < 4 ? 24 : 168; return pop(b(2, 0.1 + m * 0.07, 0.3 + m * 0.07), x, y + 50, grid(x - 20, y, 7.5, map1(m), 12, TOP) + grid(x - 58, y + 4, 11, filter(m), 3, 1.4) + pip(x - 42, y + 68, 14, t, { legs: false, v: b(3) ? 0.6 : 0.3, mood: b(3) ? 'grin' : 'smile', look: [1, -0.5] })); }) : '');
        } },
      { say: ['Four neighbors from the map step up: 0.00, 0.00, 3.33 and 3.49.', 'Only the strongest one may go on. This is max pooling.', 'Do that for every block of 2 × 2, and the map shrinks from 12 × 12 to 6 × 6.', 'The message survives: there is a flat stroke around here. Only the exact position is lost.'],
        draw(b, t) {
          const vals = [0, 0, 3.33, 3.49], next = b(2, 0, 0.15), k = Math.min(35, b(2, 0.15, 0.95) * 36 | 0), r = k / 6 | 0, c = k % 6;
          return floor() + fade(1 - next, vals.map((v, k) => { const x = 110 + k * 140, h = v * 30, u = b(0, k * 0.12, 0.25 + k * 0.12), win = k === 3, out = b(1, 0.1, 0.4), y = GROUND - h * u; return fade(win ? 1 : 1 - 0.65 * out, rect(x - 44, y, 88, h * u + 2, '#fff') + pip(x, y - 40 - (win ? Math.abs(Math.sin(t * 6)) * 14 * out : 0), 30, t, { v: v / TOP * u, mood: out ? win ? 'grin' : 'sad' : 'smile', legs: true, L: win && out ? [x - 40, y - 84] : null, R: win && out ? [x + 40, y - 84] : null }) + N(x, h ? y + 26 : y + 24, fmt(v), 22)); }).join('')) +
            fade(next, grid(50, 60, 17, map1(4), 12, TOP) + (b(3) ? '' : frame(50 + c * 34, 60 + r * 34, 34, 34)) + arrow(276, 162, 330, 162) + grid(356, 94, 22, pool1(4), 6, TOP, { upTo: k + 1, lines: 1 }) + T(152, 48, '12 × 12', 20) + T(422, 82, '6 × 6', 20) + stand(570, 36, t, { v: 0.6, mood: b(3) ? 'grin' : 'smile', look: [-1, -0.3], L: b(3) ? [496, 204] : null }) + (b(3) ? pop(b(3, 0.1, 0.35), 540, 150, bubble(556, 150, 'Here!', 566, 218)) : ''));
        } },
      { say: ['A Pip in the second layer reads all 8 small maps at once.', 'A flat stroke here and an upright stroke there? Together that makes a corner!', 'It also sees more of the picture. Its area is 8 × 8 pixels, not 3 × 3. That is its receptive field.', 'So each layer builds on the one before: strokes, then corners, then whole digits.'],
        draw(b, t) {
          const far = b(2, 0, 0.15), last = b(3, 0, 0.15), hit = b(1, 0.1, 0.35), art = [['strokes', 'M-26 0H26'], ['corners', 'M-22 -20V20H22'], ['digits', 'M-20 -18Q0 -40 18 -18Q22 -4 -22 26H24']];
          return floor() + fade(1 - far, each(8, m => { const x = 40 + m % 4 * 88, y = m < 4 ? 40 : 150, on = m === 4 || m === 5; return fade(on ? 1 : 1 - 0.7 * hit, grid(x, y, 12, pool1(m), 6, TOP) + frame(x + 12, y + 24, 36, 36) + line(`M${x + 48} ${y + 42}L506 236`, on && hit ? css(1) : '#7f929b', on && hit ? 4 : 1.5, 'opacity=".7"')); }) + stand(550, 44, t, { v: hit * 0.9, mood: hit > 0.5 ? 'grin' : 'smile', look: [-1, -0.5] }) + pop(b(1, 0.4, 0.6), 540, 130, bubble(530, 130, 'A corner!', 548, 206))) +
            fade(far * (1 - last), grid(70, 40, 17, two, 14, 1, { lines: 1 }) + frame(70 + 17, 40 + 17, 51, 51, INK) + pop(b(2, 0.25, 0.5), 206, 176, frame(70 + 17 * 4, 40 + 17 * 4, 136, 136, css(1))) + T(330, 88, '3 × 3: first layer', 20, 'text-anchor="start"') + fade(b(2, 0.3, 0.5), T(330, 186, '8 × 8: second layer', 20, 'text-anchor="start"')) + stand(560, 34, t, { look: [-1, -0.8], mood: 'oh' })) +
            fade(last, art.map(([name, d], k) => pop(b(3, 0.1 + k * 0.22, 0.35 + k * 0.22), 130 + k * 190, 130, rect(70 + k * 190, 70, 120, 120) + `<g transform="translate(${130 + k * 190} 130)">${line(d, INK, 9)}</g>` + T(130 + k * 190, 220, name, 21) + (k ? arrow(28 + k * 190, 130, 58 + k * 190, 130) : '') + stand(130 + k * 190, 22, t, { v: 0.2 + k * 0.3 }))).join(''));
        } },
      { say: ['The last layer has ten Pips, one for each digit.', 'Each one collects evidence for its own digit. More evidence, taller bar.', 'Softmax turns the evidence into shares that add up to 100%.', 'The 2 gets almost everything. So the answer is 2!'],
        draw(b, t) {
          const lo = Math.min(...seen.z3), hi = maxOf(seen.z3), soft = b(2, 0.2, 0.8);
          return floor() + each(10, k => { const x = 50 + k * 60, e = (seen.z3[k] - lo) / (hi - lo) * 0.85 + 0.08, v = mix(e * b(1, 0, 0.7), seen.y[k], soft), win = k === 2 && b(3) > 0, jump = win ? Math.abs(Math.sin(t * 5)) * 16 : 0;
            return pop(b(0, k * 0.06, 0.25 + k * 0.06), x, 270, rect(x - 17, 206 - 150 * v, 34, 150 * v + 1, k === 2 && soft > 0.5 ? css(1) : INK) + pip(x, 262 - jump, 21, t, { v: seen.y[k] * soft, mood: b(3) ? win ? 'grin' : 'flat' : 'smile', look: [0, b(1) ? -1 : 0], L: win ? [x - 28, 234 - jump] : null, R: win ? [x + 28, 234 - jump] : null }) + T(x, 340, k, 24)) + fade(b(2, 0.75, 0.9), N(x, 192 - 150 * v, pct(v), 15)); });
        } },
      { say: ['Step 1: look at 16 digits and guess. A new network is wrong most of the time.', 'Step 2: compare with the right answers. That gives the loss.', 'Step 3: go backward and find out which weights caused the mistakes. That is backpropagation.', 'Step 4: nudge every weight a little. Then start again.', 'After 80,000 examples it reads about 94 of 100 new digits correctly.'],
        draw(b, t) {
          const back = b(2), u = b(3, 0.05, 0.4) * 0.4 + b(4, 0, 0.6) * 0.6, good = b(4, 0.1, 0.6), start = [0.5, -0.8, 0.3, 0.9, 0.1, -0.6, -0.4, 0.7, -0.2], w = range(9, k => mix(start[k], filter(4)[k] / 1.4, u)), guess = [7, 1, 4, 0, 9, 3, 6, 5, 1, 2, 7, 8, 0, 4, 3, 6];
          return floor() + each(16, k => { const x = 24 + k % 4 * 52, y = 40 + (k / 4 | 0) * 62, d = testSet[20 + k], ok = k / 16 < good * 0.94 || (guess[k] === d[1]); return pop(b(0, k * 0.02, 0.2 + k * 0.02), x + 20, y + 20, grid(x, y, 2.9, d[0], 14)) + (b(1) ? pop(b(1, k * 0.03, 0.2 + k * 0.03), x + 36, y + 38, dot(x + 37, y + 38, 10, ok ? '#1d7a46' : INK) + line(ok ? `M${x + 32} ${y + 38}l4 4l6 -8` : `M${x + 33} ${y + 34}l8 8m0 -8l-8 8`, '#fff', 2.5)) : ''); }) +
            range(3, k => { const x = 300 + k * 62, y = 196, p = (back ? 1 - k / 2 : k / 2), lit = clip(Math.sin(t * 3.2 - p * 3)) * (back && b(3) < 1 && !b(3) ? 1 : 0.5); return (k < 2 ? line(`M${x + 22} ${y}H${x + 40}`, '#7f929b', 4) : '') + pip(x, y, 20, t, { legs: false, v: back && !b(3) ? -lit : lit, look: [back && !b(3) ? -1 : 1, 0] }); }).join('') +
            (back && !b(3) ? arrow(446, 146, 290, 146, css(-1), 5) + T(368, 132, 'whose fault?', 20) : !back ? arrow(290, 146, 446, 146) : '') +
            stand(560, 44, t, { v: 0.7 * good, mood: good > 0.5 ? 'grin' : b(1) && !b(3) ? 'sad' : 'smile', look: [-1, 0] }) + (b(1) ? '' : pop(b(0, 0.4, 0.6), 530, 130, bubble(530, 130, 'A seven?', 552, 206))) +
            (b(3) ? fade(b(3, 0, 0.15), grid(330, 40, 32, w, 3, 1, { lines: 1 }) + T(456, 92, 'weights', 19, 'text-anchor="start"')) : '') + fade(b(1, 0.3, 0.5), T(300, 286, good ? 'Right' : 'Loss', 20, 'text-anchor="start"') + rect(360, 268, 130, 24) + rect(360, 268, 130 * (b(4) ? 0.1 + 0.84 * good : 0.9 - 0.25 * b(3)), 24, good ? '#1d7a46' : INK)) ;
        } },
      { say: ['Show the network a clear digit, and it does very well.', 'But now somebody draws a face.', 'There is no button for "I do not know". It has to pick a digit.', `So it says: a ${oddTop}, ${pct(odd[oddTop])} sure. Completely wrong, and it still sounds confident.`],
        draw(b, t) {
          const f = b(1, 0, 0.25), pick = b(2) ? b(3) ? oddTop : (t * 2.5 | 0) * 7 % 10 : null, bx = k => 300 + k % 5 * 46, by = k => k < 5 ? 40 : 88;
          return floor() + rect(28, 28, 210, 210) + (f < 1 ? fade(1 - f, grid(35, 35, 14, two, 14)) : '') + fade(f, grid(35, 35, 14, face, 14)) + line('M70 240L48 316M196 240L218 316', INK, 5) +
            (b(2) ? each(10, k => pop(b(2, 0, 0.2), bx(k) + 19, by(k) + 19, rect(bx(k), by(k), 38, 38, pick === k ? INK : '#fff') + N(bx(k) + 19, by(k) + 20, k, 21, `fill="${pick === k ? '#fff' : INK}"`))) : '') +
            stand(430, 48, t, { v: b(3) ? 0.8 : b(1) ? 0 : 0.7, mood: b(3) ? 'grin' : b(2) ? 'flat' : b(1) ? 'oh' : 'grin', look: b(2) && !b(3) ? [Math.sin(t * 4), -1] : [-1, -0.2], R: pick === null ? null : [bx(pick) + 19, by(pick) + 44] }) +
            (b(2) && !b(3) ? dot(472, 218 + t * 40 % 26, 4, '#bcd2d4', `stroke="${INK}" stroke-width="2"`) : '') + (b(1) ? '' : pop(b(0, 0.2, 0.4), 420, 140, bubble(420, 140, 'A two, for sure!', 428, 194))) + (b(3) ? pop(b(3, 0.05, 0.25), 560, 190, bubble(556, 176, `${oddTop}, ${pct(odd[oddTop])}!`, 484, 236)) : '');
        } },
    ],

    lstm: [
      { say: ['Numbers arrive on a belt, one at a time.', 'This one has a Write flag. Pip must remember it: 0.80.', 'The next numbers have no flag. They are distractions. Pip keeps saying 0.80.', 'A new flag! Now Pip must drop the old number and remember −0.70.'],
        draw(b, t) {
          const pos = b(3) ? mix(4, 5, b(3, 0, 0.35)) : b(2) ? mix(1, 4, b(2)) : mix(-1.6, 1, b(0) * 0.62 + b(1, 0, 0.3) * 0.38), held = b(3, 0.4, 0.45) ? -0.7 : b(1, 0.35, 0.4) ? 0.8 : null;
          return floor() + rect(262, 202, 116, 70) + pip(320, 142, 46, t, { v: held || 0, look: [0, 1], mood: b(3) && b(3) < 0.5 ? 'oh' : held === null ? 'smile' : 'grin' }) + belt(pos, t) + (held === null ? '' : bubble(480, 70, fmt(held), 368, 118, 26));
        } },
      { say: ['At every step a number comes in, and Pip works on it. This is the LSTM cell.', 'Pip keeps notes on a board. That is the memory.', 'And Pip says something out loud. That is the output.', 'Both are handed to the next step. There the same Pip does the same job, with the same weights.'],
        draw(b, t) {
          const xs = [110, 320, 530], go = b(3, 0.1, 0.8);
          const move = go * 2, at = u => mix(xs[0], xs[2], u / 2);
          return floor() + xs.map((x, k) => { const on = k === 0 || b(3, 0.02 + k * 0.1, 0.2 + k * 0.1), here = Math.abs(move - k) < 0.35; return fade(on === true ? 1 : on, rect(x - 84, 124, 168, 194, '#eef3f4') + T(x, 340, `Step ${k + 2}`, 20) + pip(x, 226, 30, t, { v: here ? 0.6 : 0.1, mood: b(2) && here ? 'oh' : 'smile', look: [0, b(1) && here ? -1 : 0.6] }) + (k ? arrow(x - 126, 72, x - 90, 72, '#7f929b') : '') + chip(x, mix(400, 296, k ? 1 : b(0, 0.2, 0.6)), seq[k + 1][0])); }).join('') +
            (b(1) ? pop(b(1, 0, 0.25), xs[0], 72, board(at(move), 72, steps[Math.min(3, 1 + Math.round(move))].c[U])) : '') + (b(2) ? pop(b(2, 0, 0.25), xs[0] + 56, 160, bubble(at(move) + 46, 166, fmt(steps[Math.min(3, 1 + Math.round(move))].h[U]), at(move) + 20, 208, 18)) : '');
        } },
      { say: ['The old memory flows through a pipe. The forget gate is the tap on that pipe.', 'Tap open, at 0.92: nearly everything is kept.', 'Tap almost shut, at 0.10: the old memory is as good as gone.', 'So careful: a high forget gate means remember. The name sounds backwards!'],
        draw(b, t) {
          const open = b(3) ? mix(0.1, 0.92, b(3, 0, 0.3)) : b(2) ? mix(0.92, 0.1, b(2, 0, 0.3)) : mix(0.5, 0.92, b(1, 0, 0.3)), flow = b(1, 0.2, 0.9), level = b(2) ? open : 0.92 * flow, h = 46 * open;
          return floor() + rect(150, 184, 340, 52) + (b(1) ? `<rect x="153" y="${233 - h}" width="${334 * clip(flow * 3)}" height="${h}" fill="${css(0.55)}"/>` + each(6, k => dot(160 + (t * 90 * (0.3 + open) + k * 56) % 320, 230 - h * 0.5, 3, '#fff')) : '') + tank(30, 1, 'Old memory') + tank(490, level, 'Kept') +
            rect(308, mix(184, 134, open) - 4, 24, 54, INK) + line(`M320 ${mix(184, 134, open) - 4}V${104 - open * 20}M296 ${104 - open * 20}h48`, INK, 6) + T(320, 30, 'Forget gate', 22) + N(384, 62, fmt(open), 26) + pip(236, 116, 32, t, { v: open, legs: false, R: [298, 106 - open * 20], look: [1, 0], mood: b(3) ? 'grin' : 'smile' }) +
            (b(3) ? pop(b(3, 0.3, 0.5), 200, 80, bubble(130, 40, 'High means keep!', 212, 90)) : '');
        } },
      { say: ['Something new wants to get into the memory. It is called the candidate: 0.21.', 'The input gate is the door. Write is on, so the door opens to 0.77.', '0.77 × 0.21 = 0.16. That much goes on the memory board.', 'At the next step Write is off. The door stays almost shut, at 0.05, and the distraction bounces off.'],
        draw(b, t) {
          const off = b(3) > 0, open = off ? mix(0.77, 0.05, b(3, 0, 0.15)) : mix(0.05, 0.77, b(1, 0.2, 0.6)), go = b(2, 0, 0.6), hit = b(3, 0.25, 0.6), x = off ? 90 + 190 * Math.sin(Math.min(1, hit) * Math.PI * 0.5) - 130 * b(3, 0.6, 0.85) : mix(mix(-60, 120, b(0, 0.1, 0.5)), 540, go), v = off ? -0.16 : mix(0.21, 0.16, b(2, 0.25, 0.4));
          return floor() + rect(334, 90, 16, 228, '#fff') + rect(334, 160, 16, 158, '#eef3f4') + `<path d="M342 168L${342 + 64 * open} ${168 + 20 * open}V${316 + 2 * open}L342 316Z" fill="${INK}"/>` + (open < 0.2 ? rect(332, 164, 20, 152, INK) : '') + T(342, 38, 'Input gate', 22) + N(342, 66, fmt(open), 26) +
            (off ? T(170, 150, 'Write is off', 20) : '') + board(560, 100, 0.16, 'Memory', off ? 1 : b(2, 0.6, 0.8)) + stand(470, 36, t, { v: open, L: [360 + 40 * open, 236], look: [-1, 0], mood: off ? 'flat' : 'smile' }) +
            (off || go < 1 ? chip(x, off ? 236 - Math.abs(Math.sin(hit * 9)) * 12 : mix(236, 111, clip(go * 2 - 1)), v, 0.5) + (go > 0 && !off ? '' : T(x, 276, 'Candidate', 18) + (b(1) && !off ? flag(x + 14, 219, t) : '')) : '') + (hit > 0.9 && b(3, 0.6, 0.85) < 0.6 ? line('M304 200l-14 -12M300 236h-20M304 270l-14 12', INK, 4) : '');
        } },
      { say: ['The memory rides on a cart: 0.16. At the forget gate it is multiplied by 0.92, so nearly all of it stays.', 'At the next stop something is added: 0.05 × −0.16. That is almost nothing.', 'New memory: 0.14. One multiply and one add, and that is all.', 'Nothing else touches the memory on this road. That is why it can last for many steps.'],
        draw(b, t) {
          const s = steps[2], kept = s.f[U] * s.cPrev[U], x = b(3) ? mix(-70, 570, b(3, 0, 0.9)) : 80 + 150 * b(0, 0.35, 0.8) + 190 * b(1, 0.05, 0.45) + 130 * b(2, 0, 0.4), v = b(3) || b(1, 0.5, 0.55) ? s.c[U] : b(0, 0.6, 0.65) ? kept : s.cPrev[U], add = b(1, 0.1, 0.5);
          const gate = (gx, sign, name, u) => line(`M${gx - 58} 300V104M${gx + 58} 300V104`, INK, 6) + rect(gx - 74, 60, 148, 48) + T(gx, 92, name, 20) + dot(gx, 132, 19, '#fff', `stroke="${INK}" stroke-width="3"`) + T(gx, 141, sign, 27);
          return floor() + line('M-900 304H1540', INK, 4) + gate(230, '×', b(0, 0.3, 0.4) ? 'Keep 0.92' : 'Forget gate') + gate(420, '+', 'Add') + (add && add < 1 && !b(2) ? chip(420, mix(150, 214, add), s.i[U] * s.g[U], 0.3) : '') +
            pip(x - 52, 236, 24, t, { v: 0.3, look: [1, 0], legs: false, R: [x - 16, 256], mood: b(2) ? 'grin' : 'smile' }) + rect(x - 82, 262, 124, 22) + rect(x - 24, 226, 68, 36, css(v / 0.3)) + N(x + 10, 245, fmt(v), 20, `fill="${inkOn(v / 0.3)}"`) + [-60, 20].map(d => dot(x + d, 292, 11, '#fff', `stroke="${INK}" stroke-width="4"`) + line(`M${x + d} 292l${Math.cos(x / 11) * 8} ${Math.sin(x / 11) * 8}`, INK, 3)).join('') + (b(2) && !b(3) ? pop(b(2, 0.35, 0.6), 560, 170, bubble(556, 170, 'Done!', x - 44, 208)) : '');
        } },
      { say: ['The memory hangs behind a curtain. Not all of it is needed right now.', 'The output gate opens the curtain, here to 0.90. What you can see is the output.', 'It goes to two places: into the answer, and back to the gates for the next step.', 'And if the curtain closes? The memory is hidden, but not erased.'],
        draw(b, t) {
          const open = b(3) ? mix(0.9, 0.04, b(3, 0.05, 0.4)) : mix(0.04, 0.9, b(1, 0.1, 0.5)), w = 98 * (1 - open) + 8, folds = (x, w) => rect(x, 74, w, 164, '#aebdc4') + line(range(4, k => `M${x + (k + 0.5) * w / 4} 80V232`).join(''), INK, 1.5, 'opacity=".5"');
          return floor() + rect(214, 66, 212, 180, '#eef3f4') + board(320, 156, 0.16) + folds(217, w) + folds(423 - w, w) + rect(200, 54, 240, 18, INK) + T(320, 40, `Output gate ${fmt(open)}`, 22) + stand(136, 40, t, { v: open, R: [214 + w * 0.6, 220], look: [1, -0.4], mood: b(3, 0.4, 0.5) ? 'oh' : 'smile' }) +
            (b(2) && !b(3) ? fade(b(2, 0, 0.2), arrow(440, 130, 510, 100) + arrow(440, 190, 510, 220)) + pop(b(2, 0.15, 0.35), 570, 92, rect(520, 68, 104, 48) + T(572, 99, 'Answer', 20)) + pop(b(2, 0.45, 0.65), 570, 226, rect(520, 196, 104, 60) + T(572, 221, 'Gates,', 18) + T(572, 243, 'next step', 18)) : '') +
            (b(3) ? pop(b(3, 0.5, 0.7), 320, 156, `<rect x="270" y="118" width="100" height="76" rx="6" fill="none" stroke="#fff" stroke-width="4" stroke-dasharray="7 7"/>` + N(320, 158, '0.16', 24, 'fill="#fff"')) + pop(b(3, 0.55, 0.75), 530, 150, bubble(526, 150, 'Still there!', 430, 160)) : '');
        } },
      { say: ['Now Pip walks through all 12 steps. The bars show how far the two gates are open.', 'Step 2 has a flag. The forget gate drops and the input gate opens: erase, then store.', 'Steps 3 to 5 have no flag. It is the other way round: keep, and ignore the rest.', 'Steps 6 and 9 have flags again, and both gates swap again.', 'Nobody told the network to do this. It is simply what made the loss small.'],
        draw(b, t) {
          const p = b(4) ? 11 : b(3) ? 4 + 4 * b(3) : b(2) ? 1 + 3 * b(2) : b(1) ? mix(0, 1, b(1, 0, 0.3)) : -1.2 + 1.2 * b(0, 0.1, 0.8), X = k => 52 + k * 49, walking = [b(0), b(1, 0, 0.3), b(2), b(3)].some(u => u > 0 && u < 1), done = mix(p, 11, b(4, 0, 0.3));
          return floor() + T(28, 34, 'Forget gate', 18, 'text-anchor="start"') + T(28, 136, 'Input gate', 18, 'text-anchor="start"') + steps.map((s, k) => { const u = clip((done - k) * 2 + 1), w = seq[k][1]; return rect(X(k) - 17, 110 - 64 * s.f[U] * u, 34, 64 * s.f[U] * u, w ? css(0.9) : INK) + rect(X(k) - 17, 212 - 64 * s.i[U] * u, 34, 64 * s.i[U] * u, w ? css(0.9) : INK) + N(X(k), 340, k + 1, 17) + (w ? flag(X(k) + 4, GROUND, t) : ''); }).join('') + line('M28 112H618M28 214H618', '#7f929b', 2) +
            pip(X(p), GROUND - 34, 25, t, { walk: walking ? t : 0, look: [0.4, -1], mood: b(4) ? 'grin' : 'smile', v: seq[Math.max(0, Math.round(p))][1] ? 0.7 : 0.1 });
        } },
      { say: ['To learn, the mistake at the end must be reported back to the first step. A message travels backward.', 'In a plain RNN the message shrinks at every stop, here by × 0.6.', 'After 12 stops only 0.2% is left. The first Pip hears nothing and cannot learn.', 'The LSTM sends it along the memory road, × 0.95 at each stop. 54% arrives. Message received!'],
        draw(b, t) {
          const X = k => 50 + k * 43, row = (y, rate, u, name) => { const k = 11 - u * 11, size = rate ** (u * 12), far = u >= 1; return T(28, y - 74, name, 20, 'text-anchor="start"') + line(`M26 ${y + 22}H548`, '#7f929b', 3) + each(12, i => pip(X(i), y, 16, t, { legs: false, look: [1, 0], v: i >= k - 0.3 ? rate ** ((11 - i) / 11 * 12) * 0.9 : 0, mood: i === 0 && far ? rate > 0.9 ? 'grin' : 'sad' : 'smile' })) + (u > 0 || !b(1) ? letter(X(k), y - 40, Math.max(0.12, size)) + N(X(k) + 30 + 16 * size, y - 40, size < 0.01 ? (size * 100).toFixed(1) + '%' : pct(size), 19, 'text-anchor="start"') : ''); };
          return floor() + row(126, 0.6, b(1, 0.05, 1), 'Plain RNN') + (b(2) && !b(3) ? pop(b(2, 0.1, 0.3), 90, 180, bubble(108, 176, 'Hello?', 54, 146, 18)) : '') + fade(b(3, 0, 0.12), row(276, 0.95, b(3, 0.12, 0.85), 'LSTM memory')) + (b(0) < 1 ? T(X(11), 52, 'the mistake', 18) : '');
        } },
    ],

    ae: [
      { say: ['Pip sees a picture. Behind the wall sits Dot, and Dot has to draw the same picture.', 'There is one rule: Pip may only say two numbers.', 'Dot draws from those two numbers. Blurry, but not bad!', 'To get better, the two must find out what really matters about digits. That is an autoencoder.'],
        draw(b, t) {
          return floor() + rect(312, 60, 16, 258, '#aebdc4') + grid(36, 40, 9, two, 14) + stand(190, 42, t, { look: b(1) ? [1, 0] : [-1, -0.6], mood: b(1) && b(1) < 0.8 ? 'oh' : 'smile', v: 0.3 }) + stand(430, 42, t, { beret: true, look: b(2) ? [1, -0.6] : [-1, 0], mood: b(2, 0.6, 0.7) ? 'grin' : 'smile', R: b(2) ? [510 + Math.sin(t * 8) * 10 * (b(2) < 1), 170] : null }) +
            rect(474, 40, 126, 126) + (b(2) ? grid(474, 40, 9, rebuilt, 14, 1, { upTo: b(2, 0.1, 0.7) * 196 }) : '') + T(190, 344, 'Pip, the encoder', 19) + T(430, 344, 'Dot, the decoder', 19) + (b(1) && !b(3) ? pop(b(1, 0.1, 0.3), 270, 190, bubble(290, 186, `${fmt(code[0])} and ${fmt(code[1])}`, 226, 236, 20)) : '') + (b(3) ? pop(b(3, 0.1, 0.3), 320, 30, T(320, 36, '196 → 2 → 196 numbers', 20)) : '');
        } },
      { say: ['Pip has 64 helpers. Each helper holds a picture of its own weights.', 'The digit is laid on top. Ink on orange pushes the helper up, ink on blue pushes it down.', 'A good match lights up, here with 2.08. A bad match stays at 0.', 'So 196 pixels become 64 numbers. That is the first squeeze.'],
        draw(b, t) {
          const bad = run2.h[1].indexOf(0), who = [49, 47, bad], out = b(3, 0, 0.2);
          return floor() + fade(1 - out, who.map((j, k) => { const x = 120 + k * 200, pic = readerPic(j), v = run2.h[1][j] * b(2, 0, 0.3), lay = b(1, 0.05 + k * 0.1, 0.4 + k * 0.1), y = 50; return pop(b(0, k * 0.15, 0.3 + k * 0.15), x, 200, stand(x, 34, t, { v: v / 2.1, mood: b(2) ? v > 0.1 ? 'grin' : 'flat' : 'smile', L: [x - 50, 178], R: [x + 50, 178], look: [0, -1] }) + grid(x - 63, y, 9, pic, 14, maxAbs(pic))) + (b(1) ? fade(lay * 0.85, two.reduce((s, p, q) => p > 0.3 ? s + `<rect x="${x - 63 + q % 14 * 9 + 1.5}" y="${y - (1 - lay) * 60 + (q / 14 | 0) * 9 + 1.5}" width="6" height="6" fill="${INK}"/>` : s, '')) : '') + (b(2) ? pop(b(2, 0.1, 0.35), x, 204, chip(x, 204, v, 2.1)) : ''); }).join('')) +
            fade(out, grid(60, 60, 14, two, 14) + arrow(280, 158, 340, 158) + grid(380, 46, 14, run2.h[1], 4, maxOf(run2.h[1]), { lines: 1, upTo: b(3, 0.2, 0.8) * 64 }) + T(158, 284, '196', 24) + T(408, 296, '64', 24) + stand(540, 40, t, { v: 0.5, mood: 'grin', look: [-1, -0.4] }));
        } },
      { say: ['64 numbers are still too many. Everything has to go through this narrow gap.', `Only two numbers come out: ${fmt(code[0])} and ${fmt(code[1])}. They are called the code.`, 'Dot will never learn more about the picture than this.', 'What do the two numbers mean? Nobody decided that. Pip and Dot invent their own language.'],
        draw(b, t) {
          const go = b(1, 0.1, 0.6), x = mix(330, 450, go);
          return floor() + `<path d="M40 50H200L320 146V206L200 306H40Z" fill="#fff" stroke="${INK}" stroke-width="4" stroke-linejoin="round"/>` + each(28, k => { const u = (t * 0.16 + k / 28) % 1, squeeze = u > 0.55 ? (u - 0.55) / 0.45 : 0, y0 = 70 + k * 47 % 216; return fade(1 - squeeze, dot(mix(50, 312, u), mix(y0, 176, squeeze), 7, css(((k * 7 % 10) - 4) / 6), `stroke="${INK}" stroke-width="2"`)); }) + pip(96, 178, 38, t, { legs: false, v: 0.4, look: [1, 0], L: [60, 150], R: [160, 190], mood: b(1) ? 'smile' : 'oh' }) +
            (b(1) ? [0, 1].map(i => pop(b(1, 0.1 + i * 0.15, 0.3 + i * 0.15), 330, 176, chip(x, mix(176, 146 + i * 60, go), code[i]))).join('') : '') + (b(1) ? fade(b(1, 0.5, 0.7), T(450, 108, 'The code', 22)) : '') + stand(570, 42, t, { beret: true, look: [-1, -0.7], mood: b(3) ? 'oh' : b(2) ? 'flat' : 'smile' }) + (b(2) && !b(3) ? pop(b(2, 0.1, 0.3), 560, 60, bubble(540, 60, 'That is all?', 566, 200)) : '') + (b(3) ? pop(b(3, 0.1, 0.3), 540, 60, bubble(530, 60, 'Round? Slanted?', 566, 200, 19)) : '');
        } },
      { say: ['Dot never sees the original. Dot only gets the two numbers.', 'But Dot owns 64 faint pictures, like sheets of colored glass.', 'The code decides how strong each sheet is. Orange adds ink, blue takes ink away. Dot stacks them all.', 'And there it is: the rebuilt picture.'],
        draw(b, t) {
          const n = Math.floor(b(2, 0.1, 0.95) * 64), far = maxOf(sheets.slice(0, 6).map(j => maxAbs(sheetPic(j))));
          return floor() + stand(110, 44, t, { beret: true, mood: b(3) ? 'grin' : 'smile', look: b(1) ? [1, -0.5] : [0, -1], R: b(1) ? [170, 190] : null }) + [0, 1].map(i => chip(70 + i * 80, mix(-30, 150, b(0, 0.15 + i * 0.1, 0.5 + i * 0.1)), code[i])).join('') +
            (b(1) ? sheets.slice(0, 6).map((j, k) => { const u = b(2, k * 0.09, 0.2 + k * 0.09), x = mix(210 + k % 3 * 84, 480, u), y = mix(k < 3 ? 60 : 170, 90, u); return u >= 1 ? '' : pop(b(1, k * 0.08, 0.25 + k * 0.08), x + 35, y + 35, fade(1 - u * 0.6, grid(x, y, 5, sheetPic(j), 14, far))); }).join('') : '') +
            fade(b(2, 0, 0.1), pop(1, 480, 90, grid(460, 74, 11, stacked(n), 14)) + T(537, 258, b(3) ? 'Rebuilt' : `${n} sheets`, 20)) + (b(3) ? pop(b(3, 0, 0.25), 270, 120, bubble(270, 120, 'Ta-da!', 154, 196, 28)) : '');
        } },
      { say: ['Now put the original and the copy side by side.', 'Subtract them. Blue is ink that is missing. Orange is ink that should not be there.', 'This difference is the reconstruction loss. Pip and Dot practice until it is small.', 'Something they never practiced, like a face, comes back badly. A big loss works like an alarm.'],
        draw(b, t) {
          const odd = b(3, 0, 0.15) >= 1, a = odd ? face : two, c = odd ? faceBack : rebuilt, diff = range(196, k => c[k] - a[k]), ring = b(3, 0.4, 0.5) ? Math.sin(t * 22) * 4 : 0;
          return floor() + grid(40, 60, 11, a, 14) + T(117, 48, 'Original', 20) + pop(b(0, 0.2, 0.5), 320, 137, grid(243, 60, 11, c, 14) + T(320, 48, 'Copy', 20)) + (b(1) ? pop(b(1, 0.05, 0.3), 523, 137, grid(446, 60, 11, diff, 14) + T(523, 48, 'Difference', 20)) : '') + stand(150, 30, t, { v: 0.2, look: [0.6, -1], mood: odd ? 'oh' : b(2) ? 'grin' : 'smile' }) + stand(290, 30, t, { beret: true, look: [0, -1], mood: odd ? 'oh' : 'smile' }) +
            (b(3) ? pop(b(3, 0.35, 0.5), 480, 270, `<g transform="translate(${ring} 0)"><path d="M446 300q0 -52 34 -52t34 52Z" fill="${css(1)}" stroke="${INK}" stroke-width="3"/>${rect(436, 298, 88, 18)}</g>` + line('M424 250l-14 -8M480 232v-14M536 250l14 -8', INK, 4)) : '');
        } },
      { say: ['Two numbers are a place on a map. So every digit gets its own spot.', 'Similar digits become neighbors. The 1s live down here.', 'Now Dot walks across the map and draws whatever belongs to each place.', 'Halfway between two digits, Dot draws shapes that nobody ever wrote.'],
        draw(b, t) {
          const S = 296, x0 = 24, y0 = 30, path = [[-0.95, -0.65], [-0.4, 0.25], [0.18, 0.93], [0.4, 0.1], [0.75, -0.42]], u = (b(2) * 0.55 + b(3, 0, 0.85) * 0.45) * 4, k = Math.min(3, u | 0), at = [0, 1].map(d => mix(path[k][d], path[k + 1][d], u - k)), X = x0 + (at[0] + 1) / 2 * (S - 24) + 12, Y = y0 + (1 - at[1]) / 2 * (S - 24) + 12;
          return floor() + codeMap(x0, y0, S, b(0, 0.2, 0.9), b(1) && !b(2) ? 1 : undefined) + (b(1) && !b(2) ? pop(b(1, 0.2, 0.45), 70, 270, `<ellipse cx="42" cy="258" rx="30" ry="70" fill="none" stroke="${css(1)}" stroke-width="5"/>`) : '') +
            (b(2) ? line(`M${X} ${Y}L400 130`, INK, 2, 'stroke-dasharray="3 7"') + pip(X, Y - 14, 17, t, { beret: true, walk: b(3, 0, 0.85) < 1 ? t : 0, look: [1, 0] }) + grid(400, 50, 13, ae2.decode(at).h[4], 14) + N(491, 262, `${fmt(at[0])}, ${fmt(at[1])}`, 21) : stand(420, 40, t, { v: 0.3, look: [-1, -0.5] }) + stand(540, 40, t, { beret: true, look: [-1, -0.5], mood: b(1) ? 'grin' : 'smile' }));
        } },
      { say: ['How much may Pip pack? With two numbers it is a tiny suitcase, and the copy is blurry.', 'With 8 numbers the copy gets sharper.', 'With 32 numbers it is almost perfect.', 'But a huge suitcase means they never have to think. The best size depends on the job.'],
        draw(b, t) {
          return floor() + grid(24, 90, 8, two, 14) + T(80, 78, 'Original', 19) + stand(80, 32, t, { v: 0.3, look: [1, -0.3], mood: b(3) ? 'oh' : 'smile' }) + [2, 8, 32].map((n, k) => { const x = 230 + k * 155, w = [40, 74, 118][k], h = [28, 50, 78][k], u = k ? b(k, 0.05, 0.3) : b(0, 0.2, 0.4), shake = b(3) && k === 2 ? Math.sin(t * 14) * 2 : 0; return pop(u, x, 200, grid(x - 56, 40, 8, autos[n].forward(two).h[4], 14) + `<g transform="translate(${shake} 0)">` + rect(x - w / 2, 314 - h, w, h, SAND) + line(`M${x - w * 0.18} ${314 - h}v-9h${w * 0.36}v9`, INK, 4) + '</g>' + T(x, 182, `${n} numbers`, 20)); }).join('');
        } },
      { say: ['At the start Dot draws the same pale blob every time: the average of all digits.', 'Then they practice. Compare, nudge the weights, try again.', 'Slowly each digit gets its own look.', 'And on the map the digits spread out and sort themselves. Nobody told them which digit is which.'],
        draw(b, t) {
          const u = b(1, 0.2, 1) * 0.35 + b(2) * 0.65, map = b(3, 0, 0.15), show = [8, 3, 5].map(n => testSet[n][0]);
          return floor() + fade(1 - map, show.map((x, k) => { const y = 24 + k * 98, out = ae2.forward(x).h[4]; return grid(150, y, 6, x, 14) + arrow(250, y + 42, 300, y + 42, INK, 3) + grid(318, y, 6, range(196, q => mix(meanDigit[q], out[q], u)), 14); }).join('') + stand(70, 38, t, { v: 0.3, look: [1, -0.6], mood: u > 0.8 ? 'grin' : 'smile' }) + stand(520, 42, t, { beret: true, look: [-1, -0.6], mood: u > 0.8 ? 'grin' : b(1) ? 'smile' : 'flat', L: [416, 200 + Math.sin(t * 7) * 24 * (b(1) > 0)] })) +
            fade(map, codeMap(172, 14, 296, mix(0.06, 1, b(3, 0.15, 0.85))) + stand(90, 38, t, { v: 0.4, look: [1, -0.6], mood: 'grin' }) + stand(550, 38, t, { beret: true, look: [-1, -0.6], mood: 'grin' }));
        } },
    ],
  };
})();

// ---------- The player ----------
const toon = {
  at: 0, on: false,
  // Reading speed sets the length of each beat.
  open(scene) {
    this.scene = scene;
    let end = 0;
    this.beats = scene.say.map(s => { const from = end; end = +(end + Math.max(3.2, 1.3 + s.split(' ').length * 0.34)).toFixed(2); /* the bar moves in steps of 0.01 */ return [from, end]; });
    this.end = end;
    $('#seek').max = end;
    this.seek(0);
    this.play(!matchMedia('(prefers-reduced-motion: reduce)').matches);
  },
  close() { this.play(false); },
  play(on) {
    if (on && this.at >= this.end) this.at = 0;
    this.on = on;
    $('#run').textContent = on ? 'Pause' : 'Play';
    cancelAnimationFrame(this.next);
    let last = performance.now();
    const go = now => {
      this.seek(this.at + Math.min(0.1, Math.max(0, now - last) / 1000)); // at most 0.1 s, so a hidden tab does not skip ahead
      last = now;
      if (this.at < this.end) this.next = requestAnimationFrame(go);
      else { this.play(false); this.ended(); }
    };
    if (on) this.next = requestAnimationFrame(go);
  },
  seek(s) {
    this.at = Math.max(0, Math.min(this.end, s));
    const b = (k, from = 0, to = 1) => {
      const [t0, t1] = this.beats[k], u = Math.max(0, Math.min(1, ((this.at - t0) / (t1 - t0) - from) / (to - from)));
      return u * u * (3 - 2 * u);
    };
    $('#film').innerHTML = this.scene.draw(b, this.at);
    const say = this.scene.say[Math.max(0, this.beats.findIndex(([, t1]) => this.at < t1))] || '', text = this.at >= this.end ? this.scene.say.at(-1) : say;
    if ($('#caption').textContent !== text) $('#caption').textContent = text;
    $('#seek').value = this.at;
    const clock = v => `0:${String(Math.floor(v)).padStart(2, '0')}`;
    $('#clock').textContent = `${clock(this.at)} / ${clock(this.end)}`;
    $('#after').hidden = this.at < this.end;
  },
  ended() { if ($('#keep').checked) $('#next').click(); },
};
$('#run').onclick = $('#again').onclick = () => toon.play(!toon.on);
$('#film').onclick = () => toon.play(!toon.on);
$('#seek').oninput = e => { toon.play(false); toon.seek(+e.target.value); };
