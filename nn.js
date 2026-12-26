// The three networks, written out by hand. No ML library: every number the page shows comes from here.
// Each network has: params, forward(x), and backprop(x, target), which adds to the gradients and returns the loss.
(() => {
  const sigmoid = z => 1 / (1 + Math.exp(-z));

  // One block of weights: values, gradients, and Adam's two running averages.
  function param(n, scale, rand) {
    const p = { w: new Float64Array(n), g: new Float64Array(n), m: new Float64Array(n), v: new Float64Array(n) };
    for (let k = 0; k < n; k++) p.w[k] = scale * Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
    return p;
  }

  // Adam update on the average gradient of a batch.
  function trainBatch(net, batch, lr) {
    let loss = 0;
    for (const p of net.params) p.g.fill(0);
    for (const [x, target] of batch) loss += net.backprop(x, target);
    net.t = (net.t || 0) + 1;
    const fix1 = 1 - 0.9 ** net.t, fix2 = 1 - 0.999 ** net.t;
    for (const { w, g, m, v } of net.params)
      for (let k = 0; k < w.length; k++) {
        const d = g[k] / batch.length;
        m[k] = 0.9 * m[k] + 0.1 * d;
        v[k] = 0.999 * v[k] + 0.001 * d * d;
        w[k] -= lr * (m[k] / fix1) / (Math.sqrt(v[k] / fix2) + 1e-8);
      }
    return loss / batch.length;
  }

  // ---------- Dense layer: z = W·x + b ----------
  function dense(x, W, b) {
    const nIn = x.length, z = new Float64Array(b.w.length);
    for (let j = 0; j < z.length; j++) {
      let s = b.w[j];
      for (let k = 0; k < nIn; k++) s += W.w[j * nIn + k] * x[k];
      z[j] = s;
    }
    return z;
  }
  function denseBack(x, W, b, dz) {
    const nIn = x.length, dx = new Float64Array(nIn);
    for (let j = 0; j < dz.length; j++) {
      b.g[j] += dz[j];
      for (let k = 0; k < nIn; k++) {
        W.g[j * nIn + k] += dz[j] * x[k];
        dx[k] += dz[j] * W.w[j * nIn + k];
      }
    }
    return dx;
  }

  // ---------- 3x3 convolution over C input maps of S x S, giving F maps of (S-2) x (S-2) ----------
  function conv(x, C, S, W, b) {
    const F = b.w.length, O = S - 2, z = new Float64Array(F * O * O);
    for (let f = 0; f < F; f++)
      for (let r = 0; r < O; r++)
        for (let q = 0; q < O; q++) {
          let s = b.w[f];
          for (let c = 0; c < C; c++)
            for (let k = 0; k < 9; k++)
              s += W.w[(f * C + c) * 9 + k] * x[(c * S + r + (k / 3 | 0)) * S + q + k % 3];
          z[(f * O + r) * O + q] = s;
        }
    return z;
  }
  function convBack(x, C, S, W, b, dz) {
    const F = b.w.length, O = S - 2, dx = new Float64Array(x.length);
    for (let f = 0; f < F; f++)
      for (let r = 0; r < O; r++)
        for (let q = 0; q < O; q++) {
          const d = dz[(f * O + r) * O + q];
          if (d === 0) continue; // ReLU was off, nothing flows back
          b.g[f] += d;
          for (let c = 0; c < C; c++)
            for (let k = 0; k < 9; k++) {
              const wi = (f * C + c) * 9 + k, xi = (c * S + r + (k / 3 | 0)) * S + q + k % 3;
              W.g[wi] += d * x[xi];
              dx[xi] += d * W.w[wi];
            }
        }
    return dx;
  }

  // ---------- 2x2 max pool. `from` remembers which input won, so the gradient goes back to it alone. ----------
  function pool(x, C, S) {
    const O = S / 2, out = new Float64Array(C * O * O), from = new Int32Array(out.length);
    for (let c = 0; c < C; c++)
      for (let r = 0; r < O; r++)
        for (let q = 0; q < O; q++) {
          const at = (c * S + 2 * r) * S + 2 * q;
          let best = at;
          for (const k of [at + 1, at + S, at + S + 1]) if (x[k] > x[best]) best = k;
          const o = (c * O + r) * O + q;
          out[o] = x[best];
          from[o] = best;
        }
    return { out, from };
  }
  function poolBack(from, dout, n) {
    const dx = new Float64Array(n);
    for (let k = 0; k < from.length; k++) dx[from[k]] += dout[k];
    return dx;
  }

  const relu = z => z.map(v => Math.max(0, v));

  class ConvNet {
    static F1 = 8;
    static F2 = 12;
    constructor(rand = Math.random) {
      const { F1, F2 } = ConvNet;
      this.W1 = param(F1 * 9, 0.35, rand);      this.b1 = param(F1, 0, rand);
      this.W2 = param(F2 * F1 * 9, 0.16, rand); this.b2 = param(F2, 0, rand);
      this.W3 = param(10 * F2 * 4, 0.15, rand); this.b3 = param(10, 0, rand);
      this.params = [this.W1, this.b1, this.W2, this.b2, this.W3, this.b3];
    }
    // 14x14 -> conv 8@12x12 -> pool 8@6x6 -> conv 12@4x4 -> pool 12@2x2 -> 10 classes
    forward(x) {
      const { F1, F2 } = ConvNet;
      const z1 = conv(x, 1, 14, this.W1, this.b1), c1 = relu(z1), p1 = pool(c1, F1, 12);
      const z2 = conv(p1.out, F1, 6, this.W2, this.b2), c2 = relu(z2), p2 = pool(c2, F2, 4);
      const z3 = dense(p2.out, this.W3, this.b3);
      const top = Math.max(...z3), e = z3.map(v => Math.exp(v - top)), sum = e.reduce((a, v) => a + v, 0);
      return this.a = { x, z1, c1, p1: p1.out, from1: p1.from, z2, c2, p2: p2.out, from2: p2.from, z3, y: e.map(v => v / sum) };
    }
    backprop(x, label) {
      const { F1, F2 } = ConvNet, a = this.forward(x);
      const dz3 = a.y.map((p, k) => p - (k === label)); // softmax + cross-entropy
      const dp2 = denseBack(a.p2, this.W3, this.b3, dz3);
      const dz2 = poolBack(a.from2, dp2, a.c2.length).map((d, k) => a.z2[k] > 0 ? d : 0);
      const dp1 = convBack(a.p1, F1, 6, this.W2, this.b2, dz2);
      const dz1 = poolBack(a.from1, dp1, a.c1.length).map((d, k) => a.z1[k] > 0 ? d : 0);
      convBack(x, 1, 14, this.W1, this.b1, dz1);
      return -Math.log(a.y[label] + 1e-12);
    }
  }

  class LSTM {
    static H = 4; // memory units
    static X = 2; // inputs per step: value, write flag
    constructor(rand = Math.random) {
      const { H, X } = LSTM;
      // One weight matrix per gate. Each row reads [value, write, h1..h4].
      for (const q of ['f', 'i', 'g', 'o']) {
        this['W' + q] = param(H * (X + H), 0.3, rand);
        this['b' + q] = param(H, 0, rand);
      }
      this.bf.w.fill(1); // start by remembering, the usual LSTM trick
      this.Wy = param(H, 0.3, rand);
      this.by = param(1, 0, rand);
      this.params = [this.Wf, this.bf, this.Wi, this.bi, this.Wg, this.bg, this.Wo, this.bo, this.Wy, this.by];
    }
    forward(seq) {
      const { H } = LSTM;
      let h = new Float64Array(H), c = new Float64Array(H);
      return this.a = seq.map(x => {
        const s = { in: Float64Array.of(...x, ...h), cPrev: c, hPrev: h };
        for (const q of ['f', 'i', 'g', 'o']) s['z' + q] = dense(s.in, this['W' + q], this['b' + q]);
        s.f = s.zf.map(sigmoid);
        s.i = s.zi.map(sigmoid);
        s.g = s.zg.map(Math.tanh);
        s.o = s.zo.map(sigmoid);
        c = s.c = s.cPrev.map((v, k) => s.f[k] * v + s.i[k] * s.g[k]);
        h = s.h = c.map((v, k) => s.o[k] * Math.tanh(v));
        s.y = dense(h, this.Wy, this.by)[0];
        return s;
      });
    }
    // Backpropagation through time: walk the steps in reverse, carrying dc and dh.
    backprop(seq, targets) {
      const { H, X } = LSTM, a = this.forward(seq), T = a.length;
      let loss = 0, dh = new Float64Array(H), dc = new Float64Array(H);
      for (let t = T - 1; t >= 0; t--) {
        const s = a[t], err = s.y - targets[t];
        loss += err * err / T;
        const dhy = denseBack(s.h, this.Wy, this.by, [2 * err / T]);
        dh = dh.map((d, k) => d + dhy[k]);
        const th = s.c.map(Math.tanh);
        dc = dc.map((d, k) => d + dh[k] * s.o[k] * (1 - th[k] ** 2));
        const dz = {
          o: s.o.map((v, k) => dh[k] * th[k] * v * (1 - v)),
          f: s.f.map((v, k) => dc[k] * s.cPrev[k] * v * (1 - v)),
          i: s.i.map((v, k) => dc[k] * s.g[k] * v * (1 - v)),
          g: s.g.map((v, k) => dc[k] * s.i[k] * (1 - v * v)),
        };
        dh = new Float64Array(H);
        for (const q in dz) {
          const din = denseBack(s.in, this['W' + q], this['b' + q], dz[q]);
          for (let k = 0; k < H; k++) dh[k] += din[X + k];
        }
        dc = dc.map((d, k) => d * s.f[k]);
      }
      return loss;
    }
    // The task: output the last value that arrived with write = 1 (0 before the first write).
    static targets(seq) {
      let held = 0;
      return seq.map(([v, write]) => held = write ? v : held);
    }
    static sample(T = 12, rand = Math.random) {
      const seq = Array.from({ length: T }, () => [rand() * 2 - 1, rand() < 0.25 ? 1 : 0]);
      return [seq, LSTM.targets(seq)];
    }
  }

  class Autoencoder {
    // `mean` is the average training image. Starting the output biases there matters: without it the network
    // first learns the average through the bottleneck, which pins both codes at +-1 and stops learning.
    constructor(mean, code = 2, rand = Math.random) {
      const S = this.sizes = [196, 64, code, 64, 196];
      this.W = [];
      this.b = [];
      for (let l = 0; l < 4; l++) {
        this.W.push(param(S[l] * S[l + 1], Math.sqrt(2 / (S[l] + S[l + 1])), rand));
        this.b.push(param(S[l + 1], 0, rand));
      }
      mean.forEach((m, k) => this.b[3].w[k] = Math.log((m + 0.01) / (1.01 - m)));
      this.params = [...this.W, ...this.b];
    }
    // Runs layers from..4. forward(x) is the whole network; decode(code) starts at the bottleneck.
    run(x, from) {
      const h = [], z = [];
      h[from] = x;
      for (let l = from; l < 4; l++) {
        z[l + 1] = dense(h[l], this.W[l], this.b[l]);
        h[l + 1] = l === 3 ? z[4].map(sigmoid) : l === 1 ? z[2].map(Math.tanh) : relu(z[l + 1]);
      }
      return { h, z };
    }
    forward(x) { return this.a = this.run(x, 0); }
    decode(code) { return this.run(Float64Array.from(code), 2); }
    encode(x) { return dense(relu(dense(x, this.W[0], this.b[0])), this.W[1], this.b[1]).map(Math.tanh); }
    backprop(x) {
      const { h } = this.forward(x), n = x.length;
      let loss = 0;
      for (let k = 0; k < n; k++) loss -= (x[k] * Math.log(h[4][k] + 1e-12) + (1 - x[k]) * Math.log(1 - h[4][k] + 1e-12)) / n;
      let dz = h[4].map((v, k) => (v - x[k]) / n); // sigmoid + cross-entropy
      for (let l = 3; l >= 0; l--) {
        const dh = denseBack(h[l], this.W[l], this.b[l], dz);
        if (l === 2) dz = dh.map((d, k) => d * (1 - h[2][k] ** 2)); // tanh
        else if (l) dz = dh.map((d, k) => h[l][k] > 0 ? d : 0); // ReLU
      }
      return loss;
    }
  }

  // Unpack data.js into [pixels 0..1, label] pairs.
  function digits({ labels, pixels }) {
    return Array.from(labels, (y, n) =>
      [Float64Array.from(pixels.slice(n * 196, (n + 1) * 196), c => parseInt(c, 16) / 15), +y]);
  }

  function average(samples) {
    const mean = new Float64Array(196);
    for (const [x] of samples) x.forEach((v, k) => mean[k] += v / samples.length);
    return mean;
  }

  // Repeatable random numbers (mulberry32) for training scripts and tests.
  function random(seed) {
    return () => {
      let t = seed += 0x6D2B79F5;
      t = Math.imul(t ^ t >>> 15, t | 1);
      t ^= t + Math.imul(t ^ t >>> 7, t | 61);
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  // Put weights saved by train.js into a network.
  function load(net, saved) {
    saved.blocks.forEach(([scale, text], n) => {
      const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
      net.params[n].w.set(Array.from(new Int16Array(bytes.buffer), v => v * scale));
    });
    return net;
  }

  globalThis.NN = { ConvNet, LSTM, Autoencoder, trainBatch, digits, average, random, load };
})();
