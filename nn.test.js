// Run with: node nn.test.js
// 1) Backprop gradients must match gradients measured by nudging each weight. 2) Each network must actually learn.
const assert = require('node:assert');
require('./nn.js');
require('./data.js');
const { ConvNet, LSTM, Autoencoder, trainBatch, digits, average } = globalThis.NN;

let seed = 7; // mulberry32, so runs repeat
const rand = () => {
  let t = seed += 0x6D2B79F5;
  t = Math.imul(t ^ t >>> 15, t | 1);
  t ^= t + Math.imul(t ^ t >>> 7, t | 61);
  return ((t ^ t >>> 14) >>> 0) / 4294967296;
};
const all = digits(globalThis.MNIST), train = all.slice(0, 2500), test = all.slice(2500), mean = average(train);
const pick = () => train[rand() * train.length | 0];

function gradCheck(name, net, x, target) {
  // Blank pixels with zero bias land exactly on ReLU's corner, where a nudge cannot measure a slope. Move off it.
  for (const p of net.params) p.w.forEach((v, k) => { if (v === 0) p.w[k] = 0.05 + 0.1 * rand(); });
  for (const p of net.params) p.g.fill(0);
  net.backprop(x, target);
  const saved = net.params.map(p => p.g.slice()); // backprop below keeps adding to p.g
  let worst = 0;
  for (const [n, p] of net.params.entries()) {
    const grads = saved[n];
    for (let tries = 0; tries < 25; tries++) {
      const k = rand() * p.w.length | 0, keep = p.w[k], e = 1e-5;
      p.w[k] = keep + e; const up = net.backprop(x, target);
      p.w[k] = keep - e; const down = net.backprop(x, target);
      p.w[k] = keep;
      const measured = (up - down) / (2 * e);
      worst = Math.max(worst, Math.abs(measured - grads[k]) / Math.max(1e-4, Math.abs(measured) + Math.abs(grads[k])));
    }
  }
  console.log(`${name} gradient check, worst relative error: ${worst.toExponential(1)}`);
  assert(worst < 1e-3, `${name} gradients are wrong`);
}

const cnn = new ConvNet(rand), lstm = new LSTM(rand), ae = new Autoencoder(mean, 2, rand);
gradCheck('ConvNN', new ConvNet(rand), ...train[0]);
gradCheck('LSTM', new LSTM(rand), ...LSTM.sample(12, rand));
gradCheck('Autoencoder', new Autoencoder(mean, 2, rand), train[0][0]);

function learn(net, steps, size, lr, sample) {
  const t0 = performance.now();
  for (let s = 0; s < steps; s++) trainBatch(net, Array.from({ length: size }, sample), lr);
  return ((performance.now() - t0) / steps).toFixed(2) + ' ms per batch';
}

let ms = learn(cnn, 1000, 16, 0.003, pick);
const acc = test.filter(([x, y]) => { const p = cnn.forward(x).y; return p.indexOf(Math.max(...p)) === y; }).length / test.length;
console.log(`ConvNN test accuracy: ${(acc * 100).toFixed(1)}% (${ms})`);
assert(acc > 0.9);

ms = learn(lstm, 3000, 16, 0.01, () => LSTM.sample(12, rand));
let err = 0;
for (let n = 0; n < 200; n++) { const [x, y] = LSTM.sample(12, rand); lstm.forward(x).forEach((s, t) => err += Math.abs(s.y - y[t]) / 2400); }
console.log(`LSTM mean recall error: ${err.toFixed(3)} (${ms})`);
assert(err < 0.1);

ms = learn(ae, 1500, 16, 0.003, pick);
const mse = f => test.reduce((s, [x]) => { const y = f(x); return s + x.reduce((a, v, k) => a + (v - y[k]) ** 2, 0) / 196 / test.length; }, 0);
const got = mse(x => ae.forward(x).h[4]), base = mse(() => mean);
console.log(`Autoencoder squared error: ${got.toFixed(4)}, against ${base.toFixed(4)} for always guessing the average digit (${ms})`);
assert(got < base * 0.85);
assert.deepStrictEqual(ae.decode(ae.encode(test[0][0])).h[4], ae.forward(test[0][0]).h[4]);
console.log('All checks passed.');
