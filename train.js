// Makes trained.js, the ready-trained weights the lessons start from. Run with: node train.js
// Weights are stored as 16-bit integers with one scale per block, which is far finer than the page displays.
const { spawn } = require('node:child_process');
require('./nn.js');
require('./data.js');
const { ConvNet, LSTM, Autoencoder, trainBatch, digits, average, random } = globalThis.NN;
const train = digits(globalThis.MNIST).slice(0, 2500);

const JOBS = {
  cnn: [r => new ConvNet(r), 5000, 0.002],
  lstm: [r => new LSTM(r), 16000, 0.01],
  ae2: [r => new Autoencoder(average(train), 2, r), 9000, 0.003],
  ae8: [r => new Autoencoder(average(train), 8, r), 9000, 0.003],
  ae32: [r => new Autoencoder(average(train), 32, r), 9000, 0.003],
};
const SEEDS = { cnn: 1, lstm: 1, ae2: 1, ae8: 1, ae32: 1 };

function run(name, seed) {
  const [make, steps, lr] = JOBS[name], rand = random(seed), net = make(rand);
  const sample = name === 'lstm' ? () => LSTM.sample(12, rand) : () => train[rand() * train.length | 0];
  for (let s = 0; s < steps; s++) trainBatch(net, Array.from({ length: 16 }, sample), s < steps * 0.7 ? lr : lr / 5);
  return {
    seen: steps * 16,
    blocks: net.params.map(({ w }) => {
      const scale = w.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9) / 32767;
      return [scale, Buffer.from(Int16Array.from(w, v => Math.round(v / scale)).buffer).toString('base64')];
    }),
  };
}

const [, , only, seed] = process.argv;
if (only) process.stdout.write(JSON.stringify(run(only, +seed)));
else Promise.all(Object.entries(SEEDS).map(([name, s]) => new Promise((ok, fail) => { // one process per network
  let out = '';
  const p = spawn(process.execPath, [__filename, name, s]);
  p.stdout.on('data', d => out += d);
  p.stderr.pipe(process.stderr);
  p.on('close', code => code ? fail(new Error(`${name} failed`)) : ok([name, JSON.parse(out)]));
}))).then(parts => require('node:fs').writeFileSync(`${__dirname}/trained.js`, `// Made by train.js. Do not edit.\nglobalThis.TRAINED = ${JSON.stringify(Object.fromEntries(parts))};\n`));
