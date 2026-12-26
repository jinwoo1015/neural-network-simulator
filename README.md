# Neural network simulator

See how a ConvNN, an LSTM and an autoencoder work, one neuron at a time. All three train live in the browser. Click any neuron to see the exact arithmetic behind its value.

## Run it

Use it online: https://jinwoo1015.github.io/neural-network-simulator/

Or download the repo and open `index.html`. There is nothing to install, and it works offline.

## What is inside

| Model | Task | What to try |
|---|---|---|
| ConvNN | Reads handwritten digits | Draw your own digit, or slide a filter over the picture |
| LSTM | Remembers a value until told to replace it | Switch "write" on and off and watch the gates respond |
| Autoencoder | Squeezes a picture into 2, 8 or 32 numbers and rebuilds it | Drag across the map of the 2-number code to create digits |

Orange is positive, blue is negative and white is near zero, everywhere in the app.

## Code

* `nn.js`: the three networks, their backpropagation and the Adam optimizer, written without an ML library
* `app.js`: the 3D view, the LSTM diagram and the explanations
* `data.js`: 3,000 MNIST digits shrunk to 14 x 14 pixels
* `nn.test.js`: checks the gradients numerically and checks that each network learns. Run it with `node nn.test.js`

## Credits

* Digits: MNIST, by Yann LeCun, Corinna Cortes and Christopher Burges
* 3D: [three.js](https://threejs.org), MIT license, bundled in `lib/three.js`
* Fonts: Schibsted Grotesk and Spline Sans Mono, SIL Open Font License, license texts in `lib/`
