// The course. Each step says one thing and shows only the parts of the page it talks about.
// title, say     what the learner reads
// tryIt          one thing to do. play adds the play button: true, or its label
// show           page parts to show (see data-part in index.html)
// focus          3D view: [first layer, last layer, only this map of the last layer]
// sel, t, lit    what is selected (neuron -1 = the most active one), which time step, which parts of the LSTM diagram stay bright
// fresh          start from random weights instead of trained ones
// check          quick question: q, a (options), ok (index of the right one), why
// qa             interview questions: [question, answer, follow-up]
const LESSONS = {
  basics: [
    {
      title: 'One neuron',
      say: `<p>A neural network is built from small units called <b>neurons</b>. Each one takes in a few numbers and gives back one number.</p>
        <p>This neuron guesses how full a beach will be. It multiplies each input by a <b>weight</b>, which says how much that input matters and in which direction. Then it adds everything up, plus one extra number called the <b>bias</b>.</p>
        <p>Orange means a positive number, blue means negative. That is true on every page here.</p>`,
      tryIt: 'Drag the sliders. Wind has a negative weight, so more wind makes the sum go down.',
      show: ['stage', 'knobs'], level: 1,
      check: { q: 'You set the sunshine weight to 0. What happens to the sum when it gets sunnier?', a: ['It goes up', 'It does not change', 'It becomes 0'], ok: 1, why: 'Anything times 0 is 0, so the neuron ignores that input. The wind and the bias still count.' },
    },
    {
      title: 'The activation function',
      say: `<p>The sum can be any size, but we want an answer between 0 (empty) and 1 (full). An <b>activation function</b> bends the sum into shape. This one is called <b>sigmoid</b>.</p>
        <p>The bend matters more than it looks. Without it, stacking many layers would gain nothing: a straight line fed into a straight line is still a straight line. The bend is what lets a network learn complicated patterns.</p>`,
      tryIt: 'Push the sum far up, then far down. The answer gets close to 1 and 0 but never passes them.',
      show: ['stage', 'knobs'], level: 2,
      check: { q: 'Why do networks need activation functions?', a: ['They make the weights smaller', 'They store what was learned', 'Without them, many layers act like one'], ok: 2, why: 'Stacked straight-line steps collapse into a single straight-line step. The bend between layers prevents that.' },
    },
    {
      title: 'Loss: how wrong is it?',
      say: `<p>A new network starts with random weights, so its answers are bad. To get better, it first needs to measure how bad. That measure is the <b>loss</b>.</p>
        <p>Say the beach was really 70% full, so the correct answer is 0.70. Here the loss is the difference between the two answers, squared. 0 is perfect, bigger is worse.</p>`,
      tryIt: 'Be the training algorithm: change the weights by hand until the loss is below 0.0010.',
      show: ['stage', 'knobs'], level: 3,
      check: { q: 'The loss for this example is 0. What does that mean?', a: ['The answer is exactly right', 'The network has not started learning', 'All weights are 0'], ok: 0, why: 'Loss measures the distance from the correct answer. No distance, no loss.' },
    },
    {
      title: 'Training: walk downhill',
      say: `<p>Training does what you just did by hand. The curve shows the loss for every possible sunshine weight. The dot is where we are now.</p>
        <p>The slope under the dot is the <b>gradient</b>. It tells us which way is downhill. So we take a step that way, and repeat. This is <b>gradient descent</b>. The <b>learning rate</b> sets how big each step is.</p>
        <p>A real network does this for all its weights at once. <b>Backpropagation</b> is the method that works out every slope efficiently.</p>`,
      tryIt: 'Take steps until the dot reaches the bottom. Then start over with learning rate 0.5, and with 40.',
      show: ['stage', 'hill'], level: 4,
      check: { q: 'The learning rate is far too high. What do you see?', a: ['Training is slow but reaches the bottom', 'The dot jumps over the bottom again and again', 'The curve gets flatter'], ok: 1, why: 'Big steps overshoot the lowest point. Very small steps have the opposite problem: they get there, but slowly.' },
    },
    {
      title: 'From one neuron to a network',
      say: `<p>Put many neurons side by side and you have a <b>layer</b>. Feed one layer into the next and you have a network. Early layers find simple things, later layers combine them.</p>
        <p>The three models here all use the same neurons and the same training. What makes them different is <b>how the neurons are connected</b>.</p>`,
      show: ['words', 'choose'],
    },
    {
      title: 'Interview practice: the basics',
      qa: [
        ['What does a single neuron compute?', 'A weighted sum of its inputs plus a bias, passed through an activation function. The weights and the bias are learned.', 'In symbols: y = f(w·x + b). A whole layer is the same thing with a weight matrix: y = f(Wx + b).'],
        ['Why do we need nonlinear activation functions?', 'Because a chain of linear layers is itself just one linear layer. The nonlinearity is what lets depth add anything.', 'ReLU is the usual default for hidden layers: it is cheap and its slope is 1 for positive sums, so gradients do not shrink. Its weak spot is the "dead" neuron that outputs 0 for every input and stops learning. Sigmoid and tanh flatten out at the ends, which shrinks gradients in deep networks.'],
        ['What is the difference between backpropagation and gradient descent?', 'Backpropagation computes the gradients. Gradient descent uses them to change the weights.', 'Backpropagation is the chain rule applied from the loss backward, reusing results so that all gradients cost about as much as a few forward passes. Adam, which this site uses, is a gradient descent variant that adapts the step size for every weight.'],
        ['How do you notice a bad learning rate?', 'Too high: the loss jumps around or grows. Too low: the loss falls very slowly.', 'Common fixes are a warmup at the start, a schedule that lowers the rate over time, and trying a few values on a log scale such as 0.0003, 0.001, 0.003.'],
        ['What is overfitting, and what do you do about it?', 'The model does well on training data but badly on new data. You see it when training loss keeps falling while validation loss rises.', 'Fixes: more data or data augmentation, a smaller model, weight decay, dropout, or stopping early. Always judge on data the model never trained on.'],
        ['Why cross-entropy instead of squared error for classification?', 'Cross-entropy punishes confident wrong answers hard and gives a strong gradient exactly then.', 'With softmax or sigmoid plus cross-entropy, the gradient at the output is simply prediction minus target. With squared error it is also multiplied by the slope of the sigmoid, which is almost 0 when the model is confidently wrong.'],
      ],
    },
  ],

  cnn: [
    {
      title: 'A picture is a grid of numbers',
      say: `<p>The job: look at a handwritten digit and say which one it is.</p>
        <p>To a computer this picture is 14 rows of 14 numbers. 0 is blank paper, 1 is full ink. That makes 196 numbers.</p>
        <p>We could connect every neuron to all 196 pixels. But that takes a huge number of weights, and a digit drawn slightly to the left would look completely new. A <b>convolutional network</b> (ConvNN or CNN) solves both problems with one trick.</p>`,
      tryIt: 'Click any square to read its number. You can also drag the picture to tilt it: taller means a stronger value.',
      show: ['stage', 'why'], focus: [0, 0], sel: [0, 131],
      check: { q: 'What does the network receive as input?', a: ['The outline of the digit', '196 numbers', 'The name of the digit'], ok: 1, why: 'Only raw numbers go in. Edges and shapes are things the network has to discover by itself.' },
    },
    {
      title: 'The trick: a small sliding filter',
      say: `<p>Instead of looking at everything, a neuron looks at one patch of 3 × 3 pixels. It uses 9 weights, called a <b>filter</b> or <b>kernel</b>.</p>
        <p>Multiply each pixel by the weight on top of it, add it all up, add the bias. Then <b>ReLU</b>, the activation function here, turns negative results into 0.</p>
        <p>Then the filter slides over by one pixel and does it again. All the results together form a new picture, called a <b>feature map</b>.</p>`,
      tryIt: 'Watch the window move, and follow the numbers below. They are the real calculation.', play: true,
      show: ['stage', 'why'], focus: [0, 1, 4], sel: [1, 691],
      check: { q: 'A 3 × 3 filter slides over a 14 × 14 picture. Why is the result 12 × 12?', a: ['The window only fits in 12 positions per row', 'Two rows are thrown away at random', 'ReLU removes them'], ok: 0, why: 'The window starts at column 1 and its last possible start is column 12. In general: size − filter + 1. Adding a border of zeros (padding) would keep it at 14.' },
    },
    {
      title: 'Each filter looks for one thing',
      say: `<p>One filter gives one map. This layer has 8 filters, so 8 maps, and each reacts to a different kind of stroke.</p>
        <p><b>Filter 5</b> has orange weights on top and blue below. It lights up at the bottom edge of flat strokes. <b>Filter 6</b> is blue on the left and orange on the right. It lights up at the left edge of upright strokes.</p>
        <p>Nobody programmed this. The network found these filters during training. And because a filter uses the same 9 weights everywhere, it finds its stroke anywhere in the picture. That is <b>weight sharing</b>.</p>`,
      tryIt: 'Pick filters 5 and 6 below and compare their maps. Can you tell what the others look for? Some are not easy to name.',
      show: ['stage', 'filters'], focus: [0, 1], sel: [1, 691],
      check: { q: 'How many numbers does this layer learn?', a: ['80', '1,152', '196'], ok: 0, why: '8 filters × 9 weights, plus 8 biases. Connecting every pixel to every one of these 1,152 neurons would need 226,944.' },
    },
    {
      title: 'Max pooling: keep the strongest',
      say: `<p>Next, each map is shrunk. Take a block of 2 × 2 values and keep only the largest one. That is <b>max pooling</b>.</p>
        <p>It keeps the message "this stroke is around here" and drops the exact position. So a digit that moves a little often gives the same result, and later layers have 4 times fewer numbers to handle.</p>`,
      tryIt: 'Step through the blocks and check that the biggest of the 4 always wins.', play: 'Step through blocks',
      show: ['stage', 'why'], focus: [1, 2], sel: [2, 171],
      check: { q: 'How many weights does a max pooling layer learn?', a: ['4 per map', '1 per map', 'None'], ok: 2, why: 'Taking the largest of 4 numbers is a fixed rule. There is nothing to learn.' },
    },
    {
      title: 'Convolution again: combine strokes',
      say: `<p>The second convolution works the same way, but it reads the pooled maps instead of the picture. Each of its filters looks at <b>all 8 maps at once</b>.</p>
        <p>So it can combine: "a flat stroke here and an upright stroke there" becomes a corner or a curve. In bigger networks this goes on: edges, then shapes, then object parts, then whole objects.</p>
        <p>One neuron here also sees more of the picture: an area of 8 × 8 pixels. That area is its <b>receptive field</b>, and it grows with every layer.</p>`,
      tryIt: 'Click different neurons in Convolution 2. The lines show the patches each one reads.',
      show: ['stage', 'why'], focus: [2, 3], sel: [3, 10],
      check: { q: 'Why can later layers recognize bigger shapes?', a: ['They use larger numbers', 'Each neuron covers a larger area of the picture', 'They are trained first'], ok: 1, why: 'Each layer looks at a patch of the previous layer, which already summarizes a patch of the picture. The areas add up.' },
    },
    {
      title: 'The vote',
      say: `<p>What is left is 48 numbers that describe the digit. A normal layer connects all of them to 10 output neurons, one for each digit. Each output adds up the evidence for its digit.</p>
        <p><b>Softmax</b> then turns the 10 sums into shares that add up to 100%. The largest share is the answer.</p>`,
      tryIt: 'Click the outputs 2, 3 and 7. The table shows which evidence speaks for each digit (orange) and against it (blue).',
      show: ['stage', 'why', 'answer'], focus: [4, 5], sel: [5, 2],
      check: { q: 'What does softmax guarantee?', a: ['That the answer is correct', 'That the 10 outputs add up to 1', 'That only one output is above 0'], ok: 1, why: 'It only rescales the sums into shares. A share of 99% means "far more evidence than for the others", not "certainly true".' },
    },
    {
      title: 'Now train it yourself',
      say: `<p>This network is brand new: its weights are random, and it guesses. One training step goes like this:</p>
        <ol><li>Show it 16 digits and let it answer.</li><li>Measure the loss against the correct answers.</li><li>Work backward to find how each weight affected the loss (<b>backpropagation</b>).</li><li>Nudge every weight a little in the better direction.</li></ol>
        <p>The accuracy is measured on 500 digits it never trains on. That is the only fair test.</p>`,
      tryIt: 'Press <b>One batch</b> a few times to see single steps. Then press <b>Train</b> and watch the filters take shape.',
      show: ['stage', 'train', 'filters', 'answer'], fresh: true, sel: [5, 2],
      check: { q: 'Before training, the accuracy is around 10%. Why that number?', a: ['It is guessing between 10 digits', 'It has seen 10% of the data', 'It learned 1 of the 10 filters'], ok: 0, why: 'With 10 equally common answers, guessing is right about 1 time in 10. This is a useful check in real projects too: a new classifier should start near chance level.' },
    },
    {
      title: 'Try to fool it',
      say: `<p>The trained network is back, right on about 94% of new digits. Now find its limits.</p>
        <p>It can only answer 0 to 9. There is no "I don't know". Softmax always hands out 100% in total, even when you draw a face. So a network can be <b>very sure and very wrong</b>, above all on things unlike its training data.</p>`,
      tryIt: 'Draw a clear digit first. Then draw a letter, a star, or a very messy digit. How sure is it?',
      show: ['pad', 'answer', 'stage'], sel: [5, 2],
      check: { q: 'You draw the letter A and it says "4, 98% sure". What went wrong?', a: ['The learning rate was too high', 'The letter is outside what it was trained on', 'Pooling removed the letter'], ok: 1, why: 'It must pick one of the 10 digits, and A is most like a 4. In a real product you would add a way to detect inputs that do not belong.' },
    },
    {
      title: 'Interview practice: ConvNN',
      qa: [
        ['Why use convolutions for images instead of a fully connected network?', 'Pixels close together belong together, and a pattern means the same thing wherever it appears. Convolutions use both facts: small local filters, shared over the whole image. That means far fewer weights and better generalization.', 'With numbers from this network: the first convolution has 80 parameters. A fully connected layer with the same number of outputs would need 226,944.'],
        ['How do you compute the output size of a convolution?', '(N − K + 2P) / S + 1, rounded down. N is the input size, K the filter size, P the padding, S the stride.', 'Here: (14 − 3 + 0) / 1 + 1 = 12. To keep the size with stride 1, use padding of (K − 1) / 2, so 1 for a 3 × 3 filter.'],
        ['How many parameters does a convolution layer have?', '(K × K × input channels + 1) × output channels. The 1 is the bias. The image size does not matter.', 'The second convolution here: (3 × 3 × 8 + 1) × 12 = 876.'],
        ['What does pooling do? Is it required?', 'It shrinks the maps, which saves computation, widens the receptive field and makes the result less sensitive to small shifts. It has no weights. It is not required.', 'Many modern networks use convolutions with stride 2 instead, so the downsampling is learned. Global average pooling before the last layer is common because it replaces a large dense layer.'],
        ['What is a receptive field?', 'The part of the input image that can influence one neuron. It grows with depth, filter size, stride and pooling.', 'In this network: 3 × 3 after the first convolution, 4 × 4 after pooling, 8 × 8 after the second convolution, 10 × 10 after the second pooling.'],
        ['What is the difference between translation equivariance and invariance?', 'Equivariance: shift the input and the feature map shifts with it. Convolution does this. Invariance: shift the input and the output stays the same. Pooling adds some of this.', 'It is only approximate in practice. Stride, pooling and image borders all break it a little, which is one reason to train with shifted images.'],
        ['Why do very deep networks use residual connections?', 'Plain very deep networks become hard to train. A residual block adds its input to its output, so gradients have a direct path back and a block can easily learn to do nothing.', 'This is the idea behind ResNet. It is related to the LSTM, where memory is also updated by adding.'],
      ],
    },
  ],

  lstm: [
    {
      title: 'When order matters',
      say: `<p>A picture arrives all at once. Speech, text or prices arrive <b>one piece at a time</b>, and what came before changes what the next piece means. For that a network needs memory.</p>
        <p>We will use a tiny memory game with 12 steps. At each step a value arrives. When <b>Write</b> is ticked, the network must remember that value and keep answering with it until the next write. All other values are distractions.</p>`,
      tryIt: 'Tick and untick some Write boxes, and drag the values. The thick gray line is the correct answer. The thin line is the network.',
      show: ['seq'], sel: ['x', 1], t: 1,
      check: { q: 'Write was on at step 2 and never again. What is the correct answer at step 9?', a: ['The value from step 9', 'The value from step 2', 'The average of all values'], ok: 1, why: 'It has to carry the value from step 2 through 7 steps of distractions. That is a long-term dependency, the problem LSTMs were made for.' },
    },
    {
      title: 'A cell that passes notes to itself',
      say: `<p>An <b>LSTM</b> is one small network, called a cell, used again at every step with the same weights. From each step to the next it carries two things:</p>
        <ul><li><b>Memory</b> (the cell state): the long-term notes, on the line at the top.</li><li><b>Output</b> (the hidden state): what it chooses to show right now.</li></ul>
        <p>Each is a list of 4 numbers here, because this cell has 4 units. LSTM stands for long short-term memory.</p>`,
      tryIt: 'Play through the sequence. "Memory now" at one step becomes "Memory before" at the next.', play: true,
      show: ['stage', 'seq'], sel: ['c', 2], t: 1, lit: ['cPrev', 'hPrev', 'x', 'c', 'h', 'y', 'in'],
      check: { q: 'The sequence has 12 steps. How many sets of weights does the LSTM have?', a: ['12, one per step', '4, one per unit', '1, reused at every step'], ok: 2, why: 'Reusing the same cell is why it can read sequences of any length. It is weight sharing over time, like a filter shares weights over space.' },
    },
    {
      title: 'Forget gate: keep or erase?',
      say: `<p>The memory is controlled by <b>gates</b>. A gate is a layer whose outputs lie between 0 and 1, like a tap: 0 is closed, 1 is open.</p>
        <p>The <b>forget gate</b> is multiplied with the old memory. Near 1 means keep it. Near 0 means erase it. (So a high "forget" value means <i>remember</i>. The name trips up almost everybody.)</p>
        <p>This is step 2, where Write is on. The old memory is about to be replaced, so the gate is almost closed.</p>`,
      tryIt: 'Click step 3 below, where Write is off. The gate of unit 3 goes from about 0.1 to about 0.9.',
      show: ['stage', 'why', 'seq'], sel: ['f', 2], t: 1, lit: ['cPrev', 'hPrev', 'x', 'in', 'f'],
      check: { q: 'The forget gate is 0.95. What happens to the memory?', a: ['95% of it is erased', '95% of it is kept', 'It is replaced by 0.95'], ok: 1, why: 'The old memory is multiplied by the gate, so 0.95 keeps almost all of it.' },
    },
    {
      title: 'Input gate: let new things in?',
      say: `<p>Two parts decide what gets written:</p>
        <ul><li>The <b>candidate</b> is the new content that could be stored, from −1 to 1.</li><li>The <b>input gate</b> says how much of it gets in, from 0 to 1.</li></ul>
        <p>They are multiplied. A great candidate behind a closed gate changes nothing. That is how the cell ignores the distractions.</p>`,
      tryIt: 'Compare step 2 (Write on) with step 3 (Write off). Watch unit 3 of the input gate, and see which input pushes it open.',
      show: ['stage', 'why', 'seq'], sel: ['i', 2], t: 1, lit: ['hPrev', 'x', 'in', 'i', 'g'],
      check: { q: 'Why does the candidate use tanh while the gates use sigmoid?', a: ['Content can be negative, a gate is a share from 0 to 1', 'Tanh is faster', 'It makes no difference'], ok: 0, why: 'You need to store both positive and negative values, so −1 to 1 fits. A gate answers "how much?", so 0 to 1 fits.' },
    },
    {
      title: 'Update the memory',
      say: `<p>Now both parts come together, in one line:</p>
        <p class="formula">new memory = forget gate × old memory + input gate × candidate</p>
        <p>Look at what is <b>not</b> there: no weight matrix and no squashing on the memory line. If the forget gate is 1 and the input gate is 0, the memory passes through untouched. That is the heart of the LSTM.</p>`,
      tryIt: 'Play through time and watch the thick lines. A thicker line means that gate is more open.', play: true,
      show: ['stage', 'why', 'seq'], sel: ['c', 2], t: 1, lit: ['cPrev', 'f', 'i', 'g', 'c'],
      check: { q: 'Forget gate = 1 and input gate = 0. What is the new memory?', a: ['0', 'Exactly the old memory', 'Exactly the candidate'], ok: 1, why: '1 × old memory + 0 × candidate = old memory. This is how it can hold a value for many steps.' },
    },
    {
      title: 'Output gate: what to show',
      say: `<p>The memory may hold things that are not needed right now. The <b>output gate</b> decides how much of it is shown.</p>
        <p class="formula">output = output gate × tanh(memory)</p>
        <p>The output goes to two places: a last small layer that gives the answer, and back into the cell, where all gates read it at the next step.</p>`,
      tryIt: 'Click <b>Answer</b> on the right of the diagram to see how the 4 outputs become one number.',
      show: ['stage', 'why', 'seq'], sel: ['h', 2], t: 1, lit: ['c', 'o', 'h', 'y'],
      check: { q: 'The output gate is 0. What happens to the memory?', a: ['It is erased', 'It stays, but is hidden for now', 'It is copied into the answer'], ok: 1, why: 'The output gate only controls what is shown. Only the forget gate can erase memory.' },
    },
    {
      title: 'See the gates at work',
      say: `<p>Here is the whole sequence at once, for unit 3. Read it from left to right.</p>
        <p>At every step where Write is on, the forget gate drops and the input gate opens: erase, then store. In between it is the other way round: keep, and ignore.</p>
        <p>Nobody told it to do that. It is simply the behavior that made the loss small. Other units are messier: networks spread their work, and real ones are rarely this easy to read.</p>`,
      tryIt: 'Tick Write at step 4 and see both gates react. Press <b>New sequence</b> for more examples. Click a unit in the diagram to compare units.',
      show: ['stage', 'seq', 'gates', 'newseq'], sel: ['f', 2], t: 1,
      check: { q: 'What pattern tells you that the cell is holding on to a value?', a: ['Forget gate high, input gate low', 'Forget gate low, input gate high', 'Both gates low'], ok: 0, why: 'Keep the old memory and let nothing new in. The opposite pattern means: replace.' },
    },
    {
      title: 'Why not a simpler network?',
      say: `<p>Before the LSTM there was the plain <b>recurrent network</b> (RNN). It has no protected memory: everything passes through the same weights and squashing at every step.</p>
        <p>Training sends the error signal back through all those steps, and each one multiplies it. Multiply by 0.6 twelve times and 0.2% is left. The early steps learn almost nothing. This is the <b>vanishing gradient</b> problem.</p>
        <p>On the LSTM's memory line, the signal is multiplied by the forget gate. With 0.95, twelve steps still leave 54%.</p>`,
      tryIt: 'Train this LSTM from zero. At first its answer is a flat line. Then the gates start to work.',
      show: ['train', 'seq', 'gates'], fresh: true, sel: ['f', 2], t: 1,
      check: { q: 'How does an LSTM fight vanishing gradients?', a: ['It uses a higher learning rate', 'Its memory is updated by adding, with a gate that can stay near 1', 'It only looks at the last step'], ok: 1, why: 'The additive memory line gives the error signal a path that hardly shrinks, as long as the forget gate stays open.' },
    },
    {
      title: 'Interview practice: LSTM',
      qa: [
        ['Why use an LSTM instead of a plain RNN?', 'Plain RNNs struggle with long-range dependencies, because gradients shrink or explode when they pass through many steps. The LSTM adds a memory line that is updated by adding, controlled by gates, so information and gradients survive longer.', 'Along the memory line, the gradient from one step to the previous one is mainly the forget gate. In a plain RNN it is a weight matrix times the slope of tanh, multiplied again and again.'],
        ['Walk me through one LSTM step.', 'Read the input and the previous output. The forget gate decides what to erase, the input gate and the candidate decide what to add, the memory is updated, and the output gate decides what to show.', 'f = σ(W_f·[h, x] + b_f)<br>i = σ(W_i·[h, x] + b_i)<br>g = tanh(W_g·[h, x] + b_g)<br>c = f × c_before + i × g<br>o = σ(W_o·[h, x] + b_o)<br>h = o × tanh(c)<br>Here h inside the brackets is the output of the previous step, and × is element by element.'],
        ['What is the difference between the cell state and the hidden state?', 'The cell state is the long-term memory, protected by the gates. The hidden state is the filtered view of it that is used for the answer and passed to the gates at the next step.', 'When you stack LSTM layers, the next layer receives the hidden state, not the cell state.'],
        ['Does the LSTM completely solve vanishing gradients?', 'No, it reduces the problem. If the forget gate is below 1 for hundreds of steps, the signal still fades.', 'It also does not prevent exploding gradients. The standard fix for those is gradient clipping. A common trick is to start the forget gate bias at 1, so the cell remembers by default. This site does that.'],
        ['How many parameters does an LSTM layer have?', '4 × ((inputs + units) × units + units). There are four small layers: three gates and the candidate.', 'Here: 4 × ((2 + 4) × 4 + 4) = 112. PyTorch keeps two bias vectors per gate, so it reports 128 for the same layer.'],
        ['LSTM or GRU?', 'A GRU is a simpler version with two gates and no separate cell state. It has fewer parameters and is a bit faster. Results are often similar, so try both.', 'The GRU ties forgetting and writing together: what it does not keep, it replaces.'],
        ['Why did transformers replace LSTMs for language?', 'An LSTM must read step by step and squeeze the past into a fixed-size state. A transformer uses attention to look at all positions directly, and it trains in parallel, so it scales much better on GPUs.', 'LSTMs still make sense for small models, streaming data and small devices: they need constant memory per step, while the cost of standard attention grows with the square of the sequence length.'],
      ],
    },
  ],

  ae: [
    {
      title: 'Copying is easy. Squeezing is hard.',
      say: `<p>An <b>autoencoder</b> has a job that sounds silly: take a picture in, give the same picture out.</p>
        <p>The catch is in the middle. The picture is 196 numbers, but it must pass through a <b>bottleneck</b> of only 2. To rebuild the picture from 2 numbers, the network has to discover what really matters about digits.</p>
        <p>It needs no labels. The picture itself is the correct answer. This is called <b>self-supervised learning</b>.</p>`,
      tryIt: 'Follow the picture from left to right: 196 numbers, 64, 2, 64, and 196 again. The copy is blurry, and that is expected.',
      show: ['stage'], sel: [2, 0],
      check: { q: 'What would happen if the middle were as wide as the picture?', a: ['It would learn better features', 'It could copy the picture without learning anything', 'It could not be trained'], ok: 1, why: 'With enough room it can pass every pixel straight through. The squeeze is what forces it to find structure.' },
    },
    {
      title: 'The encoder reads the picture',
      say: `<p>The first half is the <b>encoder</b>. Its neurons work like the one in the basics lesson: each reads all 196 pixels, multiplies them by weights, adds up, and applies ReLU.</p>
        <p>Because each neuron has 196 weights, we can draw its weights as a picture. Ink on orange pushes the neuron up. Ink on blue pushes it down.</p>`,
      tryIt: 'Click some encoder neurons that are lit up, and compare their weight pictures in the panel.',
      show: ['stage', 'why'], focus: [0, 1], sel: [1, 49],
      check: { q: 'How is this layer different from a convolution?', a: ['Every neuron reads the whole picture with its own weights', 'It has no bias', 'It cannot use ReLU'], ok: 0, why: 'This is a fully connected (dense) layer. Autoencoders for larger images usually use convolutions instead, for the reasons in the ConvNN lesson.' },
    },
    {
      title: 'The bottleneck: 2 numbers',
      say: `<p>The encoder squeezes everything into the <b>code</b>, also called the <b>latent representation</b>. Here that is just 2 numbers between −1 and 1.</p>
        <p>These 2 numbers are everything the rest of the network will ever know about the picture. Nobody decides what they mean. The network makes up its own language.</p>`,
      tryIt: 'Press <b>Next test digit</b> a few times and watch the 2 numbers change.',
      show: ['stage', 'why', 'trio'], focus: [1, 2], sel: [2, 0],
      check: { q: 'What does the first code number stand for?', a: ['Which digit it is', 'How thick the stroke is', 'Whatever the network found useful'], ok: 2, why: 'There are no labels, so nothing ties a code number to an idea we would name. Sometimes you can guess a meaning by changing it and looking at the result.' },
    },
    {
      title: 'The decoder rebuilds it',
      say: `<p>The second half is the <b>decoder</b>. It never sees the original. It gets the 2 numbers and has to draw the picture.</p>
        <p>It works like layered paint. Each decoder neuron owns one faint picture. Its value says how strongly that picture is added. The sum of all of them is the result.</p>`,
      tryIt: 'Click some lit decoder neurons. At the bottom of the panel you see the picture each one adds.',
      show: ['stage', 'why'], focus: [2, 4], sel: [3, -1],
      check: { q: 'What does the decoder get as its input?', a: ['The original picture and the code', 'Only the code', 'The label of the digit'], ok: 1, why: 'If it could see the original, the code would not need to contain anything useful.' },
    },
    {
      title: 'What got lost?',
      say: `<p>To train it, compare the rebuilt picture with the input, pixel by pixel. The difference is the <b>reconstruction loss</b>.</p>
        <p>In the third picture, blue marks ink that is missing and orange marks ink that should not be there. With only 2 numbers the network keeps the rough shape and loses the personal details.</p>`,
      tryIt: 'Go through some digits. Which ones survive the squeeze, and which turn into something else?',
      show: ['stage', 'trio'], sel: [2, 0],
      check: { q: 'An autoencoder was trained only on normal machine sounds. A broken machine gives a very high loss. Why is that useful?', a: ['It means training failed', 'High loss can flag unusual inputs', 'It shows the code is too large'], ok: 1, why: 'It only learned to rebuild what it has seen, so unusual inputs come out badly. This is a popular way to detect anomalies.' },
    },
    {
      title: 'A map of digits',
      say: `<p>Two numbers are a position on a map, so we can draw where every test digit lands. Similar digits end up as neighbors: the 1s in the lower left, the 0s near the top, most 7s to the lower right. The network was never told which is which.</p>
        <p>You can also go backward: pick any point and let the decoder draw it. Now it makes digits that nobody ever wrote.</p>`,
      tryIt: 'Drag across the map. Then switch to "What each spot decodes to" and find the places where one digit melts into another.',
      show: ['stage', 'map'], focus: [2, 4], sel: [2, 0],
      check: { q: 'You pick a point in an empty area of the map. What do you get?', a: ['Always a clean digit', 'Nothing', 'Possibly a shape that is no real digit'], ok: 2, why: 'Nothing trained the empty areas. Fixing exactly that is the idea of the variational autoencoder (VAE), which trains the map to be filled without gaps.' },
    },
    {
      title: 'How small should the code be?',
      say: `<p>The size of the code is the most important choice you make. Too small, and details are lost. Too large, and it just copies and learns little.</p>
        <p>All three sizes here had the same amount of training. The average error per pixel is about 0.10 with 2 numbers, 0.06 with 8, and 0.03 with 32.</p>`,
      tryIt: 'Switch the code between 2, 8 and 32 numbers at the top, and compare the rebuilt picture.',
      show: ['stage', 'code', 'trio'], sel: [2, 0],
      check: { q: 'The code with 32 numbers has the lowest error. Is it always the best choice?', a: ['Yes, lower error is always better', 'No, it depends on what the code is for', 'No, it is always too slow'], ok: 1, why: 'For a sharp copy, yes. To compress more, to draw a map or to detect anomalies, a smaller code can work better.' },
    },
    {
      title: 'Now train it yourself',
      say: `<p>This one starts from random weights, with one head start: it already knows the average of all digits. That is the pale blob you see for every input.</p>
        <p>During training it learns to move away from the average and draw each digit differently. On the map, you can watch the digits spread out and sort themselves.</p>`,
      tryIt: 'Press <b>Train</b> and watch the map. The clusters form without a single label.',
      show: ['train', 'trio', 'map'], fresh: true, sel: [2, 0],
      check: { q: 'Before training, every input gives the same blob. Why is that a good first guess?', a: ['The average has the lowest error if you know nothing else', 'Random pictures are not allowed', 'It is the digit 8'], ok: 0, why: 'If you may give only one answer for everything, the average makes the smallest squared error. A trained model has to beat that baseline.' },
    },
    {
      title: 'Interview practice: autoencoder',
      qa: [
        ['What is an autoencoder, and what is it used for?', 'A network trained to rebuild its input through a bottleneck. The encoder compresses, the decoder rebuilds. It is used for dimensionality reduction, denoising, anomaly detection and learning features without labels.', 'Image generators such as latent diffusion models use one too: they do the expensive generation in the small code space and decode at the end.'],
        ['Why is the bottleneck needed?', 'Without a limit, the network can learn to copy the input and the code tells you nothing.', 'A narrow layer is not the only possible limit. A sparse autoencoder has a wide code but allows only a few active units. A denoising autoencoder gets a damaged input and must output the clean one.'],
        ['How does an autoencoder compare to PCA?', 'Both compress data. PCA can only use straight directions. An autoencoder with nonlinear activations can follow curved structure.', 'A linear autoencoder with squared error learns the same subspace as PCA, though not necessarily the same axes. PCA is faster, has an exact solution and is a good baseline to try first.'],
        ['What is the difference between an autoencoder and a VAE?', 'A plain autoencoder gives each input one point. A variational autoencoder gives a probability distribution, and is trained so that all of them together resemble a standard normal distribution. That makes it possible to sample new data.', 'The VAE loss is the reconstruction loss plus a KL divergence term. To send gradients through the random sampling it uses the reparameterization trick: z = μ + σ × ε, with ε drawn from a standard normal.'],
        ['How would you use one for anomaly detection?', 'Train it on normal data only. For new data, measure the reconstruction error and raise a flag above a threshold you choose on validation data.', 'The main risk: a model with too much capacity may rebuild anomalies well too. Also watch for "normal" changing over time, which raises false alarms.'],
        ['How do you choose the size of the code?', 'Try several sizes and plot the validation error. Look for the point where a bigger code stops helping much, then check with the task you need the code for.', 'From this site: error per pixel 0.10 with 2 numbers, 0.06 with 8, 0.03 with 32. The gain per added number shrinks quickly.'],
        ['Which loss would you use?', 'Squared error for general real-valued data. Binary cross-entropy is common when pixels lie between 0 and 1, as here.', 'Both tend to give blurry pictures, because they reward the average of all plausible answers. Perceptual or adversarial losses give sharper images.'],
      ],
    },
  ],
};
if (typeof module !== 'undefined') module.exports = LESSONS;
