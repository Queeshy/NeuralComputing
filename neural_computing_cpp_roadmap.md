# Neural Computing from Scratch: A Build-in-C++ Roadmap

> **The plan:** learn each architecture by *building it in C++ yourself*, then turn that hard-won understanding into a tutorial. Building first is what makes the teaching authentic — you can't explain a gradient you haven't debugged.

---

## The philosophy: the abstraction ladder

Most courses teach the math and stop. The gap you're filling is the *programming* — and the way to fill it is to show every concept at three rungs of a ladder:

```
RUNG 1 — the one-liner        sklearn / Keras / PyTorch       ~1 line
         "what you call"      MLPClassifier().fit(X, y)

RUNG 2 — what's underneath    the framework's own logic       ~dozens of lines
         "what it does"       forward pass, autograd, optimiser step

RUNG 3 — the real thing       C++ from scratch                ~hundreds of lines
         "how it's built"     matrix loops, manual graph, memory, cache,
                              SIMD, the optimisations that make it fast
```

The teaching payload is the **contraction/expansion** between rungs: one line at the top *is* hundreds of lines at the bottom, and the interesting part — the part nobody shows — is everything in between, plus *why* the fast version is fast.

C++ is the right "bottom rung" because it's literally what the library cores are written in: PyTorch's ATen, TensorFlow's core, ggml/llama.cpp. When you write the C++ version, you're not doing a toy exercise — you're doing a smaller version of what the real engineers did.

---

## How to read each rung

Every architecture below follows the same shape, so the progression reads as one continuous build:

- **What it is** — the idea in a sentence.
- **New concept** — the one thing this rung teaches that the previous didn't.
- **Builds on** — what you must have working first.
- **The ladder** — the one-liner → what's underneath → the C++ reality.
- **Optimisations to explore** — where the "why is the fast version fast" content lives.
- **Checkpoint** — how you know you've actually got it.

---

## Rung 0 — The single neuron (you've already built this)

- **What it is:** a weighted sum plus a nonlinearity — logistic regression. Your xG model is exactly this.
- **New concept:** the neuron, the sigmoid, and a single gradient-descent update.
- **Builds on:** nothing — it's the atom.
- **The ladder:**
  - One-liner: `LogisticRegression().fit(X, y)`
  - Underneath: `z = w·x + b`, `p = sigmoid(z)`, loss, one gradient, `w -= lr * grad`.
  - C++ reality: a dot product, a `sigmoid()`, a derivative, a loop. ~40 lines.
- **Optimisations to explore:** vectorising the dot product; why a single `double` loop is already faster than you'd think.
- **Checkpoint:** you can train it to separate two clouds of points and explain every line.

---

## Rung 1 — Multilayer Perceptron (the vanilla NN) ← **start here**

- **What it is:** neurons stacked into layers, with at least one *hidden* layer between input and output.
- **New concept:** hidden layers + nonlinearity unlock problems a single neuron *cannot* solve. The canonical demo is **XOR** — not linearly separable, so your single-neuron xG-style model fails on it, and a 2-layer net cracks it. That contrast is the perfect opening hook.
- **Builds on:** Rung 0, plus a `Matrix` class.
- **The ladder:**
  - One-liner: `MLPClassifier(hidden_layer_sizes=(8,))` or `Sequential([Dense(8), Dense(1)])`.
  - Underneath: forward pass = a chain of `matmul + bias + activation`; backward pass = the chain rule run in reverse through those same layers.
  - C++ reality: the `Matrix` class, a `Layer` (weights + forward), manual backprop through two layers, SGD. This is where backprop-by-hand lives — do it once, painfully, on paper and in code, so you understand what Rung 2 is about to automate.
- **Optimisations to explore:** loop order in matmul (cache behaviour — you can *measure* a multiple-x speedup); avoiding matrix copies (move semantics, references); batching multiple samples into one matmul.
- **Checkpoint:** your net learns XOR, then learns MNIST digits above ~95%. You overfit 10 samples perfectly first (proof the gradients are right).

---

## Rung 2 — The autodiff engine (the keystone)

- **What it is:** not an architecture — the machinery that records operations into a graph and computes gradients automatically. A miniature PyTorch autograd.
- **New concept:** reverse-mode automatic differentiation. After this, you *never derive a gradient by hand again* — you only write forward passes.
- **Builds on:** Rung 1 (you need to have suffered manual backprop to appreciate this).
- **The ladder:**
  - One-liner: `loss.backward()`.
  - Underneath: a computation graph where each node remembers its inputs and a "how to backprop through me" function; backward = walk the graph in reverse, apply the chain rule.
  - C++ reality: a `Tensor` node holding data + grad + a `std::function` closure + parent pointers; a topological sort; `shared_ptr` for shared ownership of the graph. This is the single most valuable thing you'll build — `loss.backward()` is *one line* that expands into the whole graph engine.
- **Optimisations to explore:** in-place gradient accumulation; reusing buffers instead of allocating per op; why frameworks fuse operations.
- **Checkpoint:** a **numerical gradient check** passes (analytical grad ≈ `(f(w+ε) − f(w−ε)) / 2ε`). Then you re-implement Rung 1's MLP on top of the engine with *zero* hand-written gradients.

---

## Rung 3 — Making training actually work

- **What it is:** the engineering layer — better optimisers, initialisation, regularisation.
- **New concept:** naive SGD is fragile; real training needs Adam/momentum, sensible weight init, dropout, normalisation.
- **Builds on:** Rung 2.
- **The ladder:**
  - One-liner: `optimizer=Adam(lr=1e-3)`, `Dropout(0.5)`, `BatchNorm()`.
  - Underneath: Adam keeps running mean/variance of each gradient; dropout randomly zeros activations; batchnorm renormalises layer inputs.
  - C++ reality: an `Optimizer` base class with `SGD` and `Adam` subclasses (per-parameter state); a dropout mask; the batchnorm forward/backward. Mostly small, very instructive code.
- **Optimisations to explore:** why Adam's per-parameter state costs 2× memory; gradient clipping (you'll need it for Rung 5); learning-rate schedules.
- **Checkpoint:** the same model trains faster and to a better score with Adam than with SGD, and you can explain *why* from the update equations.

---

## Rung 4 — Convolutional Neural Network (CNN)

- **What it is:** a network specialised for grid data (images) via local, weight-shared filters.
- **New concept:** weight sharing + local receptive fields — far fewer parameters, translation awareness.
- **Builds on:** Rungs 2–3.
- **The ladder:**
  - One-liner: `Conv2D(32, kernel_size=3)`.
  - Underneath: slide a small filter across the image, dot-product at each position; pool to downsample.
  - C++ reality: the naive convolution is a 4–6 deep nested loop — *brutally* slow, and that's the point. Then you discover **im2col**: reshape the convolution into one big matmul and reuse your fast `matmul`. The slow-loop → im2col jump is one of the best "here's the optimisation" stories in the whole roadmap.
- **Optimisations to explore:** im2col; why GPUs love convolutions-as-matmuls; memory cost of im2col vs direct conv.
- **Checkpoint:** a small CNN beats your MLP on MNIST and you can articulate why weight sharing helps.

---

## Rung 5 — Recurrent Neural Network (vanilla RNN)

- **What it is:** a network that processes a *sequence* one element at a time, carrying a hidden state forward.
- **New concept:** recurrence + a shared-across-time weight matrix + backprop *through time* (BPTT). And you'll hit the **vanishing/exploding gradient** problem firsthand — which sets up Rung 6.
- **Builds on:** Rungs 2–3 (your autodiff makes BPTT almost free).
- **The ladder:**
  - One-liner: `SimpleRNN(64)`.
  - Underneath: `h_t = tanh(W_x·x_t + W_h·h_{t-1} + b)`, unrolled over the sequence; gradients flow back across every time step.
  - C++ reality: a loop over time that reuses one cell's weights; the graph your autodiff builds now spans the whole sequence. Gradient clipping (from Rung 3) becomes mandatory.
- **Optimisations to explore:** truncated BPTT (cap how far back gradients flow); why long sequences blow up memory.
- **Checkpoint:** it learns a toy sequence task (e.g. predict the next char in a repeating pattern), and you can *demonstrate* the vanishing gradient on a long sequence.

---

## Rung 6 — LSTM / GRU (your original goal)

- **What it is:** a gated RNN. The cell-state "highway" plus learnable gates let gradients survive across long sequences.
- **New concept:** gating — sigmoids acting as soft valves (each one is a Rung-0 neuron!) deciding what to forget, write, and expose. This is the precise mechanism that fixes vanishing gradients.
- **Builds on:** Rung 5. Critically, by now an LSTM is *RNN + four gates* — incremental, not from-scratch. This is why we didn't start here.
- **The ladder:**
  - One-liner: `LSTM(128)`.
  - Underneath: forget/input/output gates + candidate cell; `c_t = f⊙c_{t-1} + i⊙g`; `h_t = o⊙tanh(c_t)`.
  - C++ reality: an `LSTMCell` owning 4 weight matrices + biases; the forward equations transcribed directly; gradients automatic thanks to Rung 2.
- **Optimisations to explore:** stacking the 4 gate matmuls into one big matmul; why frameworks fuse the whole cell into a single kernel.
- **Checkpoint:** the LSTM learns a sequence task the vanilla RNN couldn't, and you can point to the additive cell-state update as the reason.

---

## Rung 7 — Sequence-to-sequence (encoder–decoder)

- **What it is:** two RNNs/LSTMs — one encodes the input sentence into a state, the other decodes it into the output sentence. The English→Spanish translator.
- **New concept:** encoding to a fixed "thought vector"; decoding with teacher forcing; handling variable-length, non-aligned input/output.
- **Builds on:** Rung 6.
- **The ladder:**
  - One-liner: an encoder model + a decoder model wired together.
  - Underneath: encoder produces final `(h, c)`; decoder starts from it and generates word-by-word until `<eos>`.
  - C++ reality: two cells, a vocab/tokeniser, batching/padding, greedy then beam-search decoding.
- **Optimisations to explore:** length-bucketing batches to cut padding waste; beam search with a priority queue.
- **Checkpoint:** it produces recognisable (if rough) Spanish — *and* you feel the weakness: cramming a whole sentence into one vector loses information. That ache motivates Rung 8.

---

## Rung 8 — Attention

- **What it is:** instead of one fixed thought vector, the decoder looks back at *all* encoder states and dynamically weights which input words matter for each output word.
- **New concept:** learned, content-based weighting — the idea that powers everything modern.
- **Builds on:** Rung 7 (you'll appreciate it because you hit the bottleneck it solves).
- **The ladder:**
  - One-liner: an `Attention` layer dropped into the decoder.
  - Underneath: scores between decoder state and each encoder state → softmax → weighted sum.
  - C++ reality: a few matmuls and a softmax — surprisingly small code for such a large idea.
- **Optimisations to explore:** batching the attention scores; numerical-stable softmax.
- **Checkpoint:** translations improve, especially on longer sentences, and you can visualise which input words the model attends to.

---

## Rung 9 — Transformer (the modern endpoint)

- **What it is:** drop recurrence entirely; build the whole model out of *self-attention*. The architecture behind modern translation and LLMs.
- **New concept:** self-attention, multi-head attention, positional encoding, and *why* removing recurrence enables massive parallelism (the reason transformers won).
- **Builds on:** Rung 8 — attention is the core; now it's everywhere and there's no RNN left.
- **The ladder:**
  - One-liner: `Transformer(...)` / `nn.TransformerEncoderLayer`.
  - Underneath: Q/K/V projections, scaled dot-product attention, multiple heads, feed-forward blocks, residual connections + layer norm, positional encodings.
  - C++ reality: a substantial but *composable* build — every piece is something you've built before (matmul, softmax, layernorm, linear). This is the satisfying capstone where it all comes together.
- **Optimisations to explore:** why no-recurrence = full parallelism; the O(n²) attention cost; KV-caching at inference; flash-attention's memory trick (conceptually).
- **Checkpoint:** a small transformer matches or beats your seq2seq+attention translator, and you can explain why it trains faster despite being bigger.

---

## The dependency line

```
0 neuron → 1 MLP → 2 autodiff → 3 training tricks → 4 CNN
                          │
                          └→ 5 RNN → 6 LSTM → 7 seq2seq → 8 attention → 9 transformer
```

Rungs 0–3 are the trunk everything needs. Rung 4 (CNN) is a side branch you can do anytime after 3 — great for images but not required for the translation line. Rungs 5→9 are the sequence branch that leads back to (and well beyond) your original English→Spanish goal.

---

## Where this lands

Your original target — English→Spanish translation — is **Rung 7**, and a *better* version of it is **Rung 9**. By the time you get there you'll have built the entire modern stack from a single neuron up, in C++, and understood every optimisation that separates the one-line API from the library core. That's the whole story of neural computing, and it's exactly the story your site is missing from the world.

**Immediate next step:** build Rung 1 (the MLP) in C++. We already sketched the `Matrix` foundation — that carries straight over. Start with XOR (proves a hidden layer is necessary), then MNIST (proves it scales).
