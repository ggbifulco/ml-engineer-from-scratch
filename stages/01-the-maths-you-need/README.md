[ML Engineer from scratch](../../README.md)

# Stage 1: The maths you need

*Level: Foundations.* The maths behind almost every algorithm, explained from scratch: vectors and matrices, functions, derivatives, probability, statistics, optimisation. Then Git and tests, which you will need in every project.

English · [Italiano](README.it.md)

## Lessons

- **1. [Vectors, matrices and NumPy](01-numpy-vectors/README.md)** (120 min): How to turn things into numbers, how to measure how alike they are, and how to do millions of calculations in a few thousandths of a second.
- **2. [Linear algebra: what a matrix does](02-linear-algebra/README.md)** (150 min): A matrix transforms vectors: it stretches them, turns them, flattens them. Seeing how is what lets you read any model, and even compress a photo.
- **3. [Functions, exponentials and logarithms](03-functions-exp-log/README.md)** (120 min): What a function is, why things that double fool us, what logarithms are for, and how a model turns scores into probabilities.
- **4. [Derivatives, gradients and the chain rule](04-derivatives-chain-rule/README.md)** (150 min): How to measure the effect of a small change, and how to follow it through many functions in a row. It is the maths that lets a model learn.
- **5. [Probability: reasoning under uncertainty](05-probability-for-ml/README.md)** (140 min): Distributions, expected value, conditional probability and Bayes' theorem, all the way to writing a spam filter and seeing how an LLM picks the next word.
- **6. [Statistics: telling a real result from luck](06-statistics-for-ml/README.md)** (140 min): Mean and median, spread, correlation, confidence intervals. And the question you will always ask: is the new model really better, or was it lucky?
- **7. [Entropy and cross-entropy: measuring surprise](07-entropy-cross-entropy/README.md)** (130 min): How much an event surprises us, how uncertain a situation is, and what wrong predictions cost. This is where the loss used to train almost every model comes from.
- **8. [Backpropagation and autograd from scratch](08-gradients-autodiff/README.md)** (170 min): Build in a hundred lines the engine that computes gradients on its own, the same one that sits inside PyTorch, and use it to train your first small network.
- **9. [Optimisation: from gradient descent to Adam](09-optimization/README.md)** (150 min): You can compute the gradient. Now you learn to use it well: how long a step should be, why only a few examples are used at a time, and what Adam does, the most widely used way to train models.
- **10. [Git, environments and tests: working without fear of breaking everything](10-git-testing/README.md)** (150 min): The tools every project takes for granted. You find out how Git recognises files, solve a conflict, write your first tests and find in 6 checks, out of 60 commits, the one that broke everything.

## Project: Image compressor and spam filter

Two command-line tools with no ML library: one compresses with SVD, the other classifies messages with Bayes.

About 8 hours. **Done when:**

- [ ] Compression and quality compared on three images
- [ ] The filter explains each decision with the words that mattered
- [ ] Automated tests on edge cases
