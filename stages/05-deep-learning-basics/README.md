[ML Engineer from scratch](../../README.md)

# Stage 5: Deep learning basics

*Level: Foundations.* Neural networks, attention and a method for finding out what is wrong when a model does not learn.

English · [Italiano](README.it.md)

## Lessons

- **26. [Your first complete neural network](26-neural-network/README.md)** (180 min): Put the whole module together: matrices, softmax, cross-entropy, backpropagation and mini-batches. With NumPy alone you build a network that separates three intertwined spirals.
- **27. [The training loop in PyTorch](27-pytorch-training-loop/README.md)** (140 min): Five lines repeated thousands of times: that is how almost every neural network learns. You write them one by one, add validation and checkpoints, and learn to resume an interrupted training.
- **28. [The network does not learn: how to find the problem](28-training-debugging/README.md)** (135 min): Neural networks break silently: no error, just a mediocre model. You learn six checks to run always in the same order, and test them on five faulty networks.
- **29. [Convolutional and recurrent networks: images, signals, sequences](29-cnn-rnn/README.md)** (170 min): A dense network does not know that two pixels are neighbours, nor that yesterday comes before today. You build the two families that do, see where they work, where they forget, and when to choose them even today instead of a transformer.
- **30. [Embeddings: representing meaning with vectors](30-embeddings/README.md)** (150 min): How does a computer know that cat and dog are more alike than cat and truck? It finds out from texts, and you build the system that does it: first by counting words, then with a small network.
- **31. [Attention: how words influence each other](31-attention/README.md)** (170 min): The mechanism at the heart of every LLM, built one step at a time: query, key, value, causal mask, multiple heads, position and KV cache.

## Project: The network that does not learn

Train a network in PyTorch on small images, then break it on purpose in five different ways and build a guide to recognising each fault from its curves.

About 12 hours. **Done when:**

- [ ] The network beats a logistic regression on the same data, over several seeds
- [ ] For each fault you have the curve, the cause and the fix
- [ ] Someone else, using your guide, finds a fault you have not told them about
