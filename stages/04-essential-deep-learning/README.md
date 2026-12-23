[ML Engineer from scratch](../../README.md)

# Stage 4: Essential deep learning

Networks, transformers and a method for finding out why they do not learn.

English · [Italiano](README.it.md)

## Lessons

- **14. [A complete neural network in NumPy](14-neural-network/README.md)** (100 min): Forward pass, backprop and training on non-linear data, without a framework.
- **15. [The PyTorch training loop, line by line](15-pytorch-training-loop/README.md)** (80 min): Dataset, loop, validation and checkpoints: the skeleton you will reuse in every project.
- **16. [When the network will not learn](16-training-debugging/README.md)** (60 min): A diagnostic protocol: from a single batch to the curves, one suspect at a time.
- **17. [Embeddings: meaning as position](17-embeddings/README.md)** (80 min): From context to vectors, from similarity to semantic search.
- **18. [Attention, one tensor at a time](18-attention/README.md)** (100 min): Query, key, value, causal mask and multiple heads: the heart of every transformer.

## Project: Text classifiers head to head

TF-IDF with logistic regression, embeddings plus a linear classifier, a fine-tuned transformer: who wins, and at what price?

About 14 hours. **Done when:**

- [ ] Same splits and several seeds for all
- [ ] Latency and cost beside quality
- [ ] A recommendation that cites the numbers
