[ML Engineer from scratch](../../README.md)

# Stage 10: Monitoring and improving

How to prove the model is useful, notice when it gets worse, make it grow and design a whole system.

English · [Italiano](README.it.md)

## Lessons

- **45. [A/B tests: does the new model really help?](45-ab-testing/README.md)** (140 min): A more accurate model can earn less. The only way to know is to try it on half of the users. You learn to do it well: how many people you need, how long to wait and how not to fool yourself.
- **46. [Drift: noticing that the world has changed](46-drift-monitoring/README.md)** (140 min): A model does not break: it gets old. Customers change, prices rise, fraudsters learn. You build a system that notices in time, without waking you up every night for nothing.
- **47. [CI/CD for machine learning: releasing without fear](47-ci-cd-ml/README.md)** (135 min): A model can have a better metric and behave worse. You build the automatic checks that find it out before the customers do: tests on the code, on behaviour, on groups and on the exact version.
- **48. [MLOps: keeping a model alive for years](48-mlops/README.md)** (150 min): Putting a model online is the beginning. You build the complete cycle in miniature: versions of data and models, rules for retraining, promotion, rollback and the way back from an answer to the data.
- **49. [Quantization: smaller models](49-quantization/README.md)** (95 min): A model that takes 16 GB can fit in 4, almost without losing quality. You see how millions of weights are rounded, why a single number can ruin everything and how to remedy it.
- **50. [Distributed training: when one GPU is not enough](50-distributed-training/README.md)** (135 min): The model does not fit in memory, or training takes a month. You find out where the gigabytes go, how work is split among several GPUs and why twice the cards do not make you twice as fast.
- **51. [Designing an ML system from start to finish](51-ml-system-design/README.md)** (150 min): "We want to stop fraud with AI." Where do you start? A method in eight steps, with the sums to do at each one, applied to two complete cases. It is also the question they ask in interviews.

## Project: Final project: six months in a week

Simulate six months of traffic on your service, with drift and faults hidden by someone else, and run it as if it were real.

About 28 hours. **Done when:**

- [ ] Every fault detected, with time to discovery recorded
- [ ] One retraining approved and one rejected by the release gate
- [ ] A public, blameless incident report
