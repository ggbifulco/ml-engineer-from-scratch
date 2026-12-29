[ML Engineer from scratch](../../README.md)

# Stage 10: Monitoring and improving

*Level: Professional.* How to prove the model is useful, with or without an experiment, notice when it gets worse and update it safely.

English · [Italiano](README.it.md)

## Lessons

- **47. [A/B tests: does the new model really help?](47-ab-testing/README.md)** (140 min): A more accurate model can earn less. The only way to know is to try it on half of the users. You learn to do it well: how many people you need, how long to wait and how not to fool yourself.
- **48. [Causal inference: measuring an effect without an A/B test](48-causal-inference/README.md)** (170 min): Those who receive the coupon spend more. But is it thanks to the coupon? You learn to tell cause from correlation when you cannot run an experiment, with four methods, the checks that disprove them and their limits.
- **49. [Drift: noticing that the world has changed](49-drift-monitoring/README.md)** (140 min): A model does not break: it gets old. Customers change, prices rise, fraudsters learn. You build a system that notices in time, without waking you up every night for nothing.
- **50. [CI/CD for machine learning: releasing without fear](50-ci-cd-ml/README.md)** (135 min): A model can have a better metric and behave worse. You build the automatic checks that find it out before the customers do: tests on the code, on behaviour, on groups and on the exact version.
- **51. [MLOps: keeping a model alive for years](51-mlops/README.md)** (150 min): Putting a model online is the beginning. You build the complete cycle in miniature: versions of data and models, rules for retraining, promotion, rollback and the way back from an answer to the data.
- **52. [Quantization: smaller models](52-quantization/README.md)** (95 min): A model that takes 16 GB can fit in 4, almost without losing quality. You see how millions of weights are rounded, why a single number can ruin everything and how to remedy it.

## Project: Six months of production in a week

Simulate six months of traffic on your service, with drift and faults hidden by someone else, and run it as if it were real.

About 28 hours. **Done when:**

- [ ] Every fault detected, with time to discovery recorded
- [ ] One retraining approved and one rejected by the release gate
- [ ] A public, blameless incident report
