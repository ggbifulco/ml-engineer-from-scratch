[ML Engineer from scratch](../../README.md)

# Stage 6: Keeping it alive

Prove it helps, notice when it degrades, make it grow.

English · [Italiano](README.it.md)

## Lessons

- **23. [A/B testing for models](23-ab-testing/README.md)** (60 min): Sample size, guardrail metrics and statistical traps.
- **24. [Drift: noticing the world has changed](24-drift-monitoring/README.md)** (60 min): Watching inputs, outputs and performance before users notice.
- **25. [CI/CD for machine learning](25-ci-cd-ml/README.md)** (60 min): Testing code, data and model, and releasing with a safe way back.
- **26. [Quantization: the same weights in fewer bits](26-quantization/README.md)** (70 min): Scales, zero points and calibration for smaller, faster models.
- **27. [Training on several GPUs](27-distributed-training/README.md)** (70 min): Data parallelism, gradient accumulation and when it is worth it.

## Project: Final project: six months in a week

Simulate six months of traffic on your service, with drift and faults hidden by someone else, and run it as if it were real.

About 28 hours. **Done when:**

- [ ] Every fault detected, with time to discovery recorded
- [ ] One retraining approved and one rejected by the release gate
- [ ] A public, blameless incident report
