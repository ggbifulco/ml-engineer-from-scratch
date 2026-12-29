[ML Engineer from scratch](../../README.md)

# Stage 8: From model to production

*Level: Professional.* Reproducible pipelines, experiment tracking, a reliable API and automatic checks at every change.

English · [Italiano](README.it.md)

## Lessons

- **39. [Training pipelines: from a notebook to a reliable process](39-ml-pipelines/README.md)** (140 min): A model has to be retrained every month, by someone who is not you. You turn the notebook into seven steps that check the data, stop when something is off and publish only better models.
- **40. [Experiments: tracking them and comparing them well](40-experiment-tracking/README.md)** (135 min): After thirty tries nobody remembers which was the best, or why. You build a logbook, learn to search for settings methodically and to tell a real improvement from a stroke of luck.
- **41. [Model serving: making a model available to an app](41-model-serving/README.md)** (145 min): A model saved in a file is of no use to anyone. You build a service that receives requests, rejects wrong ones, tries a new version without risk and goes back in a few seconds.
- **42. [Training-serving skew: when the model sees different data](42-training-serving-skew/README.md)** (135 min): In the notebook the model is great, in production it gets things wrong. The model is the same: the numbers it receives have changed. You learn where the differences come from and how to find them in a day.
- **43. [Docker and CI/CD: releasing without breaking things](43-docker-cicd/README.md)** (130 min): An AI app changes every week: code, prompt, model. You learn to package it so that it works everywhere and to build a pipeline that stops worse versions by itself.

## Project: Complete prediction service

From data source to containerised API: one command to retrain, one to release, one to roll back.

About 18 hours. **Done when:**

- [ ] Corrupt data stops the pipeline with a clear message
- [ ] Version change without failed requests
- [ ] Parity check between offline and online features
