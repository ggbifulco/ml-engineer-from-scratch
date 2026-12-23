<p align="center">
  <a href="https://futureintelligence.space/academy/paths/ml-engineer"><img src="assets/banner.svg" alt="ML Engineer from scratch" width="100%"></a>
</p>

<p align="center">
  <a href="https://github.com/ggbifulco/ml-engineer-from-scratch/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/ggbifulco/ml-engineer-from-scratch/tests.yml?branch=main&style=flat-square&label=tests&labelColor=0a0a0b" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-45d49a?style=flat-square&labelColor=0a0a0b" alt="Python 3.11+">
  <a href="#licence"><img src="https://img.shields.io/badge/licence-MIT%20%2B%20CC%20BY%204.0-45d49a?style=flat-square&labelColor=0a0a0b" alt="MIT + CC BY 4.0"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.it.md">Italiano</a> &nbsp;|&nbsp; <a href="https://futureintelligence.space/academy/paths/ml-engineer">Read it on the site</a> &nbsp;|&nbsp; <a href="#curriculum">Curriculum</a>
</p>

Learn to choose the simplest model that works, not to be fooled by numbers, and to build the system that keeps it alive: data, releases, experiments, monitoring.

- **Build first, then use the tool.** Each technique starts as short, readable Python. Then you see how it is done in production.
- **Every exercise has tests.** You write the functions, the tests tell you whether they hold. All 27 come with a solution.
- **No GPU, no API key.** Every lesson and exercise runs on a laptop.
- **Failures included.** Each lesson says where the technique breaks in real life.

<img src="assets/result.en.svg" alt="Output of a lesson of this course" width="100%">

<sub>Real output of lesson 6, on simulated payments. The model stays the same: only the point at which you act on it changes.</sub>

## Get started

To try it without installing anything, [open lesson 1 in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/01-numpy-vectors/lesson.ipynb). On your computer, with Python 3.11 or later:

```bash
git clone https://github.com/ggbifulco/ml-engineer-from-scratch.git
cd ml-engineer-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python learn.py next
```

## How a lesson works

```text
stages/01-hands-on-maths/01-numpy-vectors/
├── README.md         why it matters, how it works, where it breaks, quiz
├── lesson.py         the code of the lesson, ready to run
├── lesson.ipynb      the same lesson as a notebook
├── exercise.py       your turn: signatures and instructions
├── test_exercise.py  tells you whether it works
└── solution.py       for afterwards
```

| Command | What it does |
|---|---|
| `python learn.py` | Shows your progress |
| `python learn.py next` | Tells you what to do next |
| `python learn.py run 5` | Runs the code of lesson 5 |
| `python learn.py check 5` | Tests your exercise 5 and ticks it off when it passes |
| `pytest --solution` | Tests all the solutions |

## Curriculum

<img src="assets/roadmap.en.svg" alt="The six stages of the course" width="100%">

About 31 hours of lessons and 90 of projects. What you need to know first: basic Python, some SQL helps.

### 1. Hands-on maths

The four mathematical ideas behind almost every algorithm.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 1 | [Thinking in vectors with NumPy](stages/01-hands-on-maths/01-numpy-vectors/README.md) | Shapes, broadcasting and vectorised operations: the grammar everything else is written in. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/01-numpy-vectors/lesson.ipynb) |
| 2 | [The linear algebra you actually use](stages/01-hands-on-maths/02-linear-algebra/README.md) | Matrices as transformations, projections and SVD: what a model keeps and what it throws away. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/02-linear-algebra/lesson.ipynb) |
| 3 | [Probability for people who train models](stages/01-hands-on-maths/03-probability-for-ml/README.md) | Likelihood, entropy and cross-entropy: where the losses you use every day come from. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/03-probability-for-ml/lesson.ipynb) |
| 4 | [Gradients and autodiff from scratch](stages/01-hands-on-maths/04-gradients-autodiff/README.md) | An automatic differentiation engine in 50 lines: the same principle as PyTorch. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/04-gradients-autodiff/lesson.ipynb) |

**Project: [Image compressor and spam filter](stages/01-hands-on-maths/README.md).** Two command-line tools with no ML library: one compresses with SVD, the other classifies messages with Bayes.

### 2. Classic models

The repertoire that solves most business problems.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 5 | [Linear regression, seriously](stages/02-classic-models/05-linear-regression/README.md) | The simplest model, regularisation and the art of reading residuals. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/05-linear-regression/lesson.ipynb) |
| 6 | [Logistic regression and decision thresholds](stages/02-classic-models/06-logistic-regression/README.md) | From probability to action: the threshold is a cost decision, not 0.5. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/06-logistic-regression/lesson.ipynb) |
| 7 | [Trees and gradient boosting](stages/02-classic-models/07-gradient-boosting/README.md) | Each tree corrects the last: the method to beat on tabular data. | 85&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/07-gradient-boosting/lesson.ipynb) |
| 8 | [Clustering and PCA without labels](stages/02-classic-models/08-clustering-pca/README.md) | Finding structure in data, and knowing when you are making it up. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/08-clustering-pca/lesson.ipynb) |

**Project: [Churn prediction with a real decision](stages/02-classic-models/README.md).** A model that says whom to contact, given what each call costs and what each customer is worth.

### 3. Not being fooled

Honest evaluation, the real line between beginners and professionals.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 9 | [Splitting data and stopping leakage](stages/03-not-being-fooled/09-data-splits-leakage/README.md) | Why a model that is perfect in the lab fails on day one. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/09-data-splits-leakage/lesson.ipynb) |
| 10 | [Metrics that answer the right question](stages/03-not-being-fooled/10-classification-metrics/README.md) | Precision, recall, ROC and PR: choose the number before the model. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/10-classification-metrics/lesson.ipynb) |
| 11 | [Rare classes and honest probabilities](stages/03-not-being-fooled/11-calibration-imbalance/README.md) | Weights, sampling and calibration: when 0.8 really means 80%. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/11-calibration-imbalance/lesson.ipynb) |
| 12 | [Building features that matter](stages/03-not-being-fooled/12-feature-engineering/README.md) | Categories, dates, aggregates and target encoding without cheating. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/12-feature-engineering/lesson.ipynb) |
| 13 | [Forecasting time series](stages/03-not-being-fooled/13-time-series/README.md) | Naive baselines, rolling validation and lag features. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/13-time-series/lesson.ipynb) |

**Project: [Audit of someone else's model](stages/03-not-being-fooled/README.md).** Pick a highly rated public notebook, check whether its results hold and publish the analysis respectfully.

### 4. Essential deep learning

Networks, transformers and a method for finding out why they do not learn.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 14 | [A complete neural network in NumPy](stages/04-essential-deep-learning/14-neural-network/README.md) | Forward pass, backprop and training on non-linear data, without a framework. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/14-neural-network/lesson.ipynb) |
| 15 | [The PyTorch training loop, line by line](stages/04-essential-deep-learning/15-pytorch-training-loop/README.md) | Dataset, loop, validation and checkpoints: the skeleton you will reuse in every project. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/15-pytorch-training-loop/lesson.ipynb) |
| 16 | [When the network will not learn](stages/04-essential-deep-learning/16-training-debugging/README.md) | A diagnostic protocol: from a single batch to the curves, one suspect at a time. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/16-training-debugging/lesson.ipynb) |
| 17 | [Embeddings: meaning as position](stages/04-essential-deep-learning/17-embeddings/README.md) | From context to vectors, from similarity to semantic search. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/17-embeddings/lesson.ipynb) |
| 18 | [Attention, one tensor at a time](stages/04-essential-deep-learning/18-attention/README.md) | Query, key, value, causal mask and multiple heads: the heart of every transformer. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-essential-deep-learning/18-attention/lesson.ipynb) |

**Project: [Text classifiers head to head](stages/04-essential-deep-learning/README.md).** TF-IDF with logistic regression, embeddings plus a linear classifier, a fine-tuned transformer: who wins, and at what price?

### 5. From model to system

Repeatable pipelines, tracked experiments, an API you can trust.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 19 | [From notebook to pipeline](stages/05-from-model-to-system/19-ml-pipelines/README.md) | Reproducible steps, validated data and one artefact to move around. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/19-ml-pipelines/lesson.ipynb) |
| 20 | [Experiments you can defend](stages/05-from-model-to-system/20-experiment-tracking/README.md) | Tracking, hyperparameter search and comparisons with uncertainty. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/20-experiment-tracking/lesson.ipynb) |
| 21 | [Putting a model behind an API](stages/05-from-model-to-system/21-model-serving/README.md) | Contracts, tests, containers and releases you can undo. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/21-model-serving/lesson.ipynb) |
| 22 | [Training-serving skew](stages/05-from-model-to-system/22-training-serving-skew/README.md) | One definition for each feature, computed at the right moment. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/22-training-serving-skew/lesson.ipynb) |

**Project: [Complete prediction service](stages/05-from-model-to-system/README.md).** From data source to containerised API: one command to retrain, one to release, one to roll back.

### 6. Keeping it alive

Prove it helps, notice when it degrades, make it grow.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 23 | [A/B testing for models](stages/06-keeping-it-alive/23-ab-testing/README.md) | Sample size, guardrail metrics and statistical traps. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/23-ab-testing/lesson.ipynb) |
| 24 | [Drift: noticing the world has changed](stages/06-keeping-it-alive/24-drift-monitoring/README.md) | Watching inputs, outputs and performance before users notice. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/24-drift-monitoring/lesson.ipynb) |
| 25 | [CI/CD for machine learning](stages/06-keeping-it-alive/25-ci-cd-ml/README.md) | Testing code, data and model, and releasing with a safe way back. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/25-ci-cd-ml/lesson.ipynb) |
| 26 | [Quantization: the same weights in fewer bits](stages/06-keeping-it-alive/26-quantization/README.md) | Scales, zero points and calibration for smaller, faster models. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/26-quantization/lesson.ipynb) |
| 27 | [Training on several GPUs](stages/06-keeping-it-alive/27-distributed-training/README.md) | Data parallelism, gradient accumulation and when it is worth it. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/27-distributed-training/lesson.ipynb) |

**Project: [Final project: six months in a week](stages/06-keeping-it-alive/README.md).** Simulate six months of traffic on your service, with drift and faults hidden by someone else, and run it as if it were real.

## The other paths

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: From the first tensor to agents in production
- **[Computer Vision Engineer from scratch](https://github.com/ggbifulco/computer-vision-engineer-from-scratch)**: From the pixel to a camera that understands

Some lessons are shared between paths: if you have already done one, skip it.

## Contributing

Found a mistake or an unclear sentence? [Open an issue](https://github.com/ggbifulco/ml-engineer-from-scratch/issues/new/choose) or read [CONTRIBUTING](CONTRIBUTING.md). If the course is useful to you, a star helps other people find it.

## Author and credits

Written by **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

The build-first approach is inspired by [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) by Rohit Ghumare (MIT). The lessons, code and exercises here were written anew.

## Licence

Code: [MIT](LICENSE). Texts and images: [CC BY 4.0](LICENSE-CONTENT.md).
