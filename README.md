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

Learn to choose the simplest model that works, not to be fooled by numbers, and to build the system that keeps it alive: data, releases, cloud, experiments, monitoring.

- **Build first, then use the tool.** Each technique starts as short, readable Python. Then you see how it is done in production.
- **Every exercise has tests.** You write the functions, the tests tell you whether they hold. All 51 come with a solution.
- **No GPU, no API key.** Every lesson and exercise runs on a laptop.
- **Failures included.** Each lesson says where the technique breaks in real life.

<img src="assets/result.en.svg" alt="Output of a lesson of this course" width="100%">

<sub>Real output of lesson 12, on simulated payments. The model stays the same: only the point at which you act on it changes.</sub>

## Get started

To try it without installing anything, [open lesson 1 in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/01-numpy-vectors/lesson.ipynb). On your computer, with Python 3.11 or later:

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
stages/01-the-maths-you-need/01-numpy-vectors/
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

<img src="assets/roadmap.en.svg" alt="The 10 stages of the course" width="100%">

About 122 hours of lessons and 140 of projects. What you need to know first: basic Python.

### 1. The maths you need

The maths behind almost every algorithm, explained from scratch: vectors and matrices, functions, derivatives, probability, statistics, optimisation.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 1 | [Vectors, matrices and NumPy](stages/01-the-maths-you-need/01-numpy-vectors/README.md) | How to turn things into numbers, how to measure how alike they are, and how to do millions of calculations in a few thousandths of a second. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/01-numpy-vectors/lesson.ipynb) |
| 2 | [Linear algebra: what a matrix does](stages/01-the-maths-you-need/02-linear-algebra/README.md) | A matrix transforms vectors: it stretches them, turns them, flattens them. Seeing how is what lets you read any model, and even compress a photo. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/02-linear-algebra/lesson.ipynb) |
| 3 | [Functions, exponentials and logarithms](stages/01-the-maths-you-need/03-functions-exp-log/README.md) | What a function is, why things that double fool us, what logarithms are for, and how a model turns scores into probabilities. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/03-functions-exp-log/lesson.ipynb) |
| 4 | [Derivatives, gradients and the chain rule](stages/01-the-maths-you-need/04-derivatives-chain-rule/README.md) | How to measure the effect of a small change, and how to follow it through many functions in a row. It is the maths that lets a model learn. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/04-derivatives-chain-rule/lesson.ipynb) |
| 5 | [Probability: reasoning under uncertainty](stages/01-the-maths-you-need/05-probability-for-ml/README.md) | Distributions, expected value, conditional probability and Bayes' theorem, all the way to writing a spam filter and seeing how an LLM picks the next word. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/05-probability-for-ml/lesson.ipynb) |
| 6 | [Statistics: telling a real result from luck](stages/01-the-maths-you-need/06-statistics-for-ml/README.md) | Mean and median, spread, correlation, confidence intervals. And the question you will always ask: is the new model really better, or was it lucky? | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/06-statistics-for-ml/lesson.ipynb) |
| 7 | [Entropy and cross-entropy: measuring surprise](stages/01-the-maths-you-need/07-entropy-cross-entropy/README.md) | How much an event surprises us, how uncertain a situation is, and what wrong predictions cost. This is where the loss used to train almost every model comes from. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/07-entropy-cross-entropy/lesson.ipynb) |
| 8 | [Backpropagation and autograd from scratch](stages/01-the-maths-you-need/08-gradients-autodiff/README.md) | Build in a hundred lines the engine that computes gradients on its own, the same one that sits inside PyTorch, and use it to train your first small network. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/08-gradients-autodiff/lesson.ipynb) |
| 9 | [Optimisation: from gradient descent to Adam](stages/01-the-maths-you-need/09-optimization/README.md) | You can compute the gradient. Now you learn to use it well: how long a step should be, why only a few examples are used at a time, and what Adam does, the most widely used way to train models. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-the-maths-you-need/09-optimization/lesson.ipynb) |

**Project: [Image compressor and spam filter](stages/01-the-maths-you-need/README.md).** Two command-line tools with no ML library: one compresses with SVD, the other classifies messages with Bayes.

### 2. Classic machine learning

A map of the ways of learning, then the models that solve most business problems.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 10 | [The ways of learning: a map of machine learning](stages/02-classic-machine-learning/10-learning-types/README.md) | Supervised, unsupervised, semi-supervised, self-supervised, reinforcement: five words for a single question, where does the right answer come from. You try them on a belt of peaches, and meanwhile build your first two models: k-NN and SVM. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/10-learning-types/lesson.ipynb) |
| 11 | [Linear regression: predicting a number](stages/02-classic-machine-learning/11-linear-regression/README.md) | How much is a flat worth? You build the simplest model there is from scratch, learn to read its errors and discover why it sometimes pays to hold it back. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/11-linear-regression/lesson.ipynb) |
| 12 | [Logistic regression: from probability to decision](stages/02-classic-machine-learning/12-logistic-regression/README.md) | Is this payment a fraud? You turn a score into a probability, train the model from scratch and discover that the right threshold is not 0.5: it depends on what mistakes cost. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/12-logistic-regression/lesson.ipynb) |
| 13 | [Decision trees, random forests and gradient boosting](stages/02-classic-machine-learning/13-gradient-boosting/README.md) | A series of yes-or-no questions, repeated hundreds of times: it is the method to beat when the data sit in a table. You build it from scratch, one tree at a time. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/13-gradient-boosting/lesson.ipynb) |
| 14 | [Clustering and PCA: finding groups without labels](stages/02-classic-machine-learning/14-clustering-pca/README.md) | What kinds of customers do we have? Nobody wrote the answer in the data. You build k-means and PCA from scratch and learn to tell when the groups really exist and when you are imagining them. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/14-clustering-pca/lesson.ipynb) |

**Project: [Churn prediction with a real decision](stages/02-classic-machine-learning/README.md).** A model that says whom to contact, given what each call costs and what each customer is worth.

### 3. Evaluating a model properly

Splits, metrics, calibration, anomalies and explanations: this is where beginners and professionals part ways.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 15 | [Splitting data and avoiding leakage](stages/03-evaluating-a-model-properly/15-data-splits-leakage/README.md) | A model can score 100% in your tests and fail on its first day at work. You learn to split data honestly and to track down information that should not have been there. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/15-data-splits-leakage/lesson.ipynb) |
| 16 | [Precision, recall and the other metrics](stages/03-evaluating-a-model-properly/16-classification-metrics/README.md) | A model with 98% accuracy can be useless. You learn to read the four possible outcomes, to choose the right metric for the problem and to find the groups the average hides. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/16-classification-metrics/lesson.ipynb) |
| 17 | [Rare classes and calibrated probabilities](stages/03-evaluating-a-model-properly/17-calibration-imbalance/README.md) | If the model says 30%, does it really happen 30 times in 100? You learn to check it, to see why balancing the classes ruins the probabilities and to correct them in three ways. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/17-calibration-imbalance/lesson.ipynb) |
| 18 | [Feature engineering: giving the model the right questions](stages/03-evaluating-a-model-properly/18-feature-engineering/README.md) | "200 euros" says little, "ten times the usual spend" says almost everything. You learn to build features that really help: ratios, dates, categories, averages over time and missing values. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/18-feature-engineering/lesson.ipynb) |
| 19 | [Time series: forecasting the days ahead](stages/03-evaluating-a-model-properly/19-time-series/README.md) | How many loaves should you bake next week? You take sales apart, build a model that beats the naive rule and turn the forecast into a decision, with its margin of error. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/19-time-series/lesson.ipynb) |
| 20 | [Anomaly detection: finding what should not be there](stages/03-evaluating-a-model-properly/20-anomaly-detection/README.md) | A pump breaks down twice a year, so there are hardly any faults to show a model. You learn to recognise the odd by knowing the normal well: robust thresholds, Mahalanobis, isolation forest, LOF and autoencoder, all tested on the same four faults. | 160&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/20-anomaly-detection/lesson.ipynb) |
| 21 | [Explaining a model: Shapley values, fairness and rules](stages/03-evaluating-a-model-properly/21-explainability-fairness/README.md) | A bank says no to Marco, and Marco asks why. You build Shapley values from scratch, find what would change the answer and check whether the model treats different groups alike. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/21-explainability-fairness/lesson.ipynb) |

**Project: [Audit of someone else's model](stages/03-evaluating-a-model-properly/README.md).** Pick a highly rated public notebook, check whether its results hold and publish the analysis respectfully.

### 4. Data, from the database to streaming

Where a model's data comes from: SQL, tables too large for a single computer and events in real time.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 22 | [SQL for machine learning](stages/04-data-from-the-database-to-streaming/22-sql-for-ml/README.md) | A company's data live in a database, not in a CSV file. You learn to join tables without inflating the numbers, to use window functions and to build a training table that does not cheat about time. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/22-sql-for-ml/lesson.ipynb) |
| 23 | [Big data: Spark and Databricks](stages/04-data-from-the-database-to-streaming/23-spark-databricks/README.md) | When the data no longer fit in one computer, the work is split among many. You build miniature partitions, a shuffle, lazy queries and a table with versions: the ideas behind Spark, Databricks and Delta Lake. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/23-spark-databricks/lesson.ipynb) |
| 24 | [Real-time data: Kafka and feature stores](stages/04-data-from-the-database-to-streaming/24-streaming-features/README.md) | A stolen card is used six times in half an hour, and last night's data do not know. You build an event log, counts over the last few minutes, the handling of late events and a feature store. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/24-streaming-features/lesson.ipynb) |

**Project: [The same features, yesterday and now](stages/04-data-from-the-database-to-streaming/README.md).** Take a public dataset of purchases: compute the features with SQL for training, then compute them again one event at a time, as if they arrived live.

### 5. Deep learning basics

Neural networks, attention and a method for finding out what is wrong when a model does not learn.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 25 | [Your first complete neural network](stages/05-deep-learning-basics/25-neural-network/README.md) | Put the whole module together: matrices, softmax, cross-entropy, backpropagation and mini-batches. With NumPy alone you build a network that separates three intertwined spirals. | 180&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/25-neural-network/lesson.ipynb) |
| 26 | [The training loop in PyTorch](stages/05-deep-learning-basics/26-pytorch-training-loop/README.md) | Five lines repeated thousands of times: that is how almost every neural network learns. You write them one by one, add validation and checkpoints, and learn to resume an interrupted training. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/26-pytorch-training-loop/lesson.ipynb) |
| 27 | [The network does not learn: how to find the problem](stages/05-deep-learning-basics/27-training-debugging/README.md) | Neural networks break silently: no error, just a mediocre model. You learn six checks to run always in the same order, and test them on five faulty networks. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/27-training-debugging/lesson.ipynb) |
| 28 | [Embeddings: representing meaning with vectors](stages/05-deep-learning-basics/28-embeddings/README.md) | How does a computer know that cat and dog are more alike than cat and truck? It finds out from texts, and you build the system that does it: first by counting words, then with a small network. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/28-embeddings/lesson.ipynb) |
| 29 | [Attention: how words influence each other](stages/05-deep-learning-basics/29-attention/README.md) | The mechanism at the heart of every LLM, built one step at a time: query, key, value, causal mask, multiple heads, position and KV cache. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/29-attention/lesson.ipynb) |

**Project: [The network that does not learn](stages/05-deep-learning-basics/README.md).** Train a network in PyTorch on small images, then break it on purpose in five different ways and build a guide to recognising each fault from its curves.

### 6. Language models and recommendations

Adapting an already trained model to your texts, getting by with few labels, measuring its answers and recommending the right thing to the right person.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 30 | [Fine-tuning a transformer with Hugging Face](stages/06-language-models-and-recommendations/30-finetuning-transformers/README.md) | You have 40 labelled messages and five categories. Starting from scratch a model gets 39 out of 100 right, starting from one that has already read thousands of texts it gets to 96. You build the whole path, then redo it with Hugging Face. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/30-finetuning-transformers/lesson.ipynb) |
| 31 | [Learning with few labelled data](stages/06-language-models-and-recommendations/31-few-labels/README.md) | 1,297 images in the archive and time to label 40. Ordinary training stops at 75%. With self-training, graphs, self-supervised learning and active learning, the same 40 labels get to 97.6%: almost like having them all. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/31-few-labels/lesson.ipynb) |
| 32 | [Fine-tuning with LoRA](stages/06-language-models-and-recommendations/32-lora-finetuning/README.md) | Teaching a new behaviour to an already trained model, changing less than 1% of its numbers. You build LoRA from scratch, compare it with full fine-tuning and understand when you do not need it. | 105&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/32-lora-finetuning/lesson.ipynb) |
| 33 | [Evals: testing an LLM application](stages/06-language-models-and-recommendations/33-llm-evals/README.md) | You changed the prompt: is it better or worse? You learn to turn real mistakes into automatic checks, to use an LLM as a judge without being fooled, and to decide whether to release a new version. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/33-llm-evals/lesson.ipynb) |
| 34 | [Recommender systems: choosing what to show](stages/06-language-models-and-recommendations/34-recommenders-ranking/README.md) | Six hundred films, ten places on the screen. You build a system that learns tastes from who watched what, works for films that have just come out and is not fooled by clicks. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/34-recommenders-ranking/lesson.ipynb) |

**Project: [Text classifiers head to head](stages/06-language-models-and-recommendations/README.md).** TF-IDF with logistic regression, embeddings plus a linear classifier, a fine-tuned transformer: who wins, and at what price?

### 7. Reinforcement learning

Learning by trying, without the right answer: from everyday repeated choices to agents with neural networks.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 35 | [Reinforcement learning: learning by trying](stages/07-reinforcement-learning/35-rl-basics/README.md) | Nobody tells you which move is right: you try, and find out how it went. Choose between five trattorias, teach a robot to reach its charging dock without falling down the stairs, and find out how many bunches of roses to buy each evening. | 170&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/07-reinforcement-learning/35-rl-basics/lesson.ipynb) |
| 36 | [Reinforcement learning with neural networks](stages/07-reinforcement-learning/36-deep-rl/README.md) | A broom balanced on a cart, and a neural network that learns not to let it fall. Build DQN, policy gradient and PPO, then teach the agent a person's tastes from 300 comparisons: the same idea used to refine LLMs. | 190&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/07-reinforcement-learning/36-deep-rl/lesson.ipynb) |

**Project: [An agent that runs the stockroom](stages/07-reinforcement-learning/README.md).** Choose a shop you know, simulate sales, deliveries and goods that expire, then train an agent that decides every evening what to order. It has to beat the rule the shop would use today.

### 8. From model to production

Reproducible pipelines, experiment tracking, a reliable API and automatic checks at every change.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 37 | [Training pipelines: from a notebook to a reliable process](stages/08-from-model-to-production/37-ml-pipelines/README.md) | A model has to be retrained every month, by someone who is not you. You turn the notebook into seven steps that check the data, stop when something is off and publish only better models. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/37-ml-pipelines/lesson.ipynb) |
| 38 | [Experiments: tracking them and comparing them well](stages/08-from-model-to-production/38-experiment-tracking/README.md) | After thirty tries nobody remembers which was the best, or why. You build a logbook, learn to search for settings methodically and to tell a real improvement from a stroke of luck. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/38-experiment-tracking/lesson.ipynb) |
| 39 | [Model serving: making a model available to an app](stages/08-from-model-to-production/39-model-serving/README.md) | A model saved in a file is of no use to anyone. You build a service that receives requests, rejects wrong ones, tries a new version without risk and goes back in a few seconds. | 145&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/39-model-serving/lesson.ipynb) |
| 40 | [Training-serving skew: when the model sees different data](stages/08-from-model-to-production/40-training-serving-skew/README.md) | In the notebook the model is great, in production it gets things wrong. The model is the same: the numbers it receives have changed. You learn where the differences come from and how to find them in a day. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/40-training-serving-skew/lesson.ipynb) |
| 41 | [Docker and CI/CD: releasing without breaking things](stages/08-from-model-to-production/41-docker-cicd/README.md) | An AI app changes every week: code, prompt, model. You learn to package it so that it works everywhere and to build a pipeline that stops worse versions by itself. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/41-docker-cicd/lesson.ipynb) |

**Project: [Complete prediction service](stages/08-from-model-to-production/README.md).** From data source to containerised API: one command to retrain, one to release, one to roll back.

### 9. The cloud

Running training and models on rented computers, with the right permissions and no surprises on the bill.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 42 | [Cloud basics: permissions, networks, secrets and costs](stages/09-the-cloud/42-cloud-basics/README.md) | Before putting anything online you must know who can touch it, who can reach it and what it costs when nobody uses it. You build miniature versions of the permission check, a firewall, expiring links and a bill with real prices. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/42-cloud-basics/lesson.ipynb) |
| 43 | [Deploying to the cloud: containers, Kubernetes and Terraform](stages/09-the-cloud/43-cloud-deploy/README.md) | Where to run an AI app, how many copies you need and who puts them back up when they fall. You write miniature versions of Kubernetes' loop, an autoscaler and Terraform's plan, then see the real ones. | 130&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/43-cloud-deploy/lesson.ipynb) |
| 44 | [ML platforms in the cloud: SageMaker, Azure ML and the model registry](stages/09-the-cloud/44-ml-platforms-cloud/README.md) | A GPU notebook left running costs 1,285 dollars a month. You rebuild on a small scale the four pieces of every platform, from the training job to the endpoint, and learn to choose the one that costs least. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/44-ml-platforms-cloud/lesson.ipynb) |

**Project: [Your service, on the cloud](stages/09-the-cloud/README.md).** Take the service of the previous module to the cloud: training on request, model registry and API, with a spending cap decided before starting.

### 10. Monitoring and improving

How to prove the model is useful, notice when it gets worse, make it grow and design a whole system.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 45 | [A/B tests: does the new model really help?](stages/10-monitoring-and-improving/45-ab-testing/README.md) | A more accurate model can earn less. The only way to know is to try it on half of the users. You learn to do it well: how many people you need, how long to wait and how not to fool yourself. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/45-ab-testing/lesson.ipynb) |
| 46 | [Drift: noticing that the world has changed](stages/10-monitoring-and-improving/46-drift-monitoring/README.md) | A model does not break: it gets old. Customers change, prices rise, fraudsters learn. You build a system that notices in time, without waking you up every night for nothing. | 140&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/46-drift-monitoring/lesson.ipynb) |
| 47 | [CI/CD for machine learning: releasing without fear](stages/10-monitoring-and-improving/47-ci-cd-ml/README.md) | A model can have a better metric and behave worse. You build the automatic checks that find it out before the customers do: tests on the code, on behaviour, on groups and on the exact version. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/47-ci-cd-ml/lesson.ipynb) |
| 48 | [MLOps: keeping a model alive for years](stages/10-monitoring-and-improving/48-mlops/README.md) | Putting a model online is the beginning. You build the complete cycle in miniature: versions of data and models, rules for retraining, promotion, rollback and the way back from an answer to the data. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/48-mlops/lesson.ipynb) |
| 49 | [Quantization: smaller models](stages/10-monitoring-and-improving/49-quantization/README.md) | A model that takes 16 GB can fit in 4, almost without losing quality. You see how millions of weights are rounded, why a single number can ruin everything and how to remedy it. | 95&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/49-quantization/lesson.ipynb) |
| 50 | [Distributed training: when one GPU is not enough](stages/10-monitoring-and-improving/50-distributed-training/README.md) | The model does not fit in memory, or training takes a month. You find out where the gigabytes go, how work is split among several GPUs and why twice the cards do not make you twice as fast. | 135&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/50-distributed-training/lesson.ipynb) |
| 51 | [Designing an ML system from start to finish](stages/10-monitoring-and-improving/51-ml-system-design/README.md) | "We want to stop fraud with AI." Where do you start? A method in eight steps, with the sums to do at each one, applied to two complete cases. It is also the question they ask in interviews. | 150&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/51-ml-system-design/lesson.ipynb) |

**Project: [Final project: six months in a week](stages/10-monitoring-and-improving/README.md).** Simulate six months of traffic on your service, with drift and faults hidden by someone else, and run it as if it were real.

## The other paths

- **[AI Engineer from scratch](https://github.com/ggbifulco/ai-engineer-from-scratch)**: From the first vector to an AI product online
- **[Computer Vision Engineer from scratch](https://github.com/ggbifulco/computer-vision-engineer-from-scratch)**: From pixels to a camera that understands what it sees

Some lessons are shared between paths: if you have already done one, skip it.

## Contributing

Found a mistake or an unclear sentence? [Open an issue](https://github.com/ggbifulco/ml-engineer-from-scratch/issues/new/choose) or read [CONTRIBUTING](CONTRIBUTING.md). If the course is useful to you, a star helps other people find it.

## Author and credits

Written by **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

The build-first approach is inspired by [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) by Rohit Ghumare (MIT). The lessons, code and exercises here were written anew.

## Licence

Code: [MIT](LICENSE). Texts and images: [CC BY 4.0](LICENSE-CONTENT.md).
