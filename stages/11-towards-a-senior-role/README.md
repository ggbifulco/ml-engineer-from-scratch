[ML Engineer from scratch](../../README.md)

# Stage 11: Towards a senior role

*Level: Senior.* Preparing for senior roles: reading a paper critically, understanding how large models are trained, keeping a service promise, designing a whole system and getting a decision accepted.

English · [Italiano](README.it.md)

## Lessons

- **53. [Reading a paper and redoing its experiment](53-reading-papers/README.md)** (160 min): Every week a method comes out that beats all the others. You learn to understand in five minutes whether you need it, to redo its experiment with ten seeds, to take it apart piece by piece and to find out how much is left in a fair comparison.
- **54. [Distributed training: when one GPU is not enough](54-distributed-training/README.md)** (135 min): The model does not fit in memory, or training takes a month. You find out where the gigabytes go, how work is split among several GPUs and why twice the cards do not make you twice as fast.
- **55. [Training a large model: budget, data, failures](55-large-model-training/README.md)** (170 min): A training run that lasts weeks can only be tried once. You learn to predict its result with small runs, to clean the data of duplicates, to save at the right moment and to restart exactly where you were.
- **56. [Profiling: where time and memory go, on CPU and GPU](56-profiling-performance/README.md)** (160 min): Before optimising you measure. You build a profiler, find out why the same sum can be ten times slower, what really holds a GPU back and how to measure without being fooled.
- **57. [Reliability: measurable promises, load and incidents](57-reliability-slo/README.md)** (170 min): A service that works is not enough: it has to keep working. You set a target, build alarms that ring only when needed, find the point where the system collapses and learn from a fault.
- **58. [Designing an ML system from start to finish](58-ml-system-design/README.md)** (150 min): "We want to stop fraud with AI." Where do you start? A method in eight steps, with the sums to do at each one, applied to two complete cases. It is also the question they ask in interviews.
- **59. [Leading a technical project: deciding, writing, helping others grow](59-technical-leadership/README.md)** (150 min): The part of senior work that is not code. You estimate honestly, choose between building and buying with numbers, write a design doc, give useful code reviews and find where the team depends on a single person.

## Project: Final project: a fraud system to rescue

You inherit a fraud system that is already online. The training promises more than the model delivers, the alarm never rings and a wrong model can go online on a Friday evening. There are twelve faults: find them with measurements, repair them and defend your choices.

About 24 hours. **Done when:**

- [ ] Every promise in check.py is kept, three times in a row
- [ ] For each fault you wrote how you found it, the measure before and the measure after
- [ ] A two-page document explains the choices, the rejected alternatives and when they will no longer be enough
- [ ] You defended the document in front of someone in the field, and noted what they made you change

**[Open the project](project/README.md)**
