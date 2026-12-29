[ML Engineer from scratch](../../README.md)

# Stage 6: Language models and recommendations

*Level: Professional.* Adapting an already trained model to your texts, getting by with few labels, measuring its answers and recommending the right thing to the right person.

English · [Italiano](README.it.md)

## Lessons

- **32. [Fine-tuning a transformer with Hugging Face](32-finetuning-transformers/README.md)** (145 min): You have 40 labelled messages and five categories. Starting from scratch a model gets 39 out of 100 right, starting from one that has already read thousands of texts it gets to 96. You build the whole path, then redo it with Hugging Face.
- **33. [Learning with few labelled data](33-few-labels/README.md)** (170 min): 1,297 images in the archive and time to label 40. Ordinary training stops at 75%. With self-training, graphs, self-supervised learning and active learning, the same 40 labels get to 97.6%: almost like having them all.
- **34. [Fine-tuning with LoRA](34-lora-finetuning/README.md)** (105 min): Teaching a new behaviour to an already trained model, changing less than 1% of its numbers. You build LoRA from scratch, compare it with full fine-tuning and understand when you do not need it.
- **35. [Evals: testing an LLM application](35-llm-evals/README.md)** (100 min): You changed the prompt: is it better or worse? You learn to turn real mistakes into automatic checks, to use an LLM as a judge without being fooled, and to decide whether to release a new version.
- **36. [Recommender systems: choosing what to show](36-recommenders-ranking/README.md)** (145 min): Six hundred films, ten places on the screen. You build a system that learns tastes from who watched what, works for films that have just come out and is not fooled by clicks.

## Project: Text classifiers head to head

TF-IDF with logistic regression, embeddings plus a linear classifier, a fine-tuned transformer: who wins, and at what price?

About 14 hours. **Done when:**

- [ ] Same splits and several seeds for all
- [ ] Latency and cost beside quality
- [ ] A recommendation that cites the numbers
