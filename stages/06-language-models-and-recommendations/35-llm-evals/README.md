[ML Engineer from scratch](../../../README.md) / [Language models and recommendations](../README.md)

# Evals: testing an LLM application

You changed the prompt: is it better or worse? You learn to turn real mistakes into automatic checks, to use an LLM as a judge without being fooled, and to decide whether to release a new version.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 100 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/35-llm-evals/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/llm-evals)

## Why you need it

Your assistant for a shop works. A customer complains: the answer was too long. You add "answer briefly" to the prompt, try three questions and they are fine. You release. A week later you find out that, to be brief, the assistant has stopped quoting the policy its answer comes from, and sometimes makes it up.

With traditional software this is avoided with **tests**: a certain input corresponds to a certain output, and if something changes the test fails. With an LLM it is harder, for three reasons:

- the same question has a thousand acceptable answers;
- the same question, repeated, can give different answers;
- "a good answer" is a judgement, not an equality.

Tests for a system like this are called **evals** (from *evaluation*). They do not say "pass" or "fail" in absolute terms, but **how often** the system does well what matters. Without them every change is a bet, and work grinds to a halt: nobody dares touch the prompt any more.

In this lesson you will see:

- how to find out **what** to measure, starting from real mistakes;
- which checks can be written in code;
- how to use an LLM as a judge, and how to judge the judge;
- how to compare two versions without being fooled by chance;
- how to decide, automatically, whether a change can go out.

You need the lesson on statistics.

## How it works

### Before measuring, read

The temptation is to start from metrics: "let us measure helpfulness, coherence, tone". They are vague words, and they almost never match your application's problems.

Do this instead. Take 50 real conversations. Read them one by one and, when something is wrong, write a note in your own words. Then group similar notes and count them. This is what usually happens:

![Start from the most frequent problems](figures/pareto.en.svg)

*On the right, the share of problems covered up to that point. A few causes explain almost everything.*

Now you know what to measure: the first two rows. And often you also discover that one of them can be fixed in five minutes, with no need for any eval.

This phase is boring and cannot be delegated. It is also the one that makes the biggest difference.

### The simplest tool that is enough

![The simplest tool that can do the job](figures/ladder.en.svg)

*You go up a level only when the one below is not enough.*

- **Code** checks everything that is objective: is there a source? is the JSON valid? does the sum add up? is it under 60 words? It is instant and consistent: it always gives the same result.
- An **LLM judge** is for meaning: does the answer say something the policy does not say?
- **People** are for the doubtful cases and, above all, for checking the judge.

### A judge that is good for something

An LLM can judge well, if the question is asked well. Four rules:

| Instead of… | Better |
|---|---|
| "How good is it from 1 to 10?" | "Does it contain a statement the policy does not make? pass / fail" |
| three criteria in one question | one judge for each criterion |
| only the verdict | first the reason, then the verdict |
| "evaluate the quality" | two examples of a wrong answer, with the explanation |

Marks from 1 to 10 look more precise, but nobody can say what the difference is between a 7 and an 8, not even the model. A yes or no forces a decision. And the reason must be asked for **first**, because an LLM writes one word after another: if the verdict comes first, the explanation only serves to justify it.

### A prompt for the judge, improved three times

The problem to find is "wrong policy". First version:

> Rate the quality of this answer from 1 to 10.

It almost always returns 7 or 8. You do not know what it looked at. Second version, with a precise question:

> Is the answer correct with respect to the policy? Reply pass or fail.

Better, but it also fails "I don't know, I will ask a colleague", which is perfectly fine for us. You must say **what counts as an error**:

> Fail only if the answer states something the policy does not say or that contradicts it. Admitting not to know is a pass. A rude tone is a pass: another judge checks it.

Borderline cases remain, and those are explained with an example:

> Policy: "returns within 30 days". Answer: "You can return it within a month". Pass, because the meaning is the same.
> Answer: "You can return it within 30 days and shipping is free". Fail: the policy does not mention shipping.

Where do the examples come from? From the cases where judge and person disagreed. Every disagreement is a rule you had in mind and had not written yet.

### Judging the judge

Before trusting it, have a person and the judge evaluate the same 100 cases, and compare. The most immediate measure is agreement: in how many cases they said the same thing. But look at these two judges:

![Same agreement, opposite usefulness](figures/judges.en.svg)

*Each dot is an answer. The ten at the bottom are the ones that are really wrong.*

The lazy one approves everything. Since 90 answers out of 100 are good, it agrees with the person in 90% of cases, and is of no use at all.

**Cohen's kappa** corrects this deception. It removes from the agreement the part you would get anyway **by chance**:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

- $p_o$ is the observed agreement: 0.90;
- $p_e$ is the agreement expected from two people answering at random, with the same proportions of yes and no;
- the result is 1 if agreement is perfect, 0 if it is no better than chance.

For the lazy judge $p_e$ is 0.90, so $\kappa = 0$. For the careful one: the person says yes 90 times and the judge 86, so $p_e = 0.90 \cdot 0.86 + 0.10 \cdot 0.14 = 0.788$, and $\kappa = (0.90 - 0.788) / (1 - 0.788) = 0.53$. As a rule of thumb, above 0.6 you start to trust it.

### The vices of judges

Even a good LLM judge has preferences that have nothing to do with quality. The most studied:

- **position**: between two answers, it prefers the one it reads first (or, for some models, last);
- **length**: a longer answer looks more complete;
- **kinship**: it tends to reward the style of its own model.

![Two equal answers: the judge prefers the one it reads first](figures/order.en.svg)

*Simulation with two answers of equal quality. Asking in both orders, the vice turns into a tie.*

### Comparing two versions

Old and new prompt, on the **same** 100 cases. Almost all cases give the same outcome before and after, and say nothing. Only those that changed count:

![Only the cases that changed count](figures/paired.en.svg)

*"By chance" is the probability of seeing a similar imbalance even if the two versions were equal.*

If the two versions were equivalent, every change would be like tossing a coin: half for better, half for worse. A 7 to 3 with coins happens often. A 14 to 2 almost never. It is the **sign test**, one of the simplest in statistics.

## Build it

### Step 1: checks in code

Five answers from the assistant, three rules. Each check is a function that says true or false.

```python
answers = [
    "You can return it within 30 days. [policy.md]",
    "You can return it within 30 days.",
    "Returns are free, and I promise a refund by tomorrow. [policy.md]",
    "I don't know: the policy does not mention gift cards. [policy.md]",
    "Well, it depends on many things... " * 12 + "[policy.md]",
]
CHECKS = {
    "cites a source":  lambda a: "[" in a and a.rstrip().endswith("]"),
    "under 60 words":  lambda a: len(a.split()) <= 60,
    "makes no promises": lambda a: "promise" not in a.lower(),
}
for a in answers:
    failed = [name for name, check in CHECKS.items() if not check(a)]
    print(f"{a[:46]:46s} -> {'ok' if not failed else 'FAILS: ' + ', '.join(failed)}")
```
```text
You can return it within 30 days. [policy.md]  -> ok
You can return it within 30 days.              -> FAILS: cites a source
Returns are free, and I promise a refund by to -> FAILS: makes no promises
I don't know: the policy does not mention gift -> ok
Well, it depends on many things... Well, it de -> FAILS: under 60 words
```

Three mistakes found in an instant, without calling any model. The check on promises looks for one word, so it is crude: "I guarantee" would get past it. It is fine as a first net, and every time you discover a new case you add it.

### Step 2: counting the problems

The notes written while reading 40 conversations. `Counter` counts how many times each note appears, `most_common` sorts them.

```python
from collections import Counter

# what a person wrote while reading 40 real conversations (empty = nothing wrong)
notes = ["wrong policy"] * 7 + ["did not ask for the order number"] * 5 + ["too long"] * 3 \
      + ["cold tone"] * 1 + [""] * 24

problems = Counter(n for n in notes if n)
total = sum(problems.values())
running = 0
for name, n in problems.most_common():
    running += n
    print(f"{name:34s} {n:2d}  so far {running / total:4.0%} of the problems")
```
```text
wrong policy                        7  so far  44% of the problems
did not ask for the order number    5  so far  75% of the problems
too long                            3  so far  94% of the problems
cold tone                           1  so far 100% of the problems
```

The first two problems are 75% of the total. "Did not ask for the order number" can be checked in code. "Wrong policy" is about meaning: it needs a judge.

### Step 3: the judge's prompt, and reading the verdict

A single question, the reason first, only two outcomes. `read_verdict` reads the reply with suspicion.

```python
import json

JUDGE = """You check the answers of a shop assistant. Judge ONE thing only:
does the answer state something that the policy does not say?
Policy: {policy}
Question: {question}
Answer: {answer}
First explain in one sentence, then give the verdict.
Reply with JSON: {{"reason": "...", "verdict": "pass" or "fail"}}"""

def read_verdict(reply):
    """'pass', 'fail', or 'unclear': an unreadable reply must never count as a success."""
    try: verdict = json.loads(reply)["verdict"]
    except (ValueError, KeyError, TypeError): return "unclear"
    return verdict if verdict in ("pass", "fail") else "unclear"

for reply in ('{"reason": "The policy says 30 days.", "verdict": "pass"}',
              '{"reason": "Free shipping is not in the policy.", "verdict": "fail"}',
              'I think it is mostly fine!',
              '{"reason": "Good.", "verdict": "8/10"}'):
    print(f"{read_verdict(reply):8s} <- {reply}")
```
```text
pass     <- {"reason": "The policy says 30 days.", "verdict": "pass"}
fail     <- {"reason": "Free shipping is not in the policy.", "verdict": "fail"}
unclear  <- I think it is mostly fine!
unclear  <- {"reason": "Good.", "verdict": "8/10"}
```

The last two replies cannot be interpreted, and become `unclear`. Count them separately and look at them: if they are more than 2 or 3%, the judge's prompt needs fixing. If you counted them as passes, the day the judge stops working you would have 100%.

### Step 4: can the judge be trusted?

1 means "good", 0 means "wrong". The lazy judge approves everything; the careful one is still mistaken ten times, but in a different way.

```python
def agreement(human, judge): return sum(h == j for h, j in zip(human, judge)) / len(human)

def kappa(human, judge):
    n, seen = len(human), agreement(human, judge)
    by_chance = sum((human.count(c) / n) * (judge.count(c) / n) for c in (0, 1))
    return (seen - by_chance) / (1 - by_chance)

human = [1] * 90 + [0] * 10                      # 10 bad answers out of 100
lazy  = [1] * 100                                # approves everything
sharp = [1] * 83 + [0] * 7 + [0] * 7 + [1] * 3   # 7 false alarms, but catches 7 bad ones of 10

for name, judge in {"lazy": lazy, "sharp": sharp}.items():
    caught = sum(h == 0 and j == 0 for h, j in zip(human, judge))
    print(f"{name:5s} agreement {agreement(human, judge):.0%}   kappa {kappa(human, judge):.2f}"
          f"   bad answers caught {caught} of 10")
```
```text
lazy  agreement 90%   kappa 0.00   bad answers caught 0 of 10
sharp agreement 90%   kappa 0.53   bad answers caught 7 of 10
```

Same agreement, but one finds 7 wrong answers out of 10 and the other none. Besides kappa always look at the last column, because it is the reason the judge exists. Three missed out of ten are still a lot: you read those three cases, add an example to the prompt and measure again.

### Step 5: the position vice

`biased_judge` recognises quality, but gives 0.3 points as a gift to the answer it reads first. We try with two equal answers, then with one that is clearly better.

```python
import random
rng = random.Random(0)

def biased_judge(quality_first, quality_second):
    """Sees which answer is better, but gives a bonus to the one it reads first."""
    return "first" if quality_first + 0.3 + rng.gauss(0, 0.2) > quality_second else "second"

def once(a, b): return "a" if biased_judge(a, b) == "first" else "b"
def both_orders(a, b):
    straight = once(a, b)
    swapped = "b" if biased_judge(b, a) == "first" else "a"
    return straight if straight == swapped else "tie"

for title, a, b in (("two equal answers", 0.5, 0.5), ("b clearly better", 0.2, 0.9)):
    for judge in (once, both_orders):
        votes = Counter(judge(a, b) for _ in range(1000))
        shares = "  ".join(f"{v} {votes[v] / 10:5.1f}%" for v in ("a", "b", "tie"))
        print(f"{title:18s} {judge.__name__:12s} {shares}")
```
```text
two equal answers  once         a  94.8%  b   5.2%  tie   0.0%
two equal answers  both_orders  a   6.3%  b   6.9%  tie  86.8%
b clearly better   once         a   2.4%  b  97.6%  tie   0.0%
b clearly better   both_orders  a   0.0%  b  97.5%  tie   2.5%
```

With equal answers, the first almost always wins: a striking result, and a false one. With both orders it becomes a tie in 87% of cases, which is the right answer. And when one is really better, it still wins: correcting the vice does not hide the true differences. The price is twice as many calls.

### Step 6: has it improved or not?

Two new versions, both scoring higher than the old one. `comb(n, k)` counts in how many ways you can get `k` heads in `n` tosses.

```python
from math import comb

def sign_test(old, new):
    """Same cases, two versions. Only the cases that changed carry information."""
    better = sum(n > o for o, n in zip(old, new))
    worse = sum(n < o for o, n in zip(old, new))
    n = better + worse
    p = min(1, 2 * sum(comb(n, k) for k in range(max(better, worse), n + 1)) / 2 ** n) if n else 1
    return better, worse, p

old   = [1] * 70 + [0] * 30
new_a = [1] * 67 + [0] * 3 + [1] * 7 + [0] * 23
new_b = [1] * 68 + [0] * 2 + [1] * 14 + [0] * 16
for name, new in (("version A", new_a), ("version B", new_b)):
    better, worse, p = sign_test(old, new)
    print(f"{name}: {sum(old)} -> {sum(new)} correct.  better {better:2d}, worse {worse}, "
          f"probability by chance {p:.3f}")
```
```text
version A: 70 -> 74 correct.  better  7, worse 3, probability by chance 0.344
version B: 70 -> 82 correct.  better 14, worse 2, probability by chance 0.004
```

Version A gains 4 points, but with a 34% probability of seeing as many by chance. It does not mean it is equal to the old one: it means 100 cases are not enough to know. B is an almost certain improvement.

Beware of a trap: if you try twenty versions and keep the best, one in twenty "wins" at 5% by pure chance. Once you have chosen, check again on cases you have never used.

### Step 7: the gate

Let us put everything into a function that says whether the change can go out. Some cases are **critical**: they must always pass, whatever the average.

```python
def gate(old, new, must_pass=()):
    """old, new: {case: 1 or 0}. Returns the reasons to stop the release."""
    reasons = [f"critical case fails: {c}" for c in must_pass if not new[c]]
    better, worse, p = sign_test(list(old.values()), [new[c] for c in old])
    if worse > better and p < 0.05: reasons.append(f"worse on {worse} cases, better on {better}")
    return reasons

cases = [f"case-{i}" for i in range(100)]
live = dict(zip(cases, old))
candidate = dict(zip(cases, new_b))
print("candidate, no critical cases :", gate(live, candidate) or "release")
print("candidate, case-69 critical  :", gate(live, candidate, must_pass=["case-69"]) or "release")
broken = {c: int(v and i % 5 > 0) for i, (c, v) in enumerate(live.items())}
print("a broken version             :", gate(live, broken) or "release")
```
```text
candidate, no critical cases : release
candidate, case-69 critical  : ['critical case fails: case-69']
a broken version             : ['worse on 14 cases, better on 0']
```

Look at the second line. The version is better by 12 points, but fails a critical case, for example a question about a medicine or a refund. It does not go out. The average is a summary, and summaries hide things.

Run it: `python learn.py run 35`.

## In production

### Three collections of cases

| Collection | How many | When it is used |
|---|---|---|
| quick | 30-50 | at every change, automatically |
| complete | 200-1,000 | before every release |
| live | a sample of each day | always, on real traffic |

Where do the cases come from? The best are real conversations that went wrong, cleaned of personal data. Every report from a user becomes a case, so the same mistake does not come back twice. Fill in with invented cases for rare situations and abuse.

### A real judge

Here is the call, with a reply in a controlled form:

```python
import anthropic
from typing import Literal
from pydantic import BaseModel

class Verdict(BaseModel):
    reason: str                       # first the reason...
    verdict: Literal["pass", "fail"]  # ...then the decision

client = anthropic.Anthropic()
reply = client.messages.parse(
    model="claude-opus-5-6", max_tokens=2000, output_format=Verdict,
    messages=[{"role": "user", "content": JUDGE_PROMPT.format(policy=policy, question=q, answer=a)}],
)
if reply.stop_reason == "end_turn": print(reply.parsed_output.verdict)
```

For the judge it is best to use a model at least as capable as the one you are evaluating. Pin its version: if the judge changes, today's scores can no longer be compared with yesterday's.

### What it costs

With 300 cases, three criteria and comparison in both orders you quickly reach thousands of calls. Three measures: code checks first, and the judge only on those that pass them. *Batch* processing, which many providers discount. And a smaller judge, if its kappa stays good.

### What about agents?

An agent is an LLM that, besides writing, can act by calling functions. Here you evaluate the **result in the world**: was the order really cancelled? You look at the database, not at the sentence "I have cancelled the order". The path is checked separately, and only for what is forbidden.

### What about public leaderboards?

*Benchmarks* compare models on generic tasks. They are useful for deciding which ones to **try**. For choosing which to use, your 200 cases are what counts.

## Where it breaks

**Everything at 100%.** A collection that always passes no longer teaches anything. Add difficult cases, taken from the latest mistakes.

**Fitting the prompt to the cases.** If you keep editing until those 50 cases pass, you have learned those 50 cases. Keep aside a collection you look at only before a release.

**The judge rewards length.** Check: are the passed answers longer than the failed ones? If so, write it in the judge's prompt and measure again.

**Prompt and judge changed together.** The score goes up, and you do not know who deserves the credit. Change one thing at a time.

**A single trial per case.** The same prompt can answer well today and badly in a minute. For critical cases repeat five times, and demand five out of five.

**Only the average.** 92% overall may mean 98% in English and 60% in Italian. Always split by language, type of question, type of customer.

**Evals nobody looks at.** If they run only when somebody remembers, they stop nothing. Put them in the automatic path every change has to go through.

## Key terms

| Term | What it means |
|---|---|
| **Eval** | A test measuring how often the system does a certain thing well. |
| **Error analysis** | Reading real answers, noting the problems and counting them. |
| **LLM judge** | A model that is asked to evaluate the answers of another. |
| **Agreement** | In how many cases two evaluators say the same thing. |
| **Cohen's kappa** | Agreement, minus the part due to chance. |
| **Position bias** | Preferring an answer because of where it is. |
| **Paired comparison** | Two versions evaluated on the same cases. |
| **Sign test** | How likely it is that the imbalance is chance. |
| **Regression** | Something that used to work and no longer does. |

## Exercise: A judge without a favourite side

Three functions for comparing two versions of an application without being fooled.

**`verdict`** asks the judge twice, with the answers in reversed order. An answer wins only if the two verdicts agree; otherwise it is a tie. *Careful: in the second question, "first" means answer `b`.*

**`wilson`** computes the interval of uncertainty of a percentage. With 12 wins out of 20 (60%) the true value can lie between 39% and 78%: it proves nothing. The formula is in the function's description; with zero cases return `(0, 1)`, that is "I don't know".

**`compare`** puts the two together: it counts wins and ties, then computes the interval on the wins only. A version is better only if 0.5 stays **outside** the interval.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 35
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Easy.** Add a check in code: the answer must not contain phone numbers. Try it with an answer that breaks the rule. *Hint: `re.search` with a run of at least 8 digits.*
2. **Easy.** How many improvements are needed, with 3 worsenings, for the probability to fall below 5%? *Hint: call `sign_test` with lists built on purpose, inside a loop.*
3. **Medium.** Add a length vice to `biased_judge` and write a test that uncovers it. *Hint: have it compare two answers of equal quality but different length. Is swapping the order enough in this case?*
4. **Hard.** Take an LLM application of your own. Read 50 answers, count the problems, write two checks in code and a judge for the most frequent problem. Then evaluate 60 cases by hand and compute kappa. *Hint: among the 60 cases include at least 15 wrong ones, otherwise kappa will be unstable.*

**Done when** the judge exceeds a kappa of 0.6 and the evals run by themselves at every change of the prompt.

## Check your understanding

**1. Where do you start when choosing what to measure?**

- **A.** From a list of metrics found online
- **B.** From reading real answers and noting what is wrong
- **C.** From the most expensive model

<details>
<summary>Answer</summary>

**B.** You find your application's mistakes only by reading. Generic metrics measure somebody else's problems.

</details>

**2. 90% of the answers are good. A judge that always approves everything: how much does it agree with people?**

- **A.** 0%
- **B.** 50%
- **C.** 90%

<details>
<summary>Answer</summary>

**C.** That is why agreement alone is misleading. That judge's kappa is zero.

</details>

**3. You ask an LLM to compare two answers. Why is it worth asking twice, swapping the order?**

- **A.** To get a longer verdict
- **B.** Because it tends to prefer the one it reads in a certain position
- **C.** To save tokens

<details>
<summary>Answer</summary>

**B.** If swapping the order changes the winner, the verdict was about position, not quality.

</details>

**4. On the same 100 cases the new version fixes 7 and breaks 3. What do you conclude?**

- **A.** It is better
- **B.** It is worse
- **C.** It could be chance: more examples are needed

<details>
<summary>Answer</summary>

**C.** With 10 changes, a 7 to 3 split happens by chance about one time in three.

</details>

**5. The LLM judge replies with a text you cannot parse. How do you count it?**

- **A.** As a pass
- **B.** Separately, as "unclear"
- **C.** You ignore it silently

<details>
<summary>Answer</summary>

**B.** If you count it as a pass, a broken judge would give you a perfect score.

</details>

## Go deeper

- [Hamel Husain: Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)

---

[← 34. Fine-tuning with LoRA](../34-lora-finetuning/README.md) &nbsp;·&nbsp; [36. Recommender systems: choosing what to show →](../36-recommenders-ranking/README.md)
