[ML Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Final project: a fraud system to rescue

English · [Italiano](README.it.md) &nbsp;|&nbsp; About 24 hours

A credit card company blocks suspicious payments with a model. Whoever built it promised great results, then moved to another team. Since the system went online:

- the model is less good than the training said, and nobody knows why;
- thousands of euros are still lost to fraud, but the dashboard says "accuracy 96%";
- in summer customers started travelling, and the monitoring never rang;
- one Friday a model trained on damaged data was published, and nobody knew how to go back to the one before;
- the more payments arrive, the slower the service is.

| File | What it holds |
|---|---|
| `system/features.py` | The features, computed twice: for the training and for the service |
| `system/train.py` | Training, threshold, promised quality |
| `system/service.py` | The decision on a payment |
| `system/monitor.py` | The alarm when the data changes |
| `system/release.py` | How a new model is published |
| `system/world.py` | Eleven months of simulated payments. **Not to be touched** |
| `check.py` | Replays the payments in the right order and measures the promises. It takes less than a minute |

A detail that matters: a fraud becomes known **5 to 30 days later**, when the customer calls. It is the field `known_day`.

## Start from the measurements

```bash
cd stages/11-towards-a-senior-role/project
python check.py
```

Each line is a promise made to those who use the system: what was measured, and what was promised. Many say FAIL. At the end none must.

The times depend on your computer. If it is much slower than an ordinary laptop, you can relax the ones in seconds, writing why in your document. The others stay as they are.

## What to do

1. **Read, then guess.** Before running anything, write down which faults you see in the code and what each one should cause. You will find out how good your eye is.
2. **Measure.** Link each FAIL to a cause. If you cannot, add a measurement of your own: `check.py` only sees what comes out.
3. **One fault at a time.** For each one: the measure before, the smallest correction, the measure after, a commit. Changing everything together you would not learn what was needed.
4. **Add a test for each fault**, so that it does not come back.
5. **Write the document**, starting from [DESIGN.md](DESIGN.md). Two pages, no more.
6. **Defend it.** Give it to someone in the field and have them ask you the questions below. If you have nobody, record yourself answering out loud.

## The questions they will ask you

- The person in charge of the product wants to stop 99% of the frauds. How much does it cost, and who pays?
- How do you prove that no feature uses information that arrived later? Would it also hold for a feature someone else adds in six months?
- The alarm rings on a Saturday night. What must whoever answers do, in the first fifteen minutes?
- A new model costs less on average, but blocks travelling customers much more. Do you publish it?

## When you are done

[FAULTS.md](FAULTS.md) lists the faults one by one, and `solution/` holds a repaired version, to be tried with `python check.py --solution`. It is one solution, not the only one: if yours is different and keeps the promises, explain why it is better.

**Done when:**

- [ ] Every promise in check.py is kept, three times in a row
- [ ] For each fault you wrote how you found it, the measure before and the measure after
- [ ] A two-page document explains the choices, the rejected alternatives and when they will no longer be enough
- [ ] You defended the document in front of someone in the field, and noted what they made you change
