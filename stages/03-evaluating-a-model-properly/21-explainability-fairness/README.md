[ML Engineer from scratch](../../../README.md) / [Evaluating a model properly](../README.md)

# Explaining a model: Shapley values, fairness and rules

A bank says no to Marco, and Marco asks why. You build Shapley values from scratch, find what would change the answer and check whether the model treats different groups alike.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/21-explainability-fairness/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/explainability-fairness)

## Why you need it

Marco asks for a loan. The bank's model estimates a 60% probability of repayment, the threshold is 75% and the answer is no. Marco asks: "Why?"

"The model says so" is not an acceptable answer, and not only out of politeness. Without knowing why:

- **Marco** does not know what to change to get a yes;
- **the people at the bank** cannot notice an obvious mistake;
- **you** do not know whether the model has learned something sensible or a wrong shortcut;
- **the law**, for credit and other important decisions, asks that explanations can be given.

With a logistic regression it was enough to look at the weights. Gradient boosting is made of dozens of trees, and nobody can read them all. You need tools that explain the model from the outside, by watching how it answers.

In this lesson you build three: one for the whole model, one for the single case, one to say what would change the decision. Then you use the same model for a more uncomfortable question: does it treat everybody alike?

## How it works

### Two different questions

"What matters to the model?" is a **global** question: it is about all customers. "Why no to Marco?" is a **local** question: it is about one. A feature can matter a lot in general and not at all for Marco, so different tools are needed.

For the global question you already know **permutation importance**: you shuffle a column and see how much worse the model gets. It says *how much* a column matters, but not *in which direction*.

### Changing a column and watching

Take 300 real customers. Pretend that all of them have zero late payments and ask the model for its predictions. Then pretend they have one, two, three.

![Partial dependence of late payments](figures/dependence.en.svg)

*Each grey line is a person for whom only that column changes.*

The average of the lines is called **partial dependence**:

$$
\text{PD}(v) = \frac{1}{n}\sum_{i=1}^{n} f(\text{person}_i \text{ with the column} = v)
$$

$f$ is the model, $n$ the number of people and $v$ the value we impose. The single lines are called **ICE**, *Individual Conditional Expectation*. Always look at them: if one half goes up and the other goes down, the average is flat and the column seems not to matter.

### Sharing the credit

For Marco you need something else. The typical customer has a prediction of 0.75, Marco of 0.60. How much of the difference comes from income, how much from late payments?

An identical problem: a shop takes 50 by itself. With Ada it takes 80, with Bruno 60, with both 110. How much credit goes to each?

It depends on who arrives first, because together they bring in more than the sum. So try **all the orders of arrival** and take the average.

![Two orders of arrival](figures/orders.en.svg)

*Ada adds 30 when arriving first and 50 when arriving second. On average 40.*

Check: $50 + 40 + 20 = 110$. Credit shared like this always adds up to the total. Lloyd Shapley proved it in 1953, and these numbers are called **Shapley values**.

### From the shop to the model

Instead of people there are features, instead of takings the prediction. One problem remains: what does it mean that income "has not arrived yet"? The model wants it anyway.

The solution is to use the values of 100 customers taken at random, the **background**, and average the predictions:

$$
v(S) = \text{average of } f(\text{Marco's features in } S,\ \text{the others from the background})
$$

$S$ is the set of features that have already arrived. With $S$ empty you get the average prediction, with all of them you get Marco's. The Shapley value of feature $j$ is the average of what it adds on arriving:

$$
\phi_j = \sum_{S \not\ni j} \frac{|S|!\,(n-|S|-1)!}{n!}\,\bigl(v(S \cup \{j\}) - v(S)\bigr)
$$

Do not be scared. The bracket is "how much the prediction changes when $j$ is added". The fraction is the share of orders in which exactly the features of $S$ arrived before $j$. $|S|$ is how many they are, $n$ how many there are in all, and the exclamation mark is the **factorial**: $3! = 3 \cdot 2 \cdot 1 = 6$.

### "How far am I from a yes?"

Shapley values tell Marco what weighed in, but Marco wants to know what to do. For this there is the **counterfactual**: the smallest change that flips the decision. "With an income 800 euros higher the answer would have been yes."

It must also be realistic. "You should be ten years younger" is a valid counterfactual for the model and useless for a person.

### Fair in what sense?

Divide the customers into two groups, A and B: it may be gender, age, origin. Is the model fair? There are several reasonable definitions.

| Criterion | What must be equal between the groups |
|---|---|
| **Demographic parity** | The share of approvals |
| **Equal opportunity** | The share of approvals among those who would really repay |
| **Predictive parity** | The share of those who repay among the approved |

They seem to say the same thing, but when the groups have different repayment rates **they cannot all be satisfied together**, except in special cases. It has been proved mathematically. Which one to choose is not a technical question: it is a decision for whoever answers for the system, and your job is to put the numbers on the table.

### "But I do not give it the group"

It is the most common idea, and it is not enough.

![Proxies](figures/proxy.en.svg)

*The model does not see the group, but can guess it.*

A column that carries the information of another is called a **proxy**. The postcode is the classic example: in many cities it says a lot about the origin and income of those who live there. To notice the problem you need the group, not for training but for **checking**.

## Build it

### Step 1: the data and the model

Twelve thousand invented loans. Group B has lower incomes and more recent jobs on average, and 85% of the people live in their group's area. Repayment depends on income, debt, late payments and years in the job: **the area has nothing to do with it**. `debt` is the share of income already committed to other instalments.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
N = 12_000
group = rng.choice(["A", "B"], N, p=[.65, .35])             # we know it, the model will not
b = group == "B"
people = pd.DataFrame({
    "income": rng.gamma(9, 260, N) * np.where(b, .82, 1),   # euros per month
    "debt": rng.beta(2, 5, N),                              # share of income already owed
    "late": rng.poisson(.7, N),                             # late payments last year
    "years_job": rng.gamma(2, 3, N) * np.where(b, .8, 1),
    "area": np.where(rng.random(N) < .85, b, ~b).astype(int)}).round(2)     # 85% live apart
risk = (-1.6 - .0009 * (people["income"] - 2200) + 3.5 * (people["debt"] - .28)
        + .7 * people["late"] - .06 * people["years_job"])
repaid = (rng.random(N) > 1 / (1 + np.exp(-risk))).astype(int)

train, test = slice(0, 8000), slice(8000, N)
model = HistGradientBoostingClassifier(max_iter=80, max_depth=3, random_state=0)
model.fit(people[train], repaid[train])
chance = lambda rows: model.predict_proba(rows)[:, 1]       # probability of repaying
p = chance(people[test])
print(f"repay: {repaid.mean():.0%}   AUC {roc_auc_score(repaid[test], p):.3f}")
marco = people[test].iloc[[13]]
print(marco.to_string(index=False), f"  -> {chance(marco)[0]:.2f}")
```
```text
repay: 77%   AUC 0.773
 income  debt  late  years_job  area
1510.15  0.08     2       2.17     1   -> 0.60
```

The model has an AUC of 0.77, a plausible value for credit. Marco earns 1,510 euros, has little debt, two late payments, a job held for about two years, and lives in area 1. The model gives 0.60.

### Step 2: partial dependence

`assign` creates a copy of the table with one column changed for everybody.

```python
def dependence(column, values, rows):
    """The same people, with one column changed: one curve each, and their average."""
    curves = np.array([chance(rows.assign(**{column: v})) for v in values]).T
    return curves, curves.mean(0)

some = people[test].head(300)
values = [0, 1, 2, 3, 5]
curves, average = dependence("late", values, some)
for v, a in zip(values, average):
    print(f"{v} late payments: {a:.2f}  " + "#" * round(a * 40))
```
```text
0 late payments: 0.86  ##################################
1 late payments: 0.74  ##############################
2 late payments: 0.64  #########################
3 late payments: 0.44  ##################
5 late payments: 0.40  ################
```

From 0 to 3 late payments the average probability of repayment goes from 0.86 down to 0.44. Then it almost stops: in the data few customers have more than 3, and a tree cannot tell apart what it has rarely seen.

It is also a common-sense check. If the curve went up, more late payments and more trust, you would have found an error in the data.

### Step 3: Shapley by hand

We add Carla, who brings nothing. `permutations` lists all the possible orders: with three people there are 6.

```python
from itertools import permutations

worth = {(): 50, ("ada",): 80, ("bruno",): 60, ("carla",): 50,          # what each team earns
         ("ada", "bruno"): 110, ("ada", "carla"): 80, ("bruno", "carla"): 60,
         ("ada", "bruno", "carla"): 110}

def shares(players, value):
    out, orders = dict.fromkeys(players, 0), list(permutations(players))
    for order in orders:                                    # they enter the room one by one
        inside = []
        for who in order:
            before = value[tuple(sorted(inside))]
            inside.append(who)
            out[who] += (value[tuple(sorted(inside))] - before) / len(orders)
    return out

for name, share in shares(["ada", "bruno", "carla"], worth).items():
    print(f"{name:6} {share:.0f}")
```
```text
ada    40
bruno  20
carla  0
```

Ada 40, Bruno 20, Carla 0. Whoever never changes the result gets zero, and the sum with the initial 50 gives 110.

### Step 4: why no to Marco

The formula from before, written in code. `v` holds the average prediction for each of the 32 possible groups of 5 features.

```python
from itertools import combinations
from math import factorial

background = people[train].sample(100, random_state=0)      # 100 typical customers
columns = list(people)

def value(person, known):
    """Average prediction if we know only some columns: the rest comes from the background."""
    rows = background.copy()
    for c in known:
        rows[c] = person[c].iloc[0]
    return chance(rows).mean()

def shapley(person):
    n, phi = len(columns), {}
    v = {s: value(person, s) for k in range(n + 1) for s in combinations(columns, k)}
    for c in columns:
        others = [x for x in columns if x != c]
        phi[c] = sum(factorial(k) * factorial(n - k - 1) / factorial(n)
                     * (v[tuple(x for x in columns if x in s or x == c)] - v[s])
                     for k in range(n) for s in combinations(others, k))
    return v[()], phi

start, phi = shapley(marco)
print(f"typical customer {start:+.3f}")
for c, w in sorted(phi.items(), key=lambda t: -abs(t[1])):
    print(f"{c:10} = {marco[c].iloc[0]:8.2f}   {w:+.3f}")
print(f"total {start + sum(phi.values()):.3f}   prediction {chance(marco)[0]:.3f}")
```
```text
typical customer +0.752
debt       =     0.08   +0.160
late       =     2.00   -0.131
income     =  1510.15   -0.124
years_job  =     2.17   -0.050
area       =     1.00   -0.002
total 0.604   prediction 0.604
```

![From the typical customer to Marco](figures/waterfall.en.svg)

*Green raises the prediction, red lowers it.*

The low debt plays in Marco's favour, +0.16. The two late payments and the low income weigh against, −0.13 and −0.12. Starting from 0.752 and adding everything you get to 0.604, exactly the prediction.

Now the question has an answer: "What weighed most is that there were two late payments in the last year, and that the income is below average."

With 5 features the groups are 32, with 30 they would be more than a billion. That is why shortcuts are used in practice: you try a sample of the orders or, for tree models, you exploit the structure of the trees and make an exact, fast calculation.

### Step 5: from the single case to the model

If you compute the Shapley values of many customers and average them without looking at the sign, you get a global importance again.

```python
many = [shapley(people[test].iloc[[i]])[1] for i in range(150)]
table = pd.DataFrame(many)
print("average weight, ignoring the sign:")
print(table.abs().mean().sort_values(ascending=False).round(3).to_string())
```
```text
average weight, ignoring the sign:
late         0.080
income       0.078
debt         0.076
years_job    0.027
area         0.001
```

![Average weight of the features](figures/overall.en.svg)

*The area is worth almost zero, as it should: it does not affect repayment.*

Late payments, income and debt matter more or less equally. The model worked out by itself that the area adds nothing.

### Step 6: what would change the answer

We try the possible changes, first one at a time and then in pairs, and keep those that take Marco above the threshold.

```python
LIMIT = .75                                                 # below this, no loan
moves = {"debt": [-.05, -.1, -.15, -.2, -.3], "late": [-1, -2, -3], "income": [200, 400, 800]}

def what_would_change(person):
    """The changes that turn a no into a yes, one column or two at a time."""
    found = []
    single = [((c, m),) for c in moves for m in moves[c]]
    double = [(a[0], b[0]) for a, b in combinations(single, 2) if a[0][0] != b[0][0]]
    for change in single + double:
        new = person.copy()
        for c, m in change:
            new[c] = max(person[c].iloc[0] + m, 0)
        if chance(new)[0] >= LIMIT:
            found.append((len(change), change, chance(new)[0]))
    return found

for n, change, result in what_would_change(marco)[:4]:
    print(", ".join(f"{c} {m:+}" for c, m in change), f"-> {result:.2f}")
```
```text
late -2 -> 0.89
late -3 -> 0.89
income +800 -> 0.78
debt -0.05, late -2 -> 0.89
```

With no late payments Marco would get to 0.89; with 800 euros more a month to 0.78. (Marco has two late payments, so "−3" stops at zero and gives the same result.) Reducing debt alone is not enough, because it is already low.

There is one useful piece of advice: in a few months last year's late payments will no longer count. "Try again in September, paying on time" is an answer a person can use.

### Step 7: two groups

Now the uncomfortable question. We compare the two groups with and without the area column.

```python
g, y = group[test], repaid[test]

def by_group(approved):
    for name in "AB":
        m = g == name
        print(f"  group {name}: approved {approved[m].mean():.0%}, "
              f"approved among those who repay {approved[m & (y == 1)].mean():.0%}, "
              f"repaid among the approved {y[m & approved].mean():.0%}")

print("with the area:")
by_group(p >= LIMIT)
no_area = people.drop(columns="area")
blind = HistGradientBoostingClassifier(max_iter=80, max_depth=3, random_state=0)
q = blind.fit(no_area[train], repaid[train]).predict_proba(no_area[test])[:, 1]
print("without the area:")
by_group(q >= LIMIT)
```
```text
with the area:
  group A: approved 69%, approved among those who repay 78%, repaid among the approved 89%
  group B: approved 57%, approved among those who repay 67%, repaid among the approved 88%
without the area:
  group A: approved 69%, approved among those who repay 78%, repaid among the approved 89%
  group B: approved 57%, approved among those who repay 68%, repaid among the approved 87%
```

![The two groups compared](figures/groups.en.svg)

*The model without the area, with the same threshold for everybody.*

Group A is approved in 69% of cases, B in 57%. The most important number is the second: **among the people who would have repaid**, A gets a yes in 78% of cases and B in 68%. A good payer from group B has ten points less chance.

Removing the area changes almost nothing, because the difference comes through income and years in the job. Those columns really are useful to predict repayment, so removing them would make the model worse for everybody.

### Step 8: what a change costs

One possible correction is to lower the threshold for group B until good payers in the two groups have the same chance of a yes. Each repaid loan earns 100 euros, each lost one costs 400.

```python
def profit(approved):                                       # +100 if repaid, -400 if not
    return (approved * np.where(y == 1, 100, -400)).sum()

goal = (q >= LIMIT)[(g == "A") & (y == 1)].mean()           # the treatment group A gets
limit_b = np.quantile(q[(g == "B") & (y == 1)], 1 - goal)
fair = q >= np.where(g == "B", limit_b, LIMIT)
print(f"threshold for B: {limit_b:.2f} instead of {LIMIT}")
by_group(fair)
print(f"profit with one threshold {profit(q >= LIMIT):,}   with two {profit(fair):,}")
```
```text
threshold for B: 0.69 instead of 0.75
  group A: approved 69%, approved among those who repay 78%, repaid among the approved 89%
  group B: approved 68%, approved among those who repay 78%, repaid among the approved 85%
profit with one threshold 111,100   with two 103,800
```

With B's threshold at 0.69 the good payers of the two groups are approved alike, 78%. Profit drops from 111,100 to 103,800 euros, about 7%. And predictive parity moves away: among B's approved 85% repay, against 89% of A's. You have fixed one criterion and made another worse, just as the theory said.

**Careful:** using a different threshold depending on the group may itself be discrimination forbidden by law. Here it serves to measure what fairness costs, it is not a recipe to put into production. The better road is often another one: collecting information better suited to recognise the good payers of group B, such as how regularly they pay their rent.

Run it: `python learn.py run 21`.

## In production

### SHAP

**SHAP** is the most used library for Shapley values. For tree models it has a dedicated algorithm, `TreeExplainer`, exact and fast:

```python
import shap

explainer = shap.TreeExplainer(model, background, model_output="probability")
values = explainer(people[test].head(500))

shap.plots.waterfall(values[13])                            # one customer: Marco
shap.plots.beeswarm(values)                                 # everybody, one dot per customer
```

If you do not pass the background and `model_output="probability"`, for classification SHAP works on **log-odds**, the numbers that go into the sigmoid. The sums still add up, but "+0.8" does not mean "+80 points". It is the most common misreading.

The *beeswarm* plot shows one dot per customer and colours high and low values: you see at once how much a feature matters and in which direction.

### Ready-made partial dependence

scikit-learn draws the single lines and the average in one line:

```python
from sklearn.inspection import PartialDependenceDisplay

PartialDependenceDisplay.from_estimator(model, people[test], ["late", "income"], kind="both")
```

### Measuring the groups

**Fairlearn** computes the metrics for each group and the difference between them:

```python
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate

table = MetricFrame(metrics={"approved": selection_rate, "good payers approved": true_positive_rate},
                    y_true=repaid[test], y_pred=approved, sensitive_features=group[test])
print(table.by_group)
print(table.difference())
```

A small group gives shaky numbers. With 40 people, three more cases move the percentage by 7 points: always report how many they are, and a confidence interval as in the statistics lesson.

### What the law says in Europe

An overview to find your bearings, updated to December 2026. **It is not legal advice.**

- **GDPR.** An important decision taken entirely automatically gives a right to information about the logic used and to human intervention.
- **AI Act.** Assessing whether a person deserves credit is a **high-risk** use, like selecting candidates for a job. It requires documentation, human oversight, well-kept data, records. For these uses the main obligations start on 2 December 2027. Detecting financial fraud is excluded from this entry.
- **Consumer credit.** European Directive 2023/2225, which applies from 20 November 2026, provides for human intervention when creditworthiness is assessed automatically.

Your contribution is technical but decisive: saving for each decision the version of the model, the data used and the explanation. If a customer complains after a year, without those data you cannot reconstruct anything.

### The model's card

One page, written before going online, the **model card**: what it is for and what it must **not** be used for, which data it was trained on, the metrics overall and per group, the known limits, who answers for it. It is the document you will be asked for first, and writing it brings out the uncomfortable questions while there is still time.

### Do you really need a complicated model?

Before explaining a difficult model, try how much you lose with a readable one. On the data of this lesson a logistic regression reaches an AUC of 0.783, **better** than the 0.773 of gradient boosting, because here risk really is a sum of simple effects. In that case there is no doubt. And even if it lost a thousandth or two, a bank might still prefer it: it explains itself and is easier to defend in front of a judge.

## Where it breaks

**Mistaking an explanation for a cause.** The model uses income because in the data it is linked to repayment. That does not mean a pay rise makes people more punctual. For causes you need experiments.

**Reading twin features one by one.** If income and salary are almost the same, the credit is split between the two and both seem to matter little. Group them, or keep only one.

**Creating impossible people.** Partial dependence and Shapley mix values from different people, and can produce a twenty-year-old with thirty years of work. The model answers anyway, but that answer is worth little.

**Any old background.** Shapley values say "compared with whom". If the background contains only rich customers, everybody else will appear to have a low income. Use a representative sample and write down which.

**Checking fairness only once.** Customers change, the model is retrained. Put the per-group metrics in the same place where you check accuracy.

**Looking at one group at a time.** A model may do well for women and for young people and badly for young women. If the numbers allow it, look at the combinations too.

## Key terms

| Term | What it means |
|---|---|
| Global explanation | What matters to the model in general |
| Local explanation | Why the model gave that answer in that case |
| Partial dependence | The average prediction as a single column changes |
| ICE | The same curves, one per person |
| Shapley value | The share of the prediction attributed to a feature, averaged over all orders |
| Background | The sample used to replace features that "have not arrived yet" |
| Counterfactual | The smallest change that flips the decision |
| Proxy | A column that secretly contains another |
| Demographic parity | The same share of yes in every group |
| Equal opportunity | The same share of yes among those who deserve it, in every group |
| Predictive parity | A yes is worth the same in every group |
| Model card | The sheet with a model's purpose, data, metrics and limits |

## Exercise: A reason for every decision

Three tools that work with any model, because they use it only as a function: you give it a table, it gives you the predictions.

- **`sampled_shapley`** estimates Shapley values with a few random orders instead of trying them all. *Hint: start from a copy of the background and, at each step, write the person's value in a whole column. The prediction of one step is the "before" of the next, so you call the model only once.*
- **`group_report`** computes the three fairness criteria for each group. *Hint: the denominator changes, that is whom you average over. If they are fewer than `smallest` people, return `None`.*
- **`smallest_change`** looks for the cheapest change that flips the decision. *Hint: list all the options, including the empty one, sort them by cost and stop at the first that works.*

A property you can use to check yourself: even with a single order, Shapley values always add up to the difference between the prediction and the start.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 21
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A model gives 10 with no information, 16 knowing the age, 12 knowing the city, 22 knowing both. Compute the Shapley values of age and city and check that the sum adds up. *Hint: there are only two orders.*
2. **Sampled Shapley.** Instead of all the groups, draw 50 random orders and average the contributions. How far are you from the values of step 4? And with 500 orders? *Hint: in one order you need 6 values of `value`, one more than the features.*
3. **A real proxy.** Try to predict the group from the other columns, with and without the area. What AUC do you get? What does it tell you? *Hint: 0.5 would mean that the columns know nothing about the group.*
4. **Write the answer.** Take three rejected customers and write two sentences for each: what weighed in and what could change. Have somebody who knows nothing about machine learning read them. *Hint: no numbers with three decimals.*

**Done when** for any customer you can give the two main reasons, a realistic change that would lead to a yes, and how differently the two groups are treated according to the criterion you chose.

## Check your understanding

**1. What does a partial dependence plot show?**

- **A.** How the prediction changes on average when you change one column and leave the others alone
- **B.** Which rows of the dataset are wrong
- **C.** The correlation between two columns

<details>
<summary>Answer</summary>

**A.** You take the same people, change one column for all of them and average the predictions. It describes the model, not the world.

</details>

**2. The Shapley values of a customer always add up to…**

- **A.** 1
- **B.** The difference between their prediction and the average starting one
- **C.** The accuracy of the model

<details>
<summary>Answer</summary>

**B.** It is their most useful property: every piece of the difference is attributed to a feature, with nothing left over.

</details>

**3. The Shapley value of income is −0.12. What can you say?**

- **A.** That by earning more Marco would certainly repay
- **B.** That income is the cause of the late payments
- **C.** That in the model this income lowers the prediction by 12 points compared with the typical customer

<details>
<summary>Answer</summary>

**C.** An explanation of the model is not an explanation of the world. It says how the model reasoned, not what causes what.

</details>

**4. You remove the "group" column from the model. Does the model become fair?**

- **A.** Yes, it cannot use what it does not see
- **B.** Not necessarily: other columns may contain the same information
- **C.** Yes, but only with linear models

<details>
<summary>Answer</summary>

**B.** The postcode, the income or the school can act as proxies. To notice, you have to measure the results group by group.

</details>

**5. What does equal opportunity ask for?**

- **A.** That all groups have the same share of approvals
- **B.** That the model never makes mistakes
- **C.** That, among those who would really repay, each group has the same chance of being approved

<details>
<summary>Answer</summary>

**C.** The first answer is demographic parity, a different criterion. Usually the two cannot be satisfied together.

</details>

## Go deeper

- [Interpretable Machine Learning (Molnar)](https://christophm.github.io/interpretable-ml-book/)
- [SHAP: documentazione](https://shap.readthedocs.io/en/latest/)
- [Fairlearn: user guide](https://fairlearn.org/main/user_guide/index.html)

---

[← 20. Anomaly detection: finding what should not be there](../20-anomaly-detection/README.md) &nbsp;·&nbsp; [22. SQL for machine learning →](../../04-data-from-the-database-to-streaming/22-sql-for-ml/README.md)
