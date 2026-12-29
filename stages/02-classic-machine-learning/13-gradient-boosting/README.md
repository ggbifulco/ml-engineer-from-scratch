[ML Engineer from scratch](../../../README.md) / [Classic machine learning](../README.md)

# Decision trees, random forests and gradient boosting

A series of yes-or-no questions, repeated hundreds of times: it is the method to beat when the data sit in a table. You build it from scratch, one tree at a time.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/13-gradient-boosting/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/gradient-boosting)

## Why you need it

You have a table of customers: age, income, city, date of the last purchase, number of complaints. You want to predict how much each will spend next month. With linear regression you would have to decide which columns to square, which to multiply together, how to scale them.

**Decision trees** manage on their own. They reason like an experienced person: "Do they earn more than 21,000 euros? Do they have children? Did they buy in the last month?". Each answer leads to another question, until you reach an estimate.

A single tree is nothing special. But if you put hundreds of them together in the right way you get **gradient boosting**, which for years has been the method to beat on tabular data. No need to scale the columns, it finds thresholds and combinations by itself, and with modern libraries it trains in a few seconds. Very often it beats neural networks too.

In this lesson you will learn:

- how a tree chooses its questions;
- why a tree that is too deep learns by heart;
- two ways of combining many trees: the **random forest** and **boosting**;
- when to stop, and in which cases this method is always wrong.

Having read the lesson on linear regression is enough.

## How it works

### A tree of questions

Here is a tree that estimates a customer's monthly spend:

![A decision tree](figures/tree.en.svg)

*You start from the top. A customer with an income of 30,000 euros and two children ends up in the 38 euro leaf.*

The boxes with questions are called **nodes**, those at the bottom **leaves**. The **depth** is the largest number of questions between the top and a leaf: here 2. A leaf's answer is very simple: the **mean** of the training customers who ended up in it.

### Which question to ask?

Take six customers and a single column, income. A good question splits them into two groups in which people are alike. To measure how mixed a group is we add up the distances from the mean, squared:

$$
S(\text{group}) = \sum_{i \in \text{group}} (y_i - \bar{y})^2
$$

The symbol $\in$ is read "belonging to". If everyone spends the same, $S$ is zero. For every possible threshold we compute $S(\text{left}) + S(\text{right})$, and the threshold with the smallest sum wins.

![The best question splits customers into two similar groups](figures/split.en.svg)

*With no question the sum was 672. After "income up to 21,000?" it drops to 10.*

With several columns you repeat the search on each and keep the best threshold overall. Then you start again inside each group. This method is called *greedy*: at every step it takes the choice that pays off right away, without wondering whether a better one would come later.

If you must predict a category instead of a number, only the measure changes: people use entropy, which you know, or the **Gini** index, which is very similar and faster to compute.

### The tree that knows everything by heart

If you keep splitting, sooner or later every customer is alone in their own leaf. The error on the training set is zero. You have built a phone book, not a model.

![The error as depth grows](figures/depth.en.svg)

*On training data the error always drops. On validation it stops around depth 8 and then slowly rises.*

There are brakes: a maximum depth, a minimum number of examples per leaf. But a second flaw remains. Trees are **unstable**: remove ten rows and the first question may change, and with it everything below.

### First remedy: ask many and take the average

If you ask one person how many beans are in a jar, they are far off. If you average a hundred answers you get much closer, because errors in excess and in defect cancel out. It works on one condition: that people do not copy each other.

The **random forest** does this with trees. To make them different from one another it uses two tricks:

- each tree sees a **bootstrap** of the data, rows drawn at random with repetition, as in the statistics lesson. This is called *bagging*;
- at each node it can only choose among a few columns picked at random.

If each tree has an error with variance $\sigma^2$ and any two trees have errors with correlation $\rho$ ("rho"), the variance of the mean of $m$ trees is:

$$
\text{variance} = \rho\,\sigma^2 + \frac{1 - \rho}{m}\,\sigma^2
$$

The second piece disappears as you add trees. The first does not: it stays there as long as the trees resemble each other. That is why making them different is worth it.

### Second remedy: take turns correcting

**Boosting** follows the opposite idea. Instead of many independent experts, a line of beginners in which each fixes the mistakes of those who came before.

![Random forest and gradient boosting compared](figures/two-ways.en.svg)

*In the forest the trees do not talk to each other. In boosting each starts from where the previous one got to.*

1. The first prediction is the mean, the same for everyone.
2. You compute the **residuals**, how much is missing to the right answer.
3. You train a small tree to predict the residuals.
4. You add its answer to the previous one, but only in part.
5. You go back to point 2.

As a formula, at turn $m$:

$$
F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)
$$

$F_{m-1}$ is the model built so far, $h_m$ is the new tree, $\eta$ ("eta") is the **learning rate**, usually between 0.03 and 0.1. A customer spends 50 euros and the prediction is 30: the residual is 20. The tree says "+20", but with $\eta = 0.1$ only 2 euros are added. Small steps, many steps.

![Boosting gets closer to the data one tree at a time](figures/stages.en.svg)

*With a single tree the line is almost flat. With 60 it follows the curve, in steps.*

### Why it is called "gradient"

Remember gradient descent? You work out in which direction the loss drops and take a step. If the loss is $\frac{1}{2}(y - F)^2$, its derivative with respect to the prediction $F$ is:

$$
\frac{\partial}{\partial F}\,\frac{1}{2}(y - F)^2 = -(y - F)
$$

which is the residual with a minus sign. So adding a tree that imitates the residuals is a step of gradient descent, taken on the *predictions* instead of the weights. It is useful to know for a practical reason: by changing the loss you only change what the tree must imitate. With cross-entropy, for instance, it imitates $y - p$, and the same algorithm becomes a classifier.

### When to stop

Unlike the forest, boosting can overfit: if you go on, the last trees chase the noise. You use **early stopping**: at each tree you measure the error on the validation set, and if it does not improve for a while you stop and go back to the best point.

![Early stopping](figures/stopping.en.svg)

*On training data the error keeps dropping, on validation it stopped a while ago.*

| | Random forest | Gradient boosting |
|---|---|---|
| Trees | Deep, independent | Small, in sequence |
| What it reduces | Instability | The error that is left |
| More trees | Do no harm | At some point make it worse |
| To tune | Almost nothing | Learning rate, depth, stopping |
| When to choose it | For a good result right away | For the best result |

## Build it

### Step 1: trying every question

For each threshold halfway between two neighbouring incomes we compute how mixed the two groups are.

```python
import numpy as np

income = np.array([12, 15, 18, 24, 30, 45])                # thousands of euros a year
spend = np.array([10, 12, 11, 30, 32, 34])                 # euros a month in the shop

def spread(y): return ((y - y.mean()) ** 2).sum()          # squared distance from the group's mean

print(f"no question: spread {spread(spend):.0f}")
for t in (income[1:] + income[:-1]) / 2:                   # halfway between neighbours
    left, right = spend[income <= t], spend[income > t]
    print(f"income up to {t:4.1f}? spread {spread(left):5.1f} + {spread(right):5.1f}"
          f" = {spread(left) + spread(right):5.1f}")
```
```text
no question: spread 672
income up to 13.5? spread   0.0 + 512.8 = 512.8
income up to 16.5? spread   2.0 + 338.8 = 340.8
income up to 21.0? spread   2.0 +   8.0 =  10.0
income up to 27.0? spread 272.8 +   2.0 = 274.8
income up to 37.5? spread 484.0 +   0.0 = 484.0
```

Threshold 21 wins clearly: from 672 it drops to 10.

### Step 2: a complete tree

`best_split` does the same search on all the columns, but without recomputing the means each time. The trick is an identity: $\sum (y_i - \bar{y})^2 = \sum y_i^2 - \frac{(\sum y_i)^2}{n}$. So two **running totals** are enough, and `cumsum` computes them in one go.

`grow` is **recursive**, it calls itself: it finds the question, splits the rows and builds a smaller tree for each part. It stops when the depth runs out or when few examples are left. The result is a tuple `(column, threshold, yes branch, no branch)`, or a number if it is a leaf.

```python
def best_split(X, y, min_leaf):
    best = (spread(y) - 1e-9, None, None)                  # a split must beat no split
    n = len(y)
    left_n = np.arange(1, n)                               # how many rows go to the left
    for j in range(X.shape[1]):
        order = X[:, j].argsort()
        x, s = X[order, j], y[order]
        sums, squares = s.cumsum(), (s ** 2).cumsum()      # running totals: no need to recompute
        left = squares[:-1] - sums[:-1] ** 2 / left_n
        right = squares[-1] - squares[:-1] - (sums[-1] - sums[:-1]) ** 2 / (n - left_n)
        allowed = (x[1:] > x[:-1]) & (left_n >= min_leaf) & (n - left_n >= min_leaf)
        total = np.where(allowed, left + right, np.inf)
        i = total.argmin()
        if total[i] < best[0]:
            best = (total[i], j, (x[i] + x[i + 1]) / 2)
    return best[1], best[2]

def grow(X, y, depth, min_leaf=5):
    column = None
    if depth and len(y) >= 2 * min_leaf:                   # may we still ask a question?
        column, threshold = best_split(X, y, min_leaf)
    if column is None:
        return y.mean()                                    # a leaf: the answer is an average
    left = X[:, column] <= threshold
    return (column, threshold, grow(X[left], y[left], depth - 1, min_leaf),
            grow(X[~left], y[~left], depth - 1, min_leaf))

def predict(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    column, threshold, yes, no = tree
    left = X[:, column] <= threshold
    out = np.empty(len(X))
    out[left], out[~left] = predict(yes, X[left]), predict(no, X[~left])
    return out

column, threshold, yes, no = grow(income[:, None], spend, depth=1, min_leaf=1)
print(f"column {column}, threshold {threshold}: if yes {yes}, if no {no}")
```
```text
column 0, threshold 21.0: if yes 11.0, if no 32.0
```

It is the same result as step 1, found on its own.

### Step 3: how deep should it be?

Now 3,000 rows and 5 columns. The true value depends on the first three: a curve on column 0, and column 2 which matters **only if** column 1 is positive. The last two are noise. The data contain a random error of 0.3, which nobody can remove.

```python
rng = np.random.default_rng(0)
n = 3000
X = rng.uniform(-3, 3, (n, 5))                             # five columns, only three matter
y = 2 * np.sin(X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + rng.normal(0, 0.3, n)
tr, va, te = slice(0, 2000), slice(2000, 2500), slice(2500, None)
rmse = lambda p, part: np.sqrt(((p - y[part]) ** 2).mean())

for depth in (1, 3, 6, 9, 14):
    tree = grow(X[tr], y[tr], depth, min_leaf=1)
    print(f"depth {depth:2d}: error on training {rmse(predict(tree, X[tr]), tr):.3f}, "
          f"on validation {rmse(predict(tree, X[va]), va):.3f}")
```
```text
depth  1: error on training 1.357, on validation 1.385
depth  3: error on training 0.882, on validation 0.908
depth  6: error on training 0.421, on validation 0.530
depth  9: error on training 0.216, on validation 0.471
depth 14: error on training 0.065, on validation 0.492
```

At depth 14 the training error is 0.065, less than the noise in the data: impossible, unless you learn them by heart. And on validation it is worse than at depth 9.

### Step 4: sixty trees and an average

`rng.integers(0, n, n)` draws `n` rows with repetition. To keep the code short we only use the bootstrap, without the random choice of columns.

```python
def forest(X, y, trees=60, depth=12):
    grown = []
    for _ in range(trees):
        rows = rng.integers(0, len(y), len(y))             # a bootstrap sample
        grown.append(grow(X[rows], y[rows], depth, min_leaf=2))
    return lambda new: np.mean([predict(t, new) for t in grown], axis=0)

one = grow(X[tr], y[tr], 12, min_leaf=2)
many = forest(X[tr], y[tr])
print(f"one deep tree  {rmse(predict(one, X[va]), va):.3f}")
print(f"sixty averaged {rmse(many(X[va]), va):.3f}")
```
```text
one deep tree  0.490
sixty averaged 0.375
```

The trees are the same, deep and a bit clumsy. Averaging alone removes almost a quarter of the error.

### Step 5: boosting

The heart is the line `grow(X, y - p, ...)`: each tree learns `y - p`, what is still missing. `patience` says how many trees without improvement we are willing to wait for.

```python
def boost(X, y, Xv, yv, rate=0.1, depth=3, max_trees=600, patience=25):
    base = y.mean()                                        # first guess: the mean for everybody
    p, pv = np.full(len(y), base), np.full(len(yv), base)
    trees, curve = [], []
    for _ in range(max_trees):
        tree = grow(X, y - p, depth, min_leaf=10)          # learn what is still wrong
        trees.append(tree)
        p += rate * predict(tree, X)
        pv += rate * predict(tree, Xv)
        curve.append((np.sqrt(((y - p) ** 2).mean()), np.sqrt(((yv - pv) ** 2).mean())))
        best = int(np.argmin([v for _, v in curve]))
        if len(trees) - 1 - best >= patience:              # no progress for a while: stop
            break
    trees = trees[:best + 1]
    return lambda new: base + rate * sum(predict(t, new) for t in trees), curve

model, curve = boost(X[tr], y[tr], X[va], y[va])
for k in (1, 10, 50, len(curve)):
    print(f"{k:3d} trees: training {curve[k - 1][0]:.3f}, validation {curve[k - 1][1]:.3f}")
```
```text
  1 trees: training 1.734, validation 1.737
 10 trees: training 0.963, validation 0.997
 50 trees: training 0.341, validation 0.410
168 trees: training 0.273, validation 0.361
```

The first tree changes little, because we only use a tenth of its answer. After 50 the validation is at 0.41, at the end 0.36. The model keeps 143 trees and throws away the last 25, which were no use.

### Step 6: who wins, and what it used

We compare everyone on the test set. Then we measure the importance of each column directly: we shuffle its values among the rows, so it becomes useless, and see how much worse the error gets. This is called **permutation importance**.

```python
Z = np.c_[np.ones(n), X]
line = Z @ np.linalg.lstsq(Z[tr], y[tr], rcond=None)[0]
small = grow(X[tr], y[tr], 6, min_leaf=5)
print(f"linear regression {rmse(line[te], te):.3f}")
print(f"one tree          {rmse(predict(small, X[te]), te):.3f}")
print(f"random forest     {rmse(many(X[te]), te):.3f}")
print(f"boosting          {rmse(model(X[te]), te):.3f}   (nobody can go below 0.300)")

for j in range(5):                                         # shuffle one column at a time
    mixed = X[te].copy()
    mixed[:, j] = rng.permutation(mixed[:, j])
    print(f"column {j}: the error goes up by {rmse(model(mixed), te) - rmse(model(X[te]), te):.3f}")
```
```text
linear regression 1.214
one tree          0.467
random forest     0.375
boosting          0.349   (nobody can go below 0.300)
column 0: the error goes up by 1.725
column 1: the error goes up by 0.815
column 2: the error goes up by 1.177
column 3: the error goes up by -0.002
column 4: the error goes up by -0.002
```

Linear regression stops at 1.2: it can see neither the curve nor the "only if". Boosting gets to 0.349, very close to the limit of 0.3.

Columns 3 and 4 are worth about zero: the model worked out by itself that they were noise.

### Step 7: the limit nobody can remove

Sales that grow by 5 every month. The model learns from the first 36 months and predicts the next 12.

```python
months = np.arange(48)[:, None].astype(float)
sales = 100 + 5 * months[:, 0] + rng.normal(0, 6, 48)      # it grows by 5 every month
known = slice(0, 36)
trend, _ = boost(months[known], sales[known], months[known], sales[known], max_trees=100)
print("real sales   ", sales[[30, 35, 40, 47]].round(0))
print("the trees say", trend(months[[30, 35, 40, 47]]).round(0))
```
```text
real sales    [250. 265. 297. 330.]
the trees say [253. 253. 253. 253.]
```

![Beyond the months it has seen the model stays put](figures/extrapolate.en.svg)

*In the coloured area the line is flat, while sales keep going up.*

A leaf can only answer with means of values already seen. The remedy is to change the question: instead of "how much will we sell?" ask "how much **more** will we sell than last month?". Or first remove the trend with a linear regression and leave the rest to the trees.

Run it: `python learn.py run 13`.

## In production

### The real libraries

The most used are **LightGBM**, **XGBoost** and **CatBoost**. scikit-learn has its own, with nothing else to install. The idea is the one you wrote, with three important additions:

- **histograms**: the values of each column are gathered into at most 255 bins, so there are few thresholds to try and it runs much faster;
- **missing values**: for each question the model learns which way to send those with no answer;
- **categories**: cities or jobs are used without transforming them by hand.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

model = HistGradientBoostingRegressor(
    learning_rate=0.05, max_iter=2000, max_leaf_nodes=31, min_samples_leaf=20,
    early_stopping=True, validation_fraction=0.15, n_iter_no_change=50,
    categorical_features="from_dtype", random_state=0)
model.fit(X_train, y_train)
print(model.n_iter_, "trees, R2", model.score(X_test, y_test))

result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=0)
```

### Which parameters to touch, and in what order

| Parameter | Starting value | What it changes |
|---|---|---|
| Learning rate | 0.05 | Lower means more trees and a little more quality |
| Number of trees | High, with early stopping | The validation set decides |
| Leaves per tree | 31 | More for complicated relationships, fewer with little data |
| Minimum examples per leaf | 20 | More if the data are noisy |
| Share of columns per tree | 0.8 | Makes the trees more different |

In most projects the difference between good and excellent parameters is small. A new column that carries real information is worth much more.

### Explaining a prediction

Permutation importance says what matters in general. To explain *one* prediction people use **SHAP values**: they split the difference from the mean among the columns, for example "+12 for income, −3 for age". Remember that they tell you what the model used, not what causes the phenomenon.

### When something else is better

- **Images, audio, text**: there neural networks win, because the meaning is not in the single columns.
- **Very little data**, a few dozen rows: a regression with a penalty is more cautious.
- **When you must go beyond the values already seen**, as with trends.

## Where it breaks

**You use a code as a feature.** The customer number says nothing, but a tree can build a question for every code and learn by heart who bought. On new people it is useless. Remove identifiers.

**You do early stopping on the test set.** The number of trees is a choice, so the result on the test set becomes too optimistic. Use the validation set.

**You trust the importance computed on training data.** Some libraries count how many times a column was used to split: that rewards columns with many different values, even if they are noise. Use permutation importance on new data.

**Two twin columns both look useless.** If you shuffle one, the model leans on the other and the error does not change. Shuffle them together.

**You spend a week on the parameters.** First look at the largest errors, one by one. They usually point to information that is missing.

**You forget that steps are steps.** A customer with an income of 20,999 euros and one with 21,001 can get different answers. If you have to justify decisions, think about it beforehand. Many libraries let you require the prediction to always grow with a certain column (*monotonic constraints*).

## Key terms

| Term | What it means |
|---|---|
| Decision tree | A series of yes/no questions leading to an answer |
| Node and leaf | A question, and the point where the tree answers |
| Depth | The largest number of questions before a leaf |
| Split | Dividing a group in two with a question |
| Greedy | Taking the best choice right away, without looking ahead |
| Bagging | Training models on bootstrap samples and averaging them |
| Random forest | Many deep and different trees, averaged |
| Gradient boosting | Many small trees in sequence, each correcting the previous ones |
| Learning rate | How much of each tree's answer is used |
| Early stopping | Stopping when the validation set no longer improves |
| Patience | How many attempts without improvement you wait before stopping |
| Permutation importance | How much worse the model gets if you shuffle a column |
| SHAP values | How much each column moved a single prediction |
| Tabular data | Data in rows and columns, as in a spreadsheet |

## Exercise: The best question, even with missing data

Boosting libraries choose their questions a little differently from the lesson. For each row they use two numbers: `g`, the derivative of the loss (with squared error it is the prediction minus the true value), and `h`, the second derivative, which says how much that row weighs. This way the same code works with any loss.

- **`leaf_value`** computes a leaf's answer with the formula in the docstring. `lam` is a penalty like the one in ridge: with few examples the answer moves closer to zero.
- **`best_split`** looks for the threshold with the largest gain. It also decides which way to send rows with a **missing** value (`NaN`): for each threshold it tries left first, then right. *Hint: set the rows with `np.isnan` aside, sort the others and use `cumsum` for the running totals.*

This is a large part of why these models work so well on tables full of holes.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 13
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Four customers aged 20, 30, 40, 50 spend 10, 12, 30, 32 euros. Which threshold does the tree choose, and what is the sum of the two spreads? *Hint: there are three thresholds to try. Check with the code of step 1.*
2. **The learning rate.** In step 5 try `rate` 0.03, 0.1, 0.3 and 1. How many trees are needed each time, and what error do you get? *Hint: for 0.03 raise `max_trees`.*
3. **More diverse trees.** Make `best_split` consider only 3 columns picked at random at each node. Does the forest improve? *Hint: use `rng.choice(X.shape[1], 3, replace=False)`.*
4. **Getting past the trend.** In step 7 first remove the line with `np.polyfit(months, sales, 1)`, train boosting on what is left and add the two predictions. *Hint: compute `np.polyfit` on the first 36 months only.*

**Done when** you have taken a real tabular dataset, compared mean, regression and boosting on the same test data, and for the three largest errors you can say what information the model is missing.

## Check your understanding

**1. How does a tree choose which question to ask?**

- **A.** At random
- **B.** It tries every threshold of every column and keeps the one that leaves the two groups most alike inside
- **C.** It always starts from the first column

<details>
<summary>Answer</summary>

**B.** It is an exhaustive search, but it can be done quickly by sorting the values and using running totals.

</details>

**2. What is the main difference between random forests and gradient boosting?**

- **A.** In the first the trees grow separately and are then averaged, in the second each tree corrects the errors of the previous ones
- **B.** The first only uses numbers
- **C.** The second cannot overfit

<details>
<summary>Answer</summary>

**A.** Averaging reduces the instability of deep trees. Adding many small trees, one after another, reduces the error that is left.

</details>

**3. You halve the boosting learning rate. What do you expect?**

- **A.** That about half as many trees are needed
- **B.** That nothing changes
- **C.** That about twice as many trees are needed

<details>
<summary>Answer</summary>

**C.** Each tree corrects half as much as before, so more are needed to get to the same point. Let early stopping decide the number.

</details>

**4. Sales grow every month. What does boosting, trained up to December, predict for June?**

- **A.** More or less December's level
- **B.** The right value, because it sees the growth
- **C.** Zero

<details>
<summary>Answer</summary>

**A.** A leaf answers with the mean of values already seen, so the model cannot go beyond them. It is better to predict the change instead of the level.

</details>

**5. You shuffle the values of a column and the error does not change. What have you discovered?**

- **A.** That the column contains mistakes
- **B.** That the model is not using it
- **C.** That the column is the most important

<details>
<summary>Answer</summary>

**B.** This is permutation importance: if spoiling a column does no harm, the model can do without it. But watch out for twin columns, which cover for each other.

</details>

## Go deeper

- [XGBoost: Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- [MLU-Explain: Decision Trees](https://mlu-explain.github.io/decision-tree/)
- [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815)

---

[← 12. Logistic regression: from probability to decision](../12-logistic-regression/README.md) &nbsp;·&nbsp; [14. Clustering and PCA: finding groups without labels →](../14-clustering-pca/README.md)
