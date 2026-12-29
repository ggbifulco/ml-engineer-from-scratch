[ML Engineer from scratch](../../../README.md) / [Classic machine learning](../README.md)

# Linear regression: predicting a number

How much is a flat worth? You build the simplest model there is from scratch, learn to read its errors and discover why it sometimes pays to hold it back.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/11-linear-regression/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/linear-regression)

## Why you need it

You want to sell your flat. The agency says "200,000 euros", but how did they get there? They probably looked at what similar flats sold for, added something for the high floor and took something off for the age of the building.

**Linear regression** does the same thing, with numbers instead of intuition. It looks at past examples and learns how much each square metre, each floor and each extra year is worth. Then it adds them up.

It is the simplest model there is, and that is exactly why it is the first one to try:

- it trains in an instant;
- you can explain it to anyone, because every weight has a meaning;
- it gives you a **baseline**, a starting result to beat. If a neural network with a million parameters does 1% better, you know what all that complexity is really worth.

There is another reason to study it well. Almost every problem you will meet with large models already shows up here, in miniature: overfitting, columns that copy each other, weights that go wild. Here, though, you can understand them all the way down.

In this lesson you build the model, learn to measure it, and then do the thing that sets apart those who know how to use it: **reading its errors**. You need the lessons on linear algebra and statistics.

## How it works

### A line through the points

Let us start from five flats whose size and price we know. There are two words to remember:

- the **feature** is what you know (square metres), written $x$;
- the **target** is what you want to predict (the price), written $y$.

The model is a line:

$$
\hat{y} = b + w\,x
$$

$\hat{y}$ is read "y hat": it is the prediction, while $y$ without the hat is the true value. $w$ is the **weight**, how much the price grows for each extra square metre. $b$ is the **intercept**, the starting point when $x$ is zero.

![Five flats, the line and the errors](figures/line.en.svg)

*The blue points are the real flats. The red segments are the errors: the vertical distance between the price and the line.*

### Which line is best?

For every flat there is an error, $y - \hat{y}$. Some are positive, others negative: adding them up would cancel them out. So we square them and take the mean. That is the **mean squared error** (MSE):

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

Squaring has another effect: an error twice as large weighs four times as much. So the model prefers many small errors to one huge one.

If you change the slope and look at the MSE, you get a parabola. It has a single lowest point, so there is **only one best line**, with no local minima to get stuck in.

![The error as the slope changes](figures/bowl.en.svg)

*Too flat or too steep, the line is more wrong. The minimum is in one place only.*

At the lowest point the derivative is zero. Working it out gives a direct formula, with no gradient descent:

$$
w = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sum_i (x_i - \bar{x})^2}
\qquad
b = \bar{y} - w\,\bar{x}
$$

$\bar{x}$ and $\bar{y}$ are the means. You have already seen the numerator in correlation: it measures how much $x$ and $y$ rise together. The denominator brings it back to the right unit, thousands of euros per square metre.

### Several columns together

A flat is not only square metres. With three features the model becomes:

$$
\hat{y} = b + w_1 \cdot \text{area} + w_2 \cdot \text{age} + w_3 \cdot \text{floor}
$$

It is a dot product plus a number. If you put all the flats in a matrix $X$, one row per flat, and add a column of 1s for the intercept, all the predictions fit in one line: $\hat{y} = Xw$.

Here too there is a formula for the minimum, the **normal equations**:

$$
X^\top X\, w = X^\top y
$$

It is a system of equations, like the ones you solved in the linear algebra lesson. There is also a picture that helps: $\hat{y}$ is the **projection** of $y$ onto the space of the columns, the closest point to $y$ that can be reached by combining them. NumPy does the work with `np.linalg.lstsq` (*least squares*).

### Did it go well? Compared with what?

Measuring the model on the same data it learned from is like testing a student on exercises they have already seen corrected. So we set aside some flats that it never sees while learning:

- the **training set** is for learning;
- the **test set** is for the final check.

On the test set people usually compute the square root of the MSE, called **RMSE**, because it goes back to euros instead of squared euros. Then you need a comparison. The simplest baseline always answers with the mean price. From here comes $R^2$ ("R squared"):

$$
R^2 = 1 - \frac{\text{MSE of the model}}{\text{MSE of always answering the mean}}
$$

It is 1 if the model is perfect and 0 if it is no better than the mean. It can also be negative: that means it does worse than the mean, and it happens more often than you would think.

### Residuals: the error has something to tell you

A **residual** is the error on a single flat. After the first model do not look only at the average: plot them, first against one feature and then against another.

![The residuals draw a U](figures/residuals.en.svg)

*Each point is a flat, orange is the mean per age band. New flats and period ones are worth more than predicted.*

If the model had captured everything, the points would be scattered around zero with no pattern. Here there is a U instead: very new and very old flats are worth more than the model says, middle-aged ones less. A line cannot bend, so on its own it will never get there.

The solution is surprising: add a column with **the age squared**. The model is still a weighted sum, so it is still linear *in the weights*, but the curve it draws can be a parabola. It is the first example of **feature engineering**, to which we will devote a whole lesson.

| Shape of the residuals | What it means | What to try |
|---|---|---|
| A cloud with no shape | The model captured what it could | Stop, or look for new data |
| A curve | The relationship is not straight | The square or the logarithm of a feature |
| A fan that opens up | The error grows with the value | Predict the logarithm of the target |
| One point very far away | An outlier | Check that record, by hand |

### Twin columns

Suppose the table contains both square metres and square feet. They say the same thing. How much credit goes to each? Half and half, all to the first, or 500 to the first and −433 to the second: the prediction hardly changes, so the data cannot choose. This problem is called **collinearity**.

![The weights of two twin columns](figures/twins.en.svg)

*Three different groups of 40 flats. Without a penalty the weights change every time, even in sign. With ridge they stay put.*

### Keeping the weights in check

The remedy is to add to the loss a **penalty** for large weights. It is called **regularisation**, and it comes in two versions:

$$
\text{ridge: } \text{MSE} + \lambda \sum_j w_j^2
\qquad\qquad
\text{lasso: } \text{MSE} + \lambda \sum_j |w_j|
$$

$\lambda$ is read "lambda" and is a number you choose: the larger it is, the more the model is held back. With 0 you are back to the original model. The intercept is not penalised, because it only depends on the general level of prices.

![How ridge and lasso change a weight](figures/shrink.en.svg)

*Horizontally the weight you would get without a penalty, vertically the one that is left.*

- **Ridge** divides all the weights by a factor: they get smaller, never zero.
- **Lasso** subtracts a fixed amount: the small ones reach zero and stay there. In practice it picks the features by itself.

Both compare weights with each other, so the columns must have the **same scale**. If you measure the area in square centimetres, its weight becomes tiny and the penalty does not touch it. That is why you standardise first, as you saw in the statistics lesson.

### When the model learns by heart

Regularisation also helps with a second problem. If you add area², area³ and so on up to the ninth power, the curve can bend as much as it likes.

![A straight line and a degree 9 curve](figures/degree.en.svg)

*The red curve is less wrong on the 15 known points, but between one point and the next it does nonsense.*

With 15 flats and 9 powers the model chases the noise too: the slightly higher price of one flat, the slightly lower price of another. On known data it improves, on new data it collapses. That is **overfitting**. The opposite problem, a model too rigid to capture the real shape, is **underfitting**: it is what was happening with age before we added the square.

## Build it

### Step 1: the line, with the formula

`dx` and `dy` are the distances from the mean. The rest is the formula above, written in NumPy.

```python
import numpy as np

size = np.array([40, 60, 70, 90, 120])                     # square metres
price = np.array([130, 135, 200, 200, 285])                # thousands of euros

dx, dy = size - size.mean(), price - price.mean()
slope = (dx * dy).sum() / (dx ** 2).sum()
intercept = price.mean() - slope * size.mean()
print(f"price = {intercept:.1f} + {slope:.2f} * size")
print("predictions", (intercept + slope * size).round(0))
print("errors     ", (price - intercept - slope * size).round(0))
print(f"a flat of 80 square metres: {intercept + slope * 80:.0f} thousand euros")
```
```text
price = 40.9 + 1.96 * size
predictions [119. 159. 178. 217. 276.]
errors      [ 11. -24.  22. -17.   9.]
a flat of 80 square metres: 198 thousand euros
```

Each extra square metre is worth 1,960 euros. The intercept, 40.9, would be the price of a flat of zero square metres: it has no real meaning, it only sets the line at the right height.

### Step 2: trying other lines

If the formula is right, any other line must have a larger error.

```python
def mse(a, b):
    return ((price - a - b * size) ** 2).mean()            # a: intercept, b: slope

for a, b in [(100, 1.0), (30, 2.0), (30, 2.5), (intercept, slope)]:
    print(f"intercept {a:5.1f}, slope {b:.2f}: mean squared error {mse(a, b):7.1f}")
```
```text
intercept 100.0, slope 1.00: mean squared error  1190.0
intercept  30.0, slope 2.00: mean squared error   370.0
intercept  30.0, slope 2.50: mean squared error  1420.0
intercept  40.9, slope 1.96: mean squared error   304.9
```

### Step 3: three hundred flats and three features

We create fake data, so we know the truth: the price depends on the area, on the floor and on the age in a curved way. The model does not know it.

`np.c_[...]` puts columns side by side. `w[1:]` takes all the weights except the first, the intercept.

```python
rng = np.random.default_rng(3)
n = 300
area = rng.uniform(35, 160, n)
age = rng.uniform(0, 80, n)                                # years since it was built
floor = rng.integers(0, 7, n)
value = 40 + 2.1 * area + 3 * floor + 0.045 * (age - 40) ** 2 + rng.normal(0, 12, n)

train, test = np.arange(n) < 200, np.arange(n) >= 200      # 200 flats to learn, 100 to check
rmse = lambda errors: np.sqrt((errors ** 2).mean())

def fit(X, y):
    Z = np.c_[np.ones(len(X)), X]                          # a column of ones gives the intercept
    return np.linalg.lstsq(Z, y, rcond=None)[0]

def predict(w, X): return w[0] + X @ w[1:]

X = np.c_[area, age, floor]
w = fit(X[train], value[train])
print("intercept, area, age, floor:", w.round(2))
print(f"always the mean: error {rmse(value[test] - value[train].mean()):.1f}")
err = rmse(value[test] - predict(w, X[test]))
r2 = 1 - err ** 2 / rmse(value[test] - value[train].mean()) ** 2
print(f"linear model:    error {err:.1f}, R2 {r2:.3f}")
```
```text
intercept, area, age, floor: [70.08  2.08 -0.15  3.3 ]
always the mean: error 80.2
linear model:    error 24.5, R2 0.906
```

The model is off by 24,500 euros, against 80,200 for always answering the mean. $R^2$ is 0.906: it looks great. Many people would stop here.

But look at the weight of age: −0.15, that is 150 euros less per year. According to the model, age hardly matters.

### Step 4: asking the errors

We split the flats into age bands and compute the mean error of each. A model that had captured the effect of age would give about zero everywhere.

```python
residuals = value[train] - predict(w, X[train])
for low in (0, 16, 32, 48, 64):
    group = (age[train] >= low) & (age[train] < low + 16)
    print(f"age {low:2d}-{low + 16}: average error {residuals[group].mean():+6.1f}")

X2 = np.c_[area, age, floor, age ** 2]                     # one more column: the age squared
w2 = fit(X2[train], value[train])
print(f"with age squared: error {rmse(value[test] - predict(w2, X2[test])):.1f}")
```
```text
age  0-16: average error  +22.5
age 16-32: average error  -15.8
age 32-48: average error  -22.1
age 48-64: average error  -13.1
age 64-80: average error  +31.2
with age squared: error 12.5
```

New flats are worth 22,500 euros more than predicted, middle-aged ones 22,100 less. Age matters a great deal, but the way down and the way up were cancelling each other out.

With a single extra column the error is halved, from 24.5 to 12.5. That is almost the lowest possible, because the data contain noise of 12. We did not change model: we **listened to the errors**.

### Step 5: two twin columns

`ridge` standardises the columns, then solves the normal equations with one addition: `strength * np.eye(...)` adds λ on the diagonal. `np.eye` is the identity matrix.

```python
def ridge(X, y, strength):
    mean, sd = X.mean(0), X.std(0)
    Z = (X - mean) / sd                                    # same scale for all columns
    A = Z.T @ Z + strength * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return w, lambda new: y.mean() + (new - mean) / sd @ w

feet = area * 10.76 + rng.normal(0, 3, n)                  # the same area, in square feet
twins = np.c_[area, feet]
for strength in (0, 5):
    print(f"strength {strength}")
    for k in range(3):                                     # three different groups of 40 flats
        rows = np.arange(40) + 40 * k
        w_, _ = ridge(twins[rows], value[rows], strength)
        print(f"   group {k + 1}: weights {w_.round(0)}")
```
```text
strength 0
   group 1: weights [-369.  440.]
   group 2: weights [152. -82.]
   group 3: weights [ 260. -197.]
strength 5
   group 1: weights [33. 34.]
   group 2: weights [33. 33.]
   group 3: weights [30. 29.]
```

Without a penalty, three groups of flats from the same market give completely different weights. If you read −369 in the first group, you would conclude that a larger flat is worth less. With ridge the weights are about 33 and 33, stable and sensible.

Note that the two always add up to something between 60 and 71: the prediction was good even before. It was the *explanations* that were not.

### Step 6: learning by heart

Now the truth is a straight line, but we let the model use up to nine powers. It learns from 15 flats and we check it on 100 new ones.

```python
few = np.arange(15)                                        # only 15 flats to learn from
centred = (area - 97) / 63                                 # between -1 and 1
powers = lambda d: np.stack([centred ** k for k in range(1, d + 1)], axis=1)
simple = 40 + 2.1 * area + rng.normal(0, 20, n)            # the truth is a straight line

for degree, strength in [(1, 0), (3, 0), (9, 0), (9, 1)]:
    P = powers(degree)
    _, f = ridge(P[few], simple[few], strength)
    known, new = rmse(simple[few] - f(P[few])), rmse(simple[test] - f(P[test]))
    print(f"degree {degree}, strength {strength}: "
          f"error on the 15 flats {known:4.1f}, on new ones {new:7.1f}")
```
```text
degree 1, strength 0: error on the 15 flats 11.8, on new ones    22.5
degree 3, strength 0: error on the 15 flats 11.6, on new ones    25.8
degree 9, strength 0: error on the 15 flats  7.4, on new ones 24132.1
degree 9, strength 1: error on the 15 flats 12.5, on new ones    28.1
```

Read the third row. The error on the known flats is the lowest, 7.4. On new ones it is 24,132, that is 24 million euros. If you had looked only at the first column, you would have chosen exactly this model.

With a small penalty, the same nine powers go back to an error of 28. The model *can* bend, but bending has a price, so it only does it when needed.

### Step 7: lasso cleans up

We add eight columns of random numbers. `lasso` updates one weight at a time: it computes how much that column explains of the remaining errors (`c`), then subtracts `strength`. If the result falls below zero, the weight becomes zero.

```python
def lasso(X, y, strength, rounds=200):
    Z, r = (X - X.mean(0)) / X.std(0), y - y.mean()
    w = np.zeros(Z.shape[1])
    for _ in range(rounds):
        for j in range(len(w)):                            # one weight at a time
            r += Z[:, j] * w[j]                            # errors without column j
            c = (Z[:, j] * r).mean()
            w[j] = np.sign(c) * max(abs(c) - strength, 0)  # small ones become exactly 0
            r -= Z[:, j] * w[j]
    return w

useless = rng.normal(size=(n, 8))                          # 8 columns of pure noise
many = np.c_[X2[:, :3], useless]
print("ridge", ridge(many[train], value[train], 5)[0].round(1))
print("lasso", lasso(many[train], value[train], 3).round(1))
```
```text
ridge [68.  -3.3  6.3  0.4 -0.2  0.8 -0.4  1.1  0.2 -1.3 -0.8]
lasso [66.5 -0.1  3.5  0.   0.   0.  -0.   0.   0.  -0.  -0. ]
```

Ridge keeps all eleven columns, with small weights on the noise. Lasso zeroes the eight useless ones and keeps area and floor.

But look at the second number: lasso has almost erased **age**, which matters a lot. Here we gave it age without the square, and in that form it looks useless. Lasso chooses among the columns you give it: it cannot invent the right one.

Run it: `python learn.py run 11`.

## In production

### With scikit-learn

At work you will use **scikit-learn**, the most widely used library for classic machine learning. `make_pipeline` glues the standardisation to the model, so new data go through the same steps. `RidgeCV` tries several penalties by itself and keeps the best.

```python
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
model.fit(X_train, y_train)
print("R2 on the test set:", model.score(X_test, y_test))
print("chosen penalty:", model[-1].alpha_)
```

What we called λ here is called `alpha` in scikit-learn.

### Prices, salaries, sales: try the logarithm

Many quantities grow in proportion: a flat in the centre costs 30% more, not 30,000 euros more. In these cases predict the **logarithm** of the price and go back with the exponential at the end. The weights then read as percentages: 0.05 means about 5% more for each unit.

$$
\ln \hat{y} = b + w\,x \quad\Longrightarrow\quad \hat{y} = e^{b} \cdot e^{w x}
$$

One warning: going back gives you a value close to the *median*, not the mean. If you have to add up many predictions, for a budget say, the total will come out a little low.

### Saying how uncertain you are

"It is worth 198,000 euros" is less useful than "it is worth between 175,000 and 220,000". The simplest route is to look at the residuals on data never seen: if 90% of them lie between −23 and +22, add those two numbers to the prediction. An alternative is **quantile regression** (`QuantileRegressor`), which directly learns sentences like "in 90% of cases it will cost less than…".

### What to write in the report

1. The model's error, in a unit the reader understands: euros, minutes, pieces.
2. The error of at least one trivial baseline: the mean, or the last known value if you work with time.
3. The plot of the residuals against the two or three most important features.
4. The range in which the model holds: "flats between 35 and 160 square metres".

## Where it breaks

**You take a weight for a cause.** Flats with a fireplace cost more, but building one does not add 20,000 euros: fireplaces are often in homes that were already nice. The weight says what goes along with the price, not what makes it rise.

**You predict outside the range you have seen.** You learned from flats up to 160 square metres and ask for the price of a 600 square metre villa. The line answers without hesitating, but it is guessing.

**One wrong record moves everything.** A flat recorded at 2 million instead of 200,000 euros has a huge error, and squaring makes it gigantic. Look for outliers, or use the **Huber loss**, which stops squaring beyond a certain distance.

**You use ridge or lasso without standardising.** The penalty hits columns according to their unit of measurement, not their importance.

**You trust only $R^2$.** In step 3 it was 0.906 and the model was ignoring age. A high number does not replace the plot of the residuals.

**You choose the penalty by looking at the test set.** Then it is no longer a test: you used it to decide. To choose you need a third group of data, the validation set, which we will cover in the next module.

## Key terms

| Term | What it means |
|---|---|
| Feature | A piece of information the model uses to predict |
| Target | The value you want to predict |
| Weight (or coefficient) | How much the prediction changes if the feature goes up by 1 |
| Intercept | The starting point, when all the features are zero |
| MSE | The mean of the squared errors |
| RMSE | The square root of the MSE, in the same unit as the target |
| R² | How much the model improves on always answering the mean |
| Baseline | A simple result to beat |
| Training set and test set | The data for learning and those for the final check |
| Residual | True value minus prediction, for a single example |
| Collinearity | Two or more columns that say almost the same thing |
| Regularisation | A penalty that discourages large weights |
| Ridge | Penalty on the squares: shrinks all the weights |
| Lasso | Penalty on the absolute values: brings useless weights to zero |
| Overfitting | The model learns the noise too and is wrong on new data |
| Underfitting | The model is too rigid to capture the shape of the data |

## Exercise: Choosing the right penalty

How strong should the ridge penalty be? To find out, leave out one flat at a time, predict it with the model trained on the others and measure the error. This is called **leave-one-out**.

- **`fit`** computes the weights with the normal equations plus the penalty. The first column is made of 1s and its penalty is zero. *Hint: `np.linalg.solve(Z.T @ Z + P, Z.T @ y)`, where `P` is a matrix with the penalties on the diagonal.*
- **`loo_errors`** computes the errors of all the left-out flats without training `n` models. One model is enough: the error on the left-out flat is its residual divided by `1 - h`, where `h` says how much that flat pulls the line towards itself. *Hint: the `h` values are the diagonal of the matrix `H` described in the docstring.*
- **`choose_ridge`** tries the proposed penalties and returns the one with the lowest mean squared error.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 11
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Take three points: (1, 2), (2, 3), (3, 7). Compute slope and intercept with pen and paper, then check with step 1. *Hint: the means are 2 and 4.*
2. **One wrong record.** In step 1 change the last price from 285 to 2,850. How much is a square metre worth now? What do you conclude about outliers? *Hint: look at the errors of the other four flats too.*
3. **How much penalty?** In step 6 try, for degree 9, the penalties 0.001, 0.1, 1, 10 and 1,000. Plot the error on the new flats. *Hint: it is U-shaped, with overfitting on one side and underfitting on the other.*
4. **Real data.** Load `fetch_california_housing` from `sklearn.datasets`, build a baseline and a linear model, then look at the residuals against every column. *Hint: latitude and longitude, taken alone, do not have a straight effect.*

**Done when** you have improved the first model by at least 10% and every column you added comes from a residual plot you can show.

## Check your understanding

**1. Your model is wrong by 24,000 euros on average. Is that a good result?**

- **A.** Yes, it is a small error
- **B.** You cannot tell without a comparison, for example with always answering the mean
- **C.** No, a model must be off by less than 1,000 euros

<details>
<summary>Answer</summary>

**B.** An error only means something next to a baseline. Here always answering the mean was off by 80,000 euros, so 24,000 is a big step forward.

</details>

**2. You plot the errors and see that they draw a U. What are they telling you?**

- **A.** That the model is missing something, such as a squared column
- **B.** That the model is perfect
- **C.** That the data are wrong

<details>
<summary>Answer</summary>

**A.** If the model had captured everything, the errors would be scattered with no shape. A recognisable shape is information it has not used yet.

</details>

**3. Two columns say almost the same thing and their weights are −369 and +440. What do you try?**

- **A.** Use more decimals
- **B.** Divide the price by a thousand
- **C.** Drop one of the two columns, or use ridge

<details>
<summary>Answer</summary>

**C.** The data cannot split the credit between two twins. Ridge picks the solution with the smallest weights, about half each.

</details>

**4. A degree 9 curve passes very close to the 15 known points, but is far off on new flats. What is this problem called?**

- **A.** Underfitting
- **B.** Overfitting
- **C.** Standardisation

<details>
<summary>Answer</summary>

**B.** It also learned the noise in those 15 points. To notice, you need data the model has never seen.

</details>

**5. What can lasso do that ridge does not?**

- **A.** Bring some weights to exactly zero
- **B.** Work without data
- **C.** Predict categories

<details>
<summary>Answer</summary>

**A.** Lasso subtracts a fixed amount from every weight, so the small ones disappear. Ridge shrinks them all in proportion, but never to zero.

</details>

## Go deeper

- [An Introduction to Statistical Learning (free book)](https://www.statlearning.com/)
- [scikit-learn: Linear models](https://scikit-learn.org/stable/modules/linear_model.html)
- [MLU-Explain: Linear Regression](https://mlu-explain.github.io/linear-regression/)

---

[← 10. The ways of learning: a map of machine learning](../10-learning-types/README.md) &nbsp;·&nbsp; [12. Logistic regression: from probability to decision →](../12-logistic-regression/README.md)
