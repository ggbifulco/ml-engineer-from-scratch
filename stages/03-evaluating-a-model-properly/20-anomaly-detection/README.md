[ML Engineer from scratch](../../../README.md) / [Evaluating a model properly](../README.md)

# Anomaly detection: finding what should not be there

A pump breaks down twice a year, so there are hardly any faults to show a model. You learn to recognise the odd by knowing the normal well: robust thresholds, Mahalanobis, isolation forest, LOF and autoencoder, all tested on the same four faults.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/20-anomaly-detection/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/anomaly-detection)

## Why you need it

In a soft drinks factory there is a pump. If it stops, everything stops, and every hour costs thousands of euros. You have two years of measurements, one an hour: vibration, speed, power, temperature. They ask you: "Can you warn us **before** it breaks?"

The natural idea is to train a classifier, "about to break" or "all fine". But in two years the pump has broken four times. Four examples, all different: a blocked pipe, a leak, air in the circuit, a stuck regulator. The fifth fault will be different again, and no classifier can recognise something it has never been shown.

So you turn the question around. You have four faults, but seventeen thousand **normal** hours. You learn very well how the pump behaves when it is healthy, and you flag everything that does not look like that. It is called **anomaly detection**.

It is the same problem as in many other jobs: cloned credit cards, suspicious logins to a network, defective parts, broken sensors, typing errors in the accounts. In this lesson:

- you build several detectors, from the simplest to the most elaborate, and test them on the same four faults;
- you look for anomalies in a time series, where **when** something happens matters too;
- you face the hardest part, which is not the model: how many alarms the people receiving them can bear.

You need statistics, PCA, decision trees and the lesson on metrics.

## How it works

### Three kinds of anomaly

"Odd" means at least three different things, and each is looked for in a different way.

![Three kinds of anomaly](figures/kinds.en.svg)

*The point, or stretch, out of place is in red.*

- **Point**: a value that is absurd in itself. The temperature reads 400 degrees.
- **Contextual**: a normal value at the wrong moment. 50 degrees is fine in mid-morning, not at three at night.
- **Collective**: each value on its own is fine, it is the whole that is impossible. The sensor repeats the same number for twelve hours.

### The fault that hides itself

The most obvious method is the **z-score** from the statistics lesson: how many standard deviations is a value from the mean? Above 3, alarm. But look at ten pumps, two of which vibrate four times more than the others:

![The faults themselves widen the normal band, and hide in it](figures/masking.en.svg)

*The broken pumps are in red, the healthy ones in blue.*

The two broken values raised the mean from 2.15 to 3.65 and the deviation from 0.15 to 3. With these numbers the worst value, 9.8, is only $(9.8 - 3.65) / 3 = 2$ deviations away: no alarm. It is called **masking**.

The cure is to use measures that a few extreme values cannot move. Instead of the mean, the **median**: the value in the middle when you line them up. Instead of the deviation, the **MAD** (*median absolute deviation*): the median of the distances from the median.

$$
z_{\text{robust}} = 0.6745 \cdot \frac{x - \text{median}}{\text{MAD}}
$$

The number 0.6745 only serves to make the scale comparable with that of the z-score, when the data are bell-shaped. In the example the median is 2.2 and the MAD 0.15, so 9.8 gets $0.6745 \cdot 7.6 / 0.15 = 34$. Impossible to miss.

### When the combination is odd

The power a pump draws grows with the **cube** of its speed: if it turns twice as fast, it draws eight times as much. Ours works in two regimes, slow at night and fast by day. Here are the normal hours and four faults:

![Normal hours, four faults and the border drawn by Mahalanobis](figures/pump.en.svg)

*Each blue point is an hour of work. Taken one column at a time, the four faults have normal values.*

- **blocked**: it draws too much for the speed it runs at;
- **leak**: the same, but in the slow regime;
- **air inside**: it draws too little;
- **between speeds**: the power is right, but the pump should go through that point in a few seconds, not stay there for an hour.

None of these values is unusual on its own. The **Mahalanobis distance** is a z-score that takes into account the links between the columns:

$$
d(x) = \sqrt{(x - \mu)^\top\, \Sigma^{-1}\, (x - \mu)}
$$

- $\mu$ is the vector of the means;
- $\Sigma$ is the **covariance matrix**: on the diagonal there are the variances, off the diagonal how much two columns move together;
- $\Sigma^{-1}$ is its inverse, which plays the part of "dividing by the deviation".

The result is a border shaped like an ellipse, stretched in the direction in which the data usually move. It is a big step forward, with a limit you can see in the drawing: one ellipse cannot describe two groups, and the hour spent between speeds falls inside it.

### Isolating instead of describing

The **isolation forest** turns the reasoning around. It does not describe the normal: it tries to **isolate** each point with random cuts. Choose a random column, a random value, split, and carry on from the side where the point is.

![Random cuts isolate the odd point in very few moves](figures/cuts.en.svg)

*Each line is a cut chosen at random.*

Whoever is in the middle of the crowd needs many cuts, whoever stands apart is alone at once. A single tree is a matter of chance, so you make hundreds and take the average:

$$
\text{score}(x) = 2^{-\frac{\text{average cuts to isolate } x}{c(n)}}
$$

$c(n)$ is the number of cuts expected for an ordinary point among $n$. With $n = 256$ it is about 10.2. A point isolated in 10.2 cuts gets $2^{-1} = 0.5$, that is, "normal". One isolated in 2 cuts gets $0.87$, very close to 1.

People like it because it is very fast, needs no standardisation and copes with hundreds of columns. But each cut looks at **a single column**, and you will soon see what that entails.

### How empty it is around me

**LOF** (*local outlier factor*) compares density. For each point it measures how close its neighbours are, then asks them the same question:

$$
\text{LOF}(x) = \frac{\text{average density around the neighbours of } x}{\text{density around } x}
$$

If it is about 1, the point lives in an area as crowded as that of its neighbours. If it is 3, the crowd around them is three times the crowd around it. The important word is *local*: living 1 km from your next-door neighbour is normal in the countryside and very odd in a city centre.

### Compressing and rebuilding

In the PCA lesson you used the **reconstruction error**: reduce the data to a few numbers, go back and see who is rebuilt badly. But PCA only knows straight relationships.

An **autoencoder** does the same with a neural network, like the small one you built in the lesson on backpropagation. It receives the row, squeezes it through a bottleneck, for example a single number, and has to give it back unchanged:

$$
\text{error}(x) = \lVert x - \text{reconstruction}(x) \rVert^2
$$

The bottleneck forces it to discover the rule that links the columns, here "power depends on speed". Curves are no problem. Whoever breaks the rule is rebuilt badly. It is self-supervised learning: the right answer is the input itself.

### Counting before celebrating

Suppose there is one fault every thousand hours, and the detector finds 9 out of 10, with false alarms in only 1% of the normal hours. It sounds excellent. Over 100,000 hours:

- real faults: 100, found 90;
- normal hours: 99,900, false alarms 999.

Out of 1,089 alarms, 90 are real: **one in twelve**. It is Bayes' theorem, the same trap as the medical test in the probability lesson. When the event is rare, the base rate is in charge.

## Build it

### Step 1: two thresholds compared

Ten identical pumps, ten vibration readings. The last two are broken.

```python
import numpy as np
rng = np.random.default_rng(0)

vibration = np.array([2.1, 2.3, 1.9, 2.2, 2.0, 2.4, 2.1, 2.2, 9.5, 9.8])   # mm/s, last two: broken
def z_score(x): return (x - x.mean()) / x.std()
def robust_z(x):                                           # median and MAD instead of mean and std
    middle = np.median(x)
    return 0.6745 * (x - middle) / np.median(np.abs(x - middle))

print("mean", vibration.mean().round(2), " standard deviation", vibration.std().round(2))
print("z-score  ", z_score(vibration).round(1))
print("robust z ", robust_z(vibration).round(1))
```
```text
mean 3.65  standard deviation 3.0
z-score   [-0.5 -0.4 -0.6 -0.5 -0.5 -0.4 -0.5 -0.5  1.9  2. ]
robust z  [-0.4  0.4 -1.3  0.  -0.9  0.9 -0.4  0.  32.8 34.2]
```

The z-score of the broken pumps is 2, below the threshold of 3. The robust one is 34. The healthy pumps, in both cases, set nothing off.

### Step 2: speed and power together

`pump` generates the hours of normal work. To compare methods with different scales you need a common yardstick: `report` divides each score by the value exceeded by one normal hour in a hundred. Above 1 the alarm goes off, marked with an asterisk. The hours used to set the limit (`check`) are different from those used to learn (`X`).

```python
def pump(hours):
    """Speed (thousand rpm) and power (kW), which grows with the cube. Slow at night."""
    day = rng.random(hours) < 0.7
    speed = np.where(day, rng.normal(2.8, 0.12, hours), rng.normal(1.4, 0.12, hours))
    return np.c_[speed, 0.5 * speed ** 3 + rng.normal(0, 0.35, hours)]

X, check = pump(2000), pump(1000)                          # normal hours: to learn, to set limits
faults = np.array([[2.8, 14.5], [1.5, 5.0], [2.9, 9.0], [2.1, 4.6]])
names = ["blocked", "leak", "air inside", "between speeds"]

def report(method, score):                                 # 1.0 = the limit passed by 1 hour in 100
    limit = np.quantile(score(check), 0.99)
    print(f"{method:22s}", *[f"{n} {v / limit:.1f}" + ("* " if v > limit else "  ")
                             for n, v in zip(names, score(faults))])

mean, std, C_inv = X.mean(0), X.std(0), np.linalg.inv(np.cov(X.T))
def one_at_a_time(A): return np.abs((A - mean) / std).max(1)             # the worst column
def mahalanobis(A): return np.sqrt(np.einsum("ij,jk,ik->i", A - mean, C_inv, A - mean))

report("one column at a time", one_at_a_time)
report("Mahalanobis", mahalanobis)
```
```text
one column at a time   blocked 0.7   leak 0.7   air inside 0.4   between speeds 0.4
Mahalanobis            blocked 1.7*  leak 1.6*  air inside 1.4*  between speeds 0.8
```

One column at a time finds nothing: 0.7 is far from the limit. Mahalanobis finds the three faults in which the power does not match the speed. It misses the one between speeds, as expected.

### Step 3: isolation forest

`grow` builds a tree of random cuts, `path` counts how many are needed to isolate a point. When a branch stops early, because it has reached the maximum depth, `c(n)` is added: the cuts that would have been needed on average for the points left.

Each tree sees only 256 hours. It is not a compromise for speed: with few points, the anomalies are less covered by the crowd.

```python
def c(n):                                                  # average path in a tree with n points
    return 2 * (np.log(n - 1) + 0.5772) - 2 * (n - 1) / n if n > 2 else float(n == 2)

def grow(A, depth, limit):
    if depth == limit or len(A) < 2: return len(A)         # a leaf: how many points are left
    j = rng.integers(A.shape[1])                           # a random column...
    cut = rng.uniform(A[:, j].min(), A[:, j].max())        # ...cut at a random place
    left = A[:, j] < cut
    return j, cut, grow(A[left], depth + 1, limit), grow(A[~left], depth + 1, limit)

def path(tree, x, depth=0):                                # how many cuts to be left alone
    if not isinstance(tree, tuple): return depth + c(tree)
    j, cut, left, right = tree
    return path(left if x[j] < cut else right, x, depth + 1)

def isolation_forest(X, trees=200, sample=256):
    limit = int(np.ceil(np.log2(sample)))
    forest = [grow(X[rng.choice(len(X), sample, replace=False)], 0, limit) for _ in range(trees)]
    def score(A):
        paths = np.array([[path(tree, x) for tree in forest] for x in A])
        return 2 ** (-paths.mean(1) / c(sample))
    return score

report("isolation forest", isolation_forest(X))
excess = lambda A: np.c_[A[:, 0], A[:, 1] - 0.5 * A[:, 0] ** 3]          # measured minus expected
smarter = isolation_forest(excess(np.r_[X, faults]))       # and the faults are among the data
report("  on speed and excess", lambda A: smarter(excess(A)))
```
```text
isolation forest       blocked 0.9   leak 0.9   air inside 0.8   between speeds 1.0
  on speed and excess  blocked 1.1*  leak 1.1*  air inside 1.1*  between speeds 0.9
```

First line: **no faults found**. It is one of the most recommended methods there are, and here it fails. You have already read why: each cut looks at a single column, while our faults are odd only in **combination**.

The remedy is not a more powerful algorithm, it is a better column. Whoever knows pumps knows how much power to expect at each speed, and the column "measured minus expected" makes the blockage visible with a single cut. In the second trial we also left the faults in the data, which is normal when nobody has cleaned them: this method was born to look for them in there. Result: three out of four, though only just.

### Step 4: LOF

`nearest` finds the neighbours, `density` is one divided by the average distance from them. There is a detail inside `density`: no distance can go below `reach`, the radius that holds the neighbour's own 30 neighbours. It prevents two almost coinciding points from giving an infinite density.

```python
def lof(X, k=30):
    """Local outlier factor: how much emptier it is around me than around my neighbours"""
    Z = (X - mean) / std
    def nearest(A, skip):                                  # skip=1: do not count the point itself
        d = np.sqrt(((A[:, None] - Z[None]) ** 2).sum(-1))
        i = np.argsort(d, axis=1)[:, skip:k + skip]
        return i, np.take_along_axis(d, i, axis=1)
    _, d = nearest(Z, 1)
    reach = d[:, -1]                                       # how far each point's k-th neighbour is
    def density(i, d): return 1 / np.maximum(d, reach[i]).mean(1)
    crowd = density(*nearest(Z, 1))
    def score(A):
        i, d = nearest((A - mean) / std, 0)
        return crowd[i].mean(1) / density(i, d)
    return score

report("LOF", lof(X))
```
```text
LOF                    blocked 2.9*  leak 3.2*  air inside 3.4*  between speeds 3.3*
```

Four out of four, and by a wide margin. LOF makes no assumption about the shape of the data: it only needs to know that usually there is nobody at that point. The price is that every new hour has to be compared with the whole archive.

### Step 5: autoencoder

We use `MLPRegressor` from scikit-learn, a ready-made neural network. The answer to learn is the input itself. `(16, 1, 16)` are the neurons of the three layers: wide, then the bottleneck, then wide again. For comparison there is a version without curves, which is equivalent to PCA.

```python
from sklearn.neural_network import MLPRegressor

def rebuild_error(layers, shape):
    Z = lambda A: (A - mean) / std
    net = MLPRegressor(hidden_layer_sizes=layers, activation=shape, solver="lbfgs",
                       max_iter=3000, random_state=0)
    net.fit(Z(X), Z(X))                                    # the answer is the input itself
    return lambda A: ((net.predict(Z(A)) - Z(A)) ** 2).sum(1)

report("straight, like PCA", rebuild_error((1,), "identity"))
report("autoencoder", rebuild_error((16, 1, 16), "tanh"))
```
```text
straight, like PCA     blocked 4.2*  leak 3.5*  air inside 2.9*  between speeds 0.9
autoencoder            blocked 6.9*  leak 20.8*  air inside 6.6*  between speeds 0.1
```

The autoencoder protests much louder: 6.9 times the limit for the blockage, 20.8 for the leak. It has learned the curve, so in normal hours it makes very small mistakes.

But on the last fault it gives 0.1: "perfectly normal". From its point of view it is right. Between speeds the power is the correct one, and it knows **the rule**, not **the frequency**. It does not know that nobody ever goes there.

![Who finds which fault](figures/methods.en.svg)

*Faults that pass the threshold of 1 false alarm every 100 hours.*

This table sums up the lesson. LOF wins here, on other data it will lose. There is no best method: there are **different questions**, and it often pays to ask two.

### Step 6: anomalies in time

Sixty days of temperature, rising by day and falling at night. We hid two problems: at 3 o'clock on day 50 a mid-morning value, and on day 55 a sensor stuck for twelve hours.

The idea is the one from the time series lesson: first remove the predictable part, then look at the **remainder**. Here the prediction is the median of the same hour over the first 45 days.

```python
hours = np.arange(24 * 60)                                 # sixty days, one value an hour
daily = 45 + 12 * np.sin(2 * np.pi * (hours % 24 - 9) / 24)              # degrees: hot by day
temp = daily + rng.normal(0, 1.0, len(hours))
temp[24 * 50 + 3] = 50                                     # at 3 in the morning, as warm as at 10
temp[24 * 55:24 * 55 + 12] = temp[24 * 55]                 # the sensor is stuck for 12 hours

table = temp.reshape(60, 24)
residual = (table - np.median(table[:45], axis=0)).ravel()               # same hour, past days
width = 1.4826 * np.median(np.abs(residual[:24 * 45]))     # the MAD, on the scale of a deviation
moving = np.array([temp[max(0, t - 5):t + 1].std() for t in hours])      # how much, in six hours
unusual = np.flatnonzero(np.abs(residual) > 5 * width)
still = np.flatnonzero((moving < 0.1) & (hours > 5))
print("plain z-score above 3  ", np.flatnonzero(np.abs(z_score(temp)) > 3))
print("far from the usual hour", unusual)
print("sensor too still       ", still)
```
```text
plain z-score above 3   []
far from the usual hour [1203 1328 1329 1330 1331]
sensor too still        [1325 1326 1327 1328 1329 1330 1331]
```

![The usual value for each hour, and the two anomalies](figures/series.en.svg)

*The green band is the normal range for that hour of the day.*

The plain threshold finds nothing, because it sees 50 degrees every day. The comparison with the same hour of the other days immediately finds hour 1203, that is, 3 o'clock on day 50.

The stuck sensor (hours 1320-1331) is sneakier. For the first eight hours the frozen value is credible, and the remainder only notices at the end. The check on **movement**, which looks for six almost motionless hours in a row, warns after just five. Always add it: sensors that get stuck are a very common fault, and a threshold on the value does not see them.

### Step 7: how many alarms?

Let us leave the pumps and simulate any detector, a fairly good one. There are 100,000 hours and 100 faults. The only thing we change is how many alarms a day we accept.

```python
n, broken = 100_000, 100                                   # one fault every thousand hours
truth = np.r_[np.ones(broken), np.zeros(n - broken)]
score = np.r_[rng.normal(3.2, 1.0, broken), rng.normal(0, 1.0, n - broken)]   # a good detector
order = np.argsort(-score)
print("alarms a day   threshold   real among alarms   faults found")
for per_day in (0.1, 0.5, 2, 10):
    k = int(per_day * n / 24)
    found = truth[order[:k]].sum()
    print(f"{per_day:12} {score[order[k]]:11.2f} {found / k:19.0%} {found / broken:14.0%}")
```
```text
alarms a day   threshold   real among alarms   faults found
         0.1        2.69                 16%            68%
         0.5        2.04                  4%            84%
           2        1.39                  1%            92%
          10        0.21                  0%           100%
```

![More alarms find a few more faults and a great deal more noise](figures/budget.en.svg)

*On the left, how many alarms a day are accepted. The real ones are in red.*

With one alarm every ten days you find 68 faults out of 100, and one alarm in six is real. Going up to two a day the faults found rise to 92, but now one alarm in a hundred is real. Those 24 extra faults cost almost eight thousand useless checks.

So the threshold is not chosen by looking at the model. You ask whoever receives the alarms: "how many can you **seriously** check in a day?", and start from there.

### Step 8: one phone call, not seven

A problem that lasts seven hours generates seven alarms. For the people at work it is **one** problem. `incidents` joins the ones close together.

```python
def incidents(alarms, gap=6):
    """Joins alarms less than `gap` hours apart: one phone call, not twelve"""
    out = []
    for t in alarms:
        if out and t - out[-1][1] < gap: out[-1][1] = t
        else: out.append([t, t])
    return out

alarms = np.union1d(unusual, still)
for start, end in incidents(alarms):
    print(f"day {start // 24}, from {start % 24}:00 to {end % 24}:00, alarms: {end - start + 1}")
```
```text
day 50, from 3:00 to 3:00, alarms: 1
day 55, from 5:00 to 11:00, alarms: 7
```

A few lines of code worth more than many models: eight alarms have become two messages, with a start and an end.

Run it: `python learn.py run 20`.

## In production

### With scikit-learn

The methods of the lesson are ready-made, and there is one more: the **one-class SVM**. It is the SVM from the lesson on the ways of learning, but with a single group: it draws a border around the normal data.

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

detectors = {
    "isolation forest": IsolationForest(n_estimators=300, random_state=0),
    "LOF": LocalOutlierFactor(n_neighbors=30, novelty=True),   # novelty: for judging new rows
    "one-class SVM": OneClassSVM(nu=0.01, gamma=5),            # nu: share allowed outside
}
for name, detector in detectors.items():
    model = make_pipeline(StandardScaler(), detector).fit(X)
    limit = np.quantile(model.score_samples(check), 0.01)      # here LOW scores are the odd ones
    print(name, model.score_samples(faults) < limit)
```

Mind the sign: in scikit-learn it is the **low** score that means odd. If you forget, you flag precisely the most normal hours.

### Which one to choose

| Method | When | Limit |
|---|---|---|
| **Robust threshold** | One column, first attempt | Does not see combinations |
| **Mahalanobis** | Few columns, a single group | Only sees ellipses |
| **Isolation forest** | Many columns, many data | One cut, one column: help it with features that express the links |
| **LOF** | Groups with different densities | Slow with many data, sensitive to scale |
| **One-class SVM** | Clean data, curved borders | Slow beyond a few tens of thousands of rows |
| **Autoencoder** | Images, sounds, many linked columns | Must be trained well, and may learn to rebuild the anomalies too |

### Are the starting data clean?

It changes everything, and the two cases have different names. If the data already contain anomalies it is called **outlier detection**, and you need a method that can bear them: robust thresholds, isolation forest. If you only have hours that are certainly normal it is called **novelty detection**, and autoencoders and one-class SVMs are fine too.

When in doubt remove the periods close to known faults and maintenance. An autoencoder that has seen too many broken pumps learns to rebuild those well too.

### An alarm must explain itself

"Score 0.71" does not help the person holding the spanner. Write **which** column contributed most and how far it is from the usual: "at 2 pm it draws 14.5 kW, at this speed it usually draws 11". With the autoencoder you only have to look at the error column by column.

### From alarms to labels

Put two buttons next to each alarm: **real problem** and **false alarm**. After a few months you will have the labels that were missing at the start, and you will be able to:

- measure the detector with the metrics you know: precision, recall, faults found for the same number of alarms;
- train a supervised model on the faults that recur;
- keep anomaly detection for everything that has never been seen.

Against fraud it is a common arrangement: the two systems work side by side.

### The normal changes

In summer the pump runs hotter, after maintenance it vibrates less. Recompute the normal at regular intervals, but **do not do it automatically on everything**: if the wear is slow, a model updated every night gets used to it, and in the end considers even the fault normal.

## Where it breaks

**You choose the threshold before asking how many alarms are sustainable.** "Above 3 deviations" on 200 sensors checked every minute means hundreds of false alarms a day. After a week someone switches the system off.

**You report the accuracy.** With one fault every thousand hours, a program that always says "all fine" scores 99.9%. Use precision and recall, or how many faults you find with a given number of alarms.

**You test the method on anomalies you made up.** It is easy to find faults designed to be found, in this lesson too. As soon as you can, test on the real incidents of the past, even if there are only four.

**You mistake odd for wrong.** The day of the sales record is an anomaly, and nobody wants the system to block it. Anomaly detection says "look here", the decision belongs to a person.

**You ignore missing data.** A sensor that no longer sends anything is often the most important signal. If you fill the gaps with the mean, you erase it.

**You check a thousand things and are surprised to find something.** With a thousand sensors and a threshold that goes off once in a thousand, at every check you must expect a false alarm. It is the problem of many tests at once, seen in the statistics lesson.

## Key terms

| Term | What it means |
|---|---|
| Anomaly detection | Looking for what does not resemble the normal |
| Contextual anomaly | A normal value at the wrong moment |
| Collective anomaly | Values normal one by one, impossible together |
| Masking | The anomalies inflate the measures and hide |
| Median and MAD | Centre and width that resist extreme values |
| Mahalanobis distance | A z-score that accounts for the links between columns |
| Covariance matrix | The table that says how much columns move together |
| Isolation forest | Counts how many random cuts isolate a point |
| LOF | Compares the crowd around a point with that around its neighbours |
| Autoencoder | A network that compresses and rebuilds its own input |
| One-class SVM | A border around normal data only |
| Outlier and novelty detection | With anomalies already in the data, or only in future ones |
| Base rate | How rare the event is, before looking at the data |
| Incident | Several close alarms, joined into a single problem |

## Exercise: An alarm that does not waste your time

Four pieces to go from a column of measurements to an alarm you can use.

- **`robust_z`** says how unusual each value is, without being fooled by the unusual values. *Hint: median instead of mean, and 1.4826 times the MAD instead of the standard deviation. If the MAD is zero, return zero where the value equals the median and infinity elsewhere.*
- **`isolation_depth`** counts how many cuts it takes to isolate a point. *Hint: at each cut keep only the points on the same side as `x`.*
- **`threshold_for`** chooses the threshold from how many checks you can afford. *Hint: sort the scores of the normal period from the highest.*
- **`incidents`** joins nearby alarms into a single episode. *Hint: compare each alarm with the last one of the open episode.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 20
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Five readings: 10, 11, 12, 11, 40. Compute mean, median and MAD, then the robust z-score of the last one. *Hint: the distances from the median are 1, 0, 1, 0, 29.*
2. **More neighbours or fewer?** Try `lof` with `k` equal to 2, 30 and 1,000. With which value do the faults stop being visible, and why? *Hint: at night there are about 600 hours out of 2,000. Think about who becomes a "neighbour" when you ask for 1,000.*
3. **The slow fault.** Generate 1,000 new hours and add to the power a drift of 0.002 kW an hour. At what hour does LOF notice? And the average of the last 24 hours of "measured minus expected"? *Hint: on a 24-hour average the noise shrinks almost five times.*
4. **Two opinions.** Join autoencoder and LOF into a single detector, with the same total number of false alarms. *Hint: divide each score by its limit and take the maximum, then recompute the limit on the `check` hours.*

**Done when** you have taken a real series, such as your home's energy use, daily steps or visits to a site, found at least three anomalies and can say for each what had happened, including at least one you did not remember.

## Check your understanding

**1. Why are mean and standard deviation a poor choice for finding anomalies in data that already contain some?**

- **A.** Because they are slow to compute
- **B.** Because the anomalies themselves inflate them, and so hide
- **C.** Because they only work with several columns

<details>
<summary>Answer</summary>

**B.** Two broken pumps out of ten take the deviation from 0.15 to 3. Median and MAD hardly move.

</details>

**2. A pump runs at 2,900 rpm and draws 9 kW. Both values are seen every day. Why is it an anomaly?**

- **A.** It is not
- **B.** Because 9 kW is the maximum
- **C.** Because at that speed it should draw about 12

<details>
<summary>Answer</summary>

**C.** It is the combination that is odd. One threshold per column cannot notice.

</details>

**3. What idea is an isolation forest based on?**

- **A.** An odd point is left alone after a few random cuts
- **B.** Odd points have many neighbours
- **C.** It learns from the labels of past faults

<details>
<summary>Answer</summary>

**A.** Whoever is in the middle of the crowd needs many cuts to be separated from the others.

</details>

**4. A detector finds 92% of the faults with 2 alarms a day, but only 1 alarm in 100 is real. What happens in the factory?**

- **A.** 92% of the faults are avoided
- **B.** After a week nobody looks at the alarms any more
- **C.** Maintenance goes down

<details>
<summary>Answer</summary>

**B.** An alarm that is almost always false gets ignored. The first thing to decide is how many alarms a day people can really check.

</details>

**5. After six months you have 80 checked alarms, each marked as real or false. What should you do with them?**

- **A.** Delete them
- **B.** Use them as labels, to measure the detector and then train a supervised model
- **C.** Raise the threshold until they disappear

<details>
<summary>Answer</summary>

**B.** It is the normal route: you start without labels, daily work produces them, and the problem becomes easier.

</details>

## Go deeper

- [scikit-learn: Novelty and Outlier Detection](https://scikit-learn.org/stable/modules/outlier_detection.html)
- [Isolation Forest, Liu, Ting, Zhou](https://www.lamda.nju.edu.cn/publication/icdm08b.pdf)
- [PyOD: a Python library for anomaly detection](https://pyod.readthedocs.io/en/latest/)

---

[← 19. Time series: forecasting the days ahead](../19-time-series/README.md) &nbsp;·&nbsp; [21. Explaining a model: Shapley values, fairness and rules →](../21-explainability-fairness/README.md)
