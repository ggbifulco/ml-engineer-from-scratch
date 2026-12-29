[ML Engineer from scratch](../../README.md)

# Stage 3: Evaluating a model properly

Splits, metrics, calibration, anomalies and explanations: this is where beginners and professionals part ways.

English · [Italiano](README.it.md)

## Lessons

- **15. [Splitting data and avoiding leakage](15-data-splits-leakage/README.md)** (140 min): A model can score 100% in your tests and fail on its first day at work. You learn to split data honestly and to track down information that should not have been there.
- **16. [Precision, recall and the other metrics](16-classification-metrics/README.md)** (140 min): A model with 98% accuracy can be useless. You learn to read the four possible outcomes, to choose the right metric for the problem and to find the groups the average hides.
- **17. [Rare classes and calibrated probabilities](17-calibration-imbalance/README.md)** (140 min): If the model says 30%, does it really happen 30 times in 100? You learn to check it, to see why balancing the classes ruins the probabilities and to correct them in three ways.
- **18. [Feature engineering: giving the model the right questions](18-feature-engineering/README.md)** (145 min): "200 euros" says little, "ten times the usual spend" says almost everything. You learn to build features that really help: ratios, dates, categories, averages over time and missing values.
- **19. [Time series: forecasting the days ahead](19-time-series/README.md)** (150 min): How many loaves should you bake next week? You take sales apart, build a model that beats the naive rule and turn the forecast into a decision, with its margin of error.
- **20. [Anomaly detection: finding what should not be there](20-anomaly-detection/README.md)** (160 min): A pump breaks down twice a year, so there are hardly any faults to show a model. You learn to recognise the odd by knowing the normal well: robust thresholds, Mahalanobis, isolation forest, LOF and autoencoder, all tested on the same four faults.
- **21. [Explaining a model: Shapley values, fairness and rules](21-explainability-fairness/README.md)** (140 min): A bank says no to Marco, and Marco asks why. You build Shapley values from scratch, find what would change the answer and check whether the model treats different groups alike.

## Project: Audit of someone else's model

Pick a highly rated public notebook, check whether its results hold and publish the analysis respectfully.

About 12 hours. **Done when:**

- [ ] Original score reproduced, then recomputed with a correct split
- [ ] Confidence intervals on every number
- [ ] At least one demonstrated improvement
