# The faults

English · [Italiano](FAULTS.it.md)

Reading this first spoils the exercise. Come here when `check.py` keeps every promise, or after an hour without progress.

<details>
<summary>Show the faults</summary>

1. **Frauds are known too early.** In the training, the feature "frauds in the last 14 days" also counts those nobody had discovered yet, including the payment itself. The model learns to trust information that does not exist live.
2. **The future in the usual amount.** In the training, each customer's average uses the whole history, later payments included. The service, rightly, only past ones.
3. **Cents and euros.** The service computes the logarithm of the cents, the training that of the euros. One hundred per cent of the payments have different features. The cure for the first three faults is the same: **a single piece of code** for both uses, which replays the events in order.
4. **A random split.** With data over time, the test must come after the training.
5. **Threshold 0.5.** Blocking an honest customer costs 6 euros, letting a fraud through much more. The threshold is chosen on those numbers, over a period the model has not seen.
6. **The history read again every time.** For each payment, all those that ever arrived are scanned. Three numbers per customer are enough.
7. **The model loaded again at every decision.** Here it is small and barely shows in the measures. With a 200 MB model it would be the main problem: it is read again only when it changes.
8. **The reference that moves.** The monitor compares each week with the one before. A slow change is never seen.
9. **Yes and no in a single box.** `distance` splits the values into intervals using quantiles. With a feature that is only 0 or 1 a single one comes out, and the distance is always zero.
10. **No exam before publishing.** Any model goes online, even one trained on damaged data.
11. **Writing over the model in use.** If the saving stops halfway, the service no longer starts. You write a new file and swap it in one go.
12. **No way back.** The previous model must be kept, and going back to it must be one command.

</details>
