[ML Engineer from scratch](../../../README.it.md) / [Monitorare e migliorare](../README.it.md)

# CI/CD per il machine learning

Testare codice, dati e modello, e fare deploy sapendo di poter tornare indietro.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/25-ci-cd-ml/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/ci-cd-ml)

## A cosa serve

In un sistema di ML il comportamento può cambiare per tre motivi: il codice, i dati, il modello. I test tradizionali coprono solo il primo. Se gli altri due restano scoperti, ogni release diventa un atto di fede e il team smette di farne.

## Come funziona

I controlli sono di tre livelli, dal più frequente al più raro:

- **A ogni modifica** (minuti): test delle funzioni, validazione dei dati su un campione, un mini training per verificare che la loss scenda.
- **A ogni nuovo modello** (decine di minuti): metrica complessiva e per sottogruppo a confronto con il modello in produzione, **test comportamentali**, latenza e dimensioni.
- **Al rilascio**: shadow, canary e rollback automatico se peggiora una metrica di controllo.

I test comportamentali sono quelli da cui si impara di più. **Invarianza**: quello che non deve contare non conta. **Direzione**: con più debiti il rischio non può scendere. **Casi minimi**: esempi ovvi che il modello non può sbagliare.

## Scriviamo il codice

Scriviamo un quality gate che boccia un modello con una metrica migliore ma un comportamento inaccettabile.

```python
import time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def data(n):
    d = pd.DataFrame({"debt": rng.uniform(0, 1, n), "income": rng.normal(0, 1, n), "postcode": rng.integers(0, 50, n)})
    bias = (d["postcode"] < 5) * 1.5                          # historical decisions punished some areas
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-(3 * d["debt"] - d["income"] - 2 + bias)))).astype(int)
    return d

train, test = data(12000), data(6000)
current = HistGradientBoostingClassifier(max_iter=15, monotonic_cst={"debt": 1}, random_state=0).fit(train[["debt", "income"]], train["y"])
candidate = HistGradientBoostingClassifier(max_iter=80, random_state=0).fit(train[["debt", "income", "postcode"]], train["y"])
predict = {"current": lambda d: current.predict_proba(d[["debt", "income"]])[:, 1],
           "candidate": lambda d: candidate.predict_proba(d[["debt", "income", "postcode"]])[:, 1]}

def gate(new, old, d):
    checks = {}
    a, b = roc_auc_score(d["y"], new(d)), roc_auc_score(d["y"], old(d))
    checks[f"metric not worse ({a:.3f} vs {b:.3f})"] = a >= b - 0.002
    moved = d.assign(postcode=rng.permutation(d["postcode"]))
    gap = np.abs(new(moved) - new(d)).max()
    checks[f"invariant to postcode (max change {gap:.2f})"] = gap < 0.02
    more = d.assign(debt=np.clip(d["debt"] + 0.3, 0, 1))
    wrong = (new(more) < new(d) - 0.01).mean()
    checks[f"more debt never lowers risk ({wrong:.1%} violations)"] = wrong < 0.01
    easy = pd.DataFrame({"debt": [0.0, 1.0], "income": [2.0, -2.0], "postcode": [20, 20]})
    checks["obvious cases"] = bool(new(easy)[0] < 0.3 and new(easy)[1] > 0.7)
    t = time.perf_counter(); new(d); ms = (time.perf_counter() - t) * 1000 / len(d)
    checks["fast enough"] = ms < 1
    return checks

for name in ("current", "candidate"):
    result = gate(predict[name], predict["current"], test)
    print(f"\n{name}: {'RELEASE' if all(result.values()) else 'BLOCKED'}")
    for c, ok in result.items(): print("  ", "PASS" if ok else "FAIL", c)
```

Per eseguirlo: `python learn.py run 25`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
current: RELEASE
   PASS metric not worse (0.772 vs 0.772)
   PASS invariant to postcode (max change 0.00)
   PASS more debt never lowers risk (0.0% violations)
   PASS obvious cases
   PASS fast enough

candidate: BLOCKED
   PASS metric not worse (0.791 vs 0.772)
   FAIL invariant to postcode (max change 0.55)
   FAIL more debt never lowers risk (2.3% violations)
   PASS obvious cases
   PASS fast enough
```

## In produzione

Su GitHub Actions bastano due workflow: uno che lancia i test rapidi a ogni pull request e uno, pianificato o manuale, che addestra il candidato, lo valuta e lo registra. Tieni le soglie in un file versionato, così per abbassarle serve una review. E prova il rollback **prima** di averne bisogno, compreso il ripristino di preprocessing e soglia.

## Errori tipici

- **Flaky test.** Senza seed fissi e tolleranze sensate, il team si abitua a rilanciare i test finché passano.
- **Togliere la colonna sensibile non basta.** Altre variabili permettono di ricostruirla: misura i risultati per gruppo.
- **Deploy separati di modello e codice** senza un controllo di compatibilità.

## Esercizio: Il quality gate che blocca i modelli peggiori

Una media migliore può nascondere un disastro per un piccolo gruppo di utenti. Scrivi un quality gate che confronti il nuovo modello con quello in produzione: nel complesso, per segmento, sulla latenza e sui casi che non può sbagliare. Per ogni bocciatura deve spiegare il motivo.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 25
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Aggiungi a un tuo repository un quality gate con almeno sei controlli. **Hai finito quando** tre modelli difettosi, preparati apposta, vengono bloccati ognuno da un controllo diverso.

## Mettiti alla prova

**1. Che cosa verifica un test di invarianza?**

- **A.** Che una modifica irrilevante dell'input non cambi la predizione
- **B.** Che l'accuracy sia alta
- **C.** Che il codice compili

<details>
<summary>Risposta</summary>

**A.** Cambiare il nome del cliente non deve cambiare il rischio di credito.

</details>

**2. Che cosa va eseguito a ogni pull request?**

- **A.** Il training completo
- **B.** Test rapidi e un mini training su pochi dati
- **C.** Niente, si testa in produzione

<details>
<summary>Risposta</summary>

**B.** Se un controllo dura ore, prima o poi qualcuno troverà il modo di evitarlo.

</details>

## Per approfondire

- [Google Cloud: MLOps continuous delivery and automation pipelines](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- [Beyond Accuracy: Behavioral Testing with CheckList](https://arxiv.org/abs/2005.04118)

---

[← 24. Drift: quando i dati cambiano](../24-drift-monitoring/README.it.md) &nbsp;·&nbsp; [26. Quantizzazione: gli stessi pesi in meno bit →](../26-quantization/README.it.md)
