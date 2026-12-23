[ML Engineer from scratch](../../../README.it.md) / [Tenerlo vivo](../README.it.md)

# CI/CD per il machine learning

Testare codice, dati e modello, e rilasciare con un ritorno sicuro.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/25-ci-cd-ml/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/ci-cd-ml)

## Perché ti serve

In un sistema ML il comportamento può cambiare per tre motivi: il codice, i dati, il modello. I test tradizionali coprono solo il primo. Senza una rete per gli altri due, ogni rilascio è un atto di fede e i team smettono di rilasciare.

## Come funziona

Tre livelli di controllo, dal più frequente al più raro:

- **A ogni modifica** (minuti): test delle funzioni, contratto dei dati su un campione, mini addestramento che verifica che la loss scenda.
- **A ogni nuovo modello** (decine di minuti): metrica complessiva e per sottogruppo contro il modello in uso, **test comportamentali**, latenza e dimensione.
- **Al rilascio**: ombra, canary, ritorno automatico se un guardiano peggiora.

I test comportamentali sono i più istruttivi. **Invarianza**: ciò che non deve contare non conta. **Direzione**: più debiti, rischio non minore. **Minimi**: casi ovvi che non si possono sbagliare.

## Costruiscilo

Una porta di rilascio che boccia un modello con metrica migliore ma comportamento inaccettabile.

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

Eseguilo: `python learn.py run 25`. Sulla CPU di un portatile stampa (i tempi cambiano):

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

In GitHub Actions bastano due flussi: uno sulla pull request con i test rapidi, uno pianificato o manuale che addestra, valuta e registra il candidato. Le soglie stanno in un file versionato, così allentarne una richiede una revisione. Prova il ritorno alla versione precedente **prima** di averne bisogno, compreso il ripristino di preprocessing e soglia.

## Dove si rompe

- **Test che falliscono a caso.** Senza semi fissi e tolleranze sensate il team impara a rilanciare finché passa.
- **Togliere la colonna sensibile non basta.** Altre variabili la ricostruiscono: misura i risultati per gruppo.
- **Modello e codice rilasciati separatamente** senza controllo di compatibilità.

## Esercizio: Il cancello che blocca i modelli cattivi

Una media migliore può nascondere un disastro per un piccolo gruppo di utenti. Scrivi un cancello di rilascio che confronti candidato e modello attivo nel complesso, per segmento, sulla latenza e sui casi che non devono mai rompersi, e che spieghi ogni rifiuto.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 25
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Aggiungi a un tuo repository la porta di rilascio con almeno sei controlli. **È fatto quando** tre modelli volutamente difettosi vengono bloccati, ciascuno da un controllo diverso.

## Controlla di aver capito

**1. Un test di invarianza verifica che…**

- **A.** una modifica irrilevante all'ingresso non cambi la previsione
- **B.** l'accuratezza sia alta
- **C.** il codice compili

<details>
<summary>Risposta</summary>

**A.** Cambiare il nome del cliente non deve cambiare il rischio di credito.

</details>

**2. Cosa va eseguito a ogni pull request?**

- **A.** L'addestramento completo
- **B.** Test rapidi e un mini addestramento su dati ridotti
- **C.** Nulla, si testa in produzione

<details>
<summary>Risposta</summary>

**B.** Un controllo che dura ore viene aggirato.

</details>

## Per approfondire

- [Google Cloud: MLOps continuous delivery and automation pipelines](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- [Beyond Accuracy: Behavioral Testing with CheckList](https://arxiv.org/abs/2005.04118)

---

[← 24. Drift: accorgersi che il mondo è cambiato](../24-drift-monitoring/README.it.md) &nbsp;·&nbsp; [26. Quantizzazione: gli stessi pesi in meno bit →](../26-quantization/README.it.md)
