[ML Engineer from scratch](../../../README.it.md) / [Non farsi ingannare](../README.it.md)

# Classi rare e probabilità oneste

Pesi, campionamento e calibrazione: quando 0,8 vuol dire davvero 80%.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/11-calibration-imbalance/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/calibration-imbalance)

## Perché ti serve

Se una banca moltiplica la probabilità di insolvenza per l'importo del prestito, un modello che ordina bene ma dice 30% al posto di 10% triplica le riserve. L'ordinamento basta per decidere chi chiamare per primo. Per calcolare un valore atteso servono probabilità che dicano la verità.

## Come funziona

Un modello è **calibrato** se, tra tutti i casi a cui assegna 0,8, circa l'80% è davvero positivo. Si controlla con un *diagramma di affidabilità*: previsioni divise in fasce, media prevista contro frequenza osservata. L'**ECE** riassume lo scarto medio, il **Brier score** misura insieme calibrazione e capacità di distinguere.

Con classi rare la mossa più pulita è: addestra sui dati così come sono, sposta la soglia. Pesi e ricampionamento possono aiutare modelli che ignorano la classe minoritaria, ma deformano le probabilità, che vanno poi corrette:

- **Platt / temperature scaling**: una sigmoide con uno o due parametri. Pochi dati, molto stabile.
- **Isotonica**: una funzione a gradini. Più flessibile, richiede migliaia di esempi.

## Costruiscilo

Bilanciamo artificialmente un problema al 5%, osserviamo le probabilità gonfiarsi, poi le ripariamo.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def make(n):
    X = rng.normal(size=(n, 4))
    p = 1 / (1 + np.exp(-(X @ [1.5, -1, .5, 0] - 4)))
    return X, (rng.random(n) < p).astype(int)

def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1])      # equal-count bins
    b = np.digitize(p, edges)
    return sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any())

Xtr, ytr = make(20000); Xcal, ycal = make(5000); Xte, yte = make(20000)
pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
bal = np.concatenate([neg, rng.choice(pos, len(neg))])             # oversample to 50/50

plain = LogisticRegression().fit(Xtr, ytr)
over = LogisticRegression().fit(Xtr[bal], ytr[bal])
platt = LogisticRegression(C=1e6).fit(over.decision_function(Xcal)[:, None], ycal)   # fresh data!

preds = {"as is": plain.predict_proba(Xte)[:, 1],
         "oversampled": over.predict_proba(Xte)[:, 1],
         "oversampled + Platt": platt.predict_proba(over.decision_function(Xte)[:, None])[:, 1]}
print(f"true rate {yte.mean():.1%}")
for name, p in preds.items():
    print(f"{name:20s} mean prediction {p.mean():5.1%}  AUC {roc_auc_score(yte, p):.3f}  "
          f"ECE {ece(yte, p):.3f}  Brier {((p - yte) ** 2).mean():.3f}")
```

L'AUC è la stessa nei tre casi: il sovracampionamento non ha aggiunto nulla e ha rotto le probabilità.

Eseguilo: `python learn.py run 11`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
true rate 6.1%
as is                mean prediction  6.2%  AUC 0.880  ECE 0.003  Brier 0.045
oversampled          mean prediction 31.6%  AUC 0.880  ECE 0.255  Brier 0.147
oversampled + Platt  mean prediction  6.2%  AUC 0.880  ECE 0.002  Brier 0.045
```

## In produzione

Calibra su dati mai usati per addestrare, e ricalibra più spesso di quanto riaddestri: costa poco e assorbe i cambi di prevalenza. Controlla la calibrazione **per sottogruppo**: un modello può essere corretto in media e sbagliare in direzioni opposte per due popolazioni. Se i positivi sono pochissimi, considera il rilevamento di anomalie o una raccolta mirata di esempi.

## Dove si rompe

- **Sovracampionare prima di dividere.** Copie dello stesso esempio finiscono in training e in test.
- **ECE su pochi dati.** Con dieci casi per fascia è quasi tutto rumore.
- **SMOTE ovunque.** Interpolare tra clienti reali può creare clienti impossibili. Verifica che batta la semplice soglia.

## Esercizio: Due riparazioni senza riaddestrare

Un modello troppo sicuro si corregge con un solo numero. Un modello addestrato su dati ribilanciati si corregge con una formula. Nessuna delle due cambia l'ordinamento: l'AUC resta uguale, le decisioni migliorano.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 11
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi un classificatore già addestrato e disegna il diagramma di affidabilità. **È fatto quando** hai ridotto l'ECE almeno della metà senza cambiare l'AUC e hai verificato due sottogruppi.

## Controlla di aver capito

**1. Dopo aver sovracampionato i positivi, le probabilità del modello…**

- **A.** restano corrette
- **B.** risultano troppo alte
- **C.** diventano negative

<details>
<summary>Risposta</summary>

**B.** Il modello ha visto un mondo con più positivi del reale.

</details>

**2. La calibrazione con Platt scaling cambia l'ordinamento dei casi?**

- **A.** No: è una trasformazione monotona
- **B.** Sì, sempre
- **C.** Solo per le classi rare

<details>
<summary>Risposta</summary>

**A.** Cambia i valori ma non chi sta davanti a chi: l'AUC resta identica.

</details>

## Per approfondire

- [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)

---

[← 10. Metriche che rispondono alla domanda giusta](../10-classification-metrics/README.it.md) &nbsp;·&nbsp; [12. Costruire feature che valgono →](../12-feature-engineering/README.it.md)
