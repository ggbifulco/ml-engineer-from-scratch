[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Classi sbilanciate e calibrazione

Pesi, resampling e calibrazione: quando 0,8 vuol dire davvero 80%.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/11-calibration-imbalance/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/calibration-imbalance)

## A cosa serve

Una banca moltiplica la probabilità di insolvenza per l'importo del prestito. Se il modello ordina bene i clienti ma dice 30% invece di 10%, le riserve triplicano. L'ordine basta per decidere chi chiamare per primo; per calcolare un valore atteso servono probabilità corrette.

## Come funziona

Un modello è **calibrato** se, tra tutti i casi a cui assegna 0,8, circa l'80% è davvero positivo. Per controllarlo si usa il *reliability diagram*: dividi le predizioni in fasce e per ognuna confronti la media predetta con la frequenza osservata. L'**ECE** riassume lo scarto medio, il **Brier score** misura insieme la calibrazione e la capacità di distinguere le classi.

Con le classi rare la soluzione più pulita è fare il training sui dati così come sono e spostare la soglia. Pesi e resampling possono aiutare un modello che ignora la classe minoritaria, ma deformano le probabilità, che poi vanno corrette:

- **Platt / temperature scaling**: una sigmoide con uno o due parametri. Servono pochi dati ed è molto stabile.
- **Isotonic regression**: una funzione a gradini. È più flessibile, ma richiede migliaia di esempi.

## Scriviamo il codice

Bilanciamo artificialmente un problema con il 5% di positivi, vediamo le probabilità gonfiarsi e poi le correggiamo.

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

L'AUC è la stessa in tutti e tre i casi: l'oversampling non ha aggiunto niente e ha rovinato le probabilità.

Per eseguirlo: `python learn.py run 11`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
true rate 6.1%
as is                mean prediction  6.2%  AUC 0.880  ECE 0.003  Brier 0.045
oversampled          mean prediction 31.6%  AUC 0.880  ECE 0.255  Brier 0.147
oversampled + Platt  mean prediction  6.2%  AUC 0.880  ECE 0.002  Brier 0.045
```

## In produzione

Calibra su dati mai usati nel training, e fallo più spesso del training: costa poco e compensa le variazioni nella percentuale di positivi. Controlla la calibrazione anche **per sottogruppo**, perché un modello può essere corretto in media e sbagliare in direzioni opposte su due popolazioni. Se i positivi sono pochissimi, valuta l'anomaly detection o una raccolta mirata di esempi.

## Errori tipici

- **Fare oversampling prima dello split.** Le copie dello stesso esempio finiscono sia nel training sia nel test set.
- **ECE su pochi dati.** Con dieci casi per fascia è quasi tutto rumore.
- **SMOTE ovunque.** Interpolando tra clienti reali puoi creare clienti impossibili. Verifica che faccia meglio del semplice cambio di soglia.

## Esercizio: Correggere le probabilità senza rifare il training

Per correggere un modello troppo sicuro di sé basta un numero. Per un modello addestrato su dati ribilanciati basta una formula. In nessuno dei due casi cambia l'ordine dei risultati: l'AUC resta la stessa, ma le decisioni migliorano.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 11
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un classificatore già addestrato e disegna il reliability diagram. **Hai finito quando** hai ridotto l'ECE almeno della metà senza cambiare l'AUC e hai controllato due sottogruppi.

## Mettiti alla prova

**1. Dopo un oversampling dei positivi, le probabilità del modello…**

- **A.** restano corrette
- **B.** risultano troppo alte
- **C.** diventano negative

<details>
<summary>Risposta</summary>

**B.** Il modello ha visto un mondo con più positivi di quello reale.

</details>

**2. La calibrazione con Platt scaling cambia l'ordine dei casi?**

- **A.** No: è una trasformazione monotona
- **B.** Sì, sempre
- **C.** Solo per le classi rare

<details>
<summary>Risposta</summary>

**A.** Cambiano i valori, ma non chi sta davanti a chi: l'AUC resta identica.

</details>

## Per approfondire

- [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)

---

[← 10. Scegliere la metrica giusta](../10-classification-metrics/README.it.md) &nbsp;·&nbsp; [12. Feature engineering: costruire feature utili →](../12-feature-engineering/README.it.md)
