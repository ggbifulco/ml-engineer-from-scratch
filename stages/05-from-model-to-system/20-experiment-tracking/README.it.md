[ML Engineer from scratch](../../../README.it.md) / [Dal modello al sistema](../README.it.md)

# Esperimenti che si possono difendere

Tracciamento, ricerca di iperparametri e confronti con incertezza.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/20-experiment-tracking/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/experiment-tracking)

## Perché ti serve

"Quale versione avevamo messo in produzione, e con quali dati?" Se la risposta sta in un file chiamato `modello_finale_v3_ok`, il team ha un problema di metodo. Tracciare costa tre righe, e risparmia la settimana passata a ricostruire un risultato che nessuno riesce a ripetere.

## Come funziona

Per ogni prova registra: ipotesi, versione del codice, impronta dei dati, parametri, seme, metriche, artefatti. L'**ipotesi** è la voce che tutti saltano e la più utile: "mi aspetto che X migliori Y perché Z".

Per cercare iperparametri: ricerca casuale su scala logaritmica, poi restringi. Fissa in anticipo il numero di prove.

Per confrontare due modelli non basta un numero ciascuno. Cambia il seme, usa le stesse divisioni per entrambi e guarda la **differenza appaiata**: gran parte del rumore è comune e si cancella.

## Costruiscilo

Un tracker in SQLite, il confronto appaiato, e la dimostrazione di quanto inganna scegliere il migliore tra molti.

```python
import json, sqlite3, subprocess
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE runs(id INTEGER PRIMARY KEY, hypothesis, code, params, seed, score)")

def git_version():
    try: return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return "no-git"

def track(hypothesis, params, seed, score):
    db.execute("INSERT INTO runs(hypothesis, code, params, seed, score) VALUES(?,?,?,?,?)",
               (hypothesis, git_version(), json.dumps(params), seed, score))

X, y = make_classification(1500, 20, n_informative=6, flip_y=0.1, random_state=0)
def evaluate(model, seed):
    a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=seed)     # same split for both models
    return model.fit(a, c).score(b, d)

linear, forest = [], []
for seed in range(8):
    linear.append(evaluate(LogisticRegression(), seed))
    forest.append(evaluate(RandomForestClassifier(100, random_state=seed), seed))
    track("interactions matter, so trees should win", {"model": "forest"}, seed, forest[-1])
diff = np.array(forest) - linear
half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
print(f"linear {np.mean(linear):.3f}  forest {np.mean(forest):.3f}")
print(f"paired difference {diff.mean():+.3f} ± {half:.3f}, forest wins {(diff > 0).sum()} of {len(diff)} splits")
print("runs stored:", db.execute("SELECT count(*), round(max(score), 3) FROM runs").fetchone())

# Winner's curse: 200 configurations that are ALL equally good (true accuracy 80%)
rng = np.random.default_rng(0)
val = rng.binomial(300, 0.8, 200) / 300
print(f"best of 200 on validation: {val.max():.1%}   its true accuracy: 80.0%")
```

Eseguilo: `python learn.py run 20`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
linear 0.803  forest 0.844
paired difference +0.042 ± 0.009, forest wins 8 of 8 splits
runs stored: (8, 0.86)
best of 200 on validation: 87.7%   its true accuracy: 80.0%
```

## In produzione

MLflow, Weights & Biases o simili ti danno interfaccia, artefatti e registro dei modelli. Il registro è il pezzo decisivo: collega "versione 14 in produzione" alla prova che l'ha generata. Per le ricerche costose usa Optuna, che interrompe presto le prove poco promettenti. Conserva anche i fallimenti: evitano a qualcuno di rifarli.

## Dove si rompe

- **Seme scelto perché dava il risultato migliore.** È un iperparametro che non generalizza.
- **Base di partenza trascurata.** Cento prove per il tuo metodo e i parametri predefiniti per l'altro non sono un confronto.
- **Modifiche non salvate nel codice.** La versione registrata non corrisponde a ciò che è stato eseguito. Registra anche se il repository era pulito.

## Esercizio: B è davvero meglio di A?

Due esecuzioni con semi diversi possono differire più di due modelli. Confrontali sulle **stesse** divisioni, verifica le differenze appaiate invertendo i segni a caso, e riassumi il verdetto in una frase onesta.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 20
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Riprendi due modelli che credi di aver confrontato bene e rifai il confronto con otto divisioni appaiate. **È fatto quando** puoi scrivere una frase di conclusione con intervallo, anche se è "non distinguibili".

## Controlla di aver capito

**1. Hai provato 200 configurazioni e la migliore batte la base di 0,4 punti in validazione. In test probabilmente…**

- **A.** guadagnerà di meno
- **B.** guadagnerà uguale
- **C.** guadagnerà di più

<details>
<summary>Risposta</summary>

**A.** Scegliendo il massimo di molti numeri rumorosi hai scelto anche la fortuna.

</details>

**2. Perché la ricerca casuale batte spesso la griglia?**

- **A.** È deterministica
- **B.** Usa meno memoria
- **C.** Prova più valori diversi per i pochi parametri che contano

<details>
<summary>Risposta</summary>

**C.** Una griglia 5×5 prova solo 5 valori del parametro importante, 25 prove casuali ne provano 25.

</details>

## Per approfondire

- [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html)
- [MLflow documentation](https://mlflow.org/docs/latest/)
- [Optuna](https://optuna.org/)

---

[← 19. Dal notebook alla pipeline](../19-ml-pipelines/README.it.md) &nbsp;·&nbsp; [21. Mettere un modello dietro un'API →](../21-model-serving/README.it.md)
