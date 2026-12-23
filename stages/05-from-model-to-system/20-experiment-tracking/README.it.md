[ML Engineer from scratch](../../../README.it.md) / [Dal modello alla produzione](../README.it.md)

# Experiment tracking e confronti affidabili

Tracciare le prove, cercare gli iperparametri e confrontare i modelli tenendo conto dell'incertezza.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/20-experiment-tracking/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/experiment-tracking)

## A cosa serve

"Che versione abbiamo messo in produzione, e con quali dati?" Se la risposta è in un file che si chiama `modello_finale_v3_ok`, il team ha un problema di metodo. Tracciare gli esperimenti costa tre righe di codice e ti evita di passare una settimana a ricostruire un risultato che nessuno riesce a riprodurre.

## Come funziona

Per ogni esperimento registra ipotesi, versione del codice, hash dei dati, parametri, seed, metriche e artefatti. L'**ipotesi** è la voce che saltano tutti, eppure è la più utile: "mi aspetto che X migliori Y perché Z".

Per gli iperparametri usa la random search su scala logaritmica e poi restringi l'intervallo. Decidi in anticipo quante prove fare.

Per confrontare due modelli non basta un numero ciascuno. Cambia il seed, usa gli stessi split per entrambi e guarda la **differenza su ogni split**: gran parte del rumore è in comune e si cancella.

## Scriviamo il codice

Costruiamo un tracker in SQLite, facciamo un confronto a coppie e vediamo quanto inganna scegliere il migliore tra tanti.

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

Per eseguirlo: `python learn.py run 20`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
linear 0.803  forest 0.844
paired difference +0.042 ± 0.009, forest wins 8 of 8 splits
runs stored: (8, 0.86)
best of 200 on validation: 87.7%   its true accuracy: 80.0%
```

## In produzione

MLflow, Weights & Biases e strumenti simili ti danno interfaccia, artefatti e model registry. Il registry è la parte decisiva, perché collega la "versione 14 in produzione" all'esperimento che l'ha generata. Per le ricerche costose usa Optuna, che interrompe presto le prove poco promettenti. Conserva anche i tentativi falliti: eviteranno a qualcun altro di rifarli.

## Errori tipici

- **Scegliere il seed che dà il risultato migliore.** È come ottimizzare un iperparametro che non generalizza.
- **Baseline trascurata.** Cento prove per il tuo metodo e i parametri di default per l'altro non sono un confronto.
- **Modifiche non committate.** La versione registrata non corrisponde al codice eseguito. Registra anche se il repository era pulito.

## Esercizio: B è davvero meglio di A?

Due run dello stesso modello con seed diversi possono differire più di due modelli diversi. Confronta A e B sugli **stessi** split, verifica le differenze invertendo i segni a caso e riassumi il risultato in una frase onesta.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 20
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Riprendi due modelli che credi di aver confrontato bene e rifai il confronto con otto split in comune. **Hai finito quando** puoi scrivere una conclusione con il suo intervallo di confidenza, anche se è "non si distinguono".

## Mettiti alla prova

**1. Hai provato 200 configurazioni e la migliore supera la baseline di 0,4 punti in validation. Sul test set probabilmente…**

- **A.** il vantaggio sarà minore
- **B.** il vantaggio sarà lo stesso
- **C.** il vantaggio sarà maggiore

<details>
<summary>Risposta</summary>

**A.** Scegliendo il massimo tra tanti numeri rumorosi, hai scelto anche la fortuna.

</details>

**2. Perché la random search batte spesso la grid search?**

- **A.** Perché è deterministica
- **B.** Perché usa meno memoria
- **C.** Perché prova più valori diversi dei pochi parametri che contano

<details>
<summary>Risposta</summary>

**C.** Una griglia 5×5 prova solo 5 valori del parametro importante, 25 prove casuali ne provano 25.

</details>

## Per approfondire

- [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html)
- [MLflow documentation](https://mlflow.org/docs/latest/)
- [Optuna](https://optuna.org/)

---

[← 19. Dal notebook alla pipeline](../19-ml-pipelines/README.it.md) &nbsp;·&nbsp; [21. Esporre un modello con un'API →](../21-model-serving/README.it.md)
