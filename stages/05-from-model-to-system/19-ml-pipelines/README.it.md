[ML Engineer from scratch](../../../README.it.md) / [Dal modello alla produzione](../README.it.md)

# Dal notebook alla pipeline

Step riproducibili, dati validati e un solo artefatto da portare in produzione.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/19-ml-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/ml-pipelines)

## A cosa serve

Il notebook è ottimo per esplorare e pessimo per ripetere: celle eseguite in ordine sparso, file sul portatile di qualcuno, un filtro che nessuno ricorda perché ci sia. Una pipeline trasforma quel lavoro in qualcosa che un collega può rilanciare tra sei mesi.

## Come funziona

Una pipeline di training ha sempre le stesse fasi: **carica → valida → dividi → addestra → valuta → decidi → salva**. Due di queste nei notebook mancano quasi sempre:

- **Validazione**: i dati devono rispettare requisiti precisi su colonne, tipi, intervalli, percentuale di valori mancanti e volume minimo.
- **Decisione**: il nuovo modello viene confrontato in automatico con quello in produzione. Se non è migliore, non si pubblica.

Ogni step è una funzione senza stato nascosto: a parità di input, dà sempre lo stesso output. Accanto al modello si salva un **manifest** con l'hash dei dati, la versione del codice, i parametri e le metriche.

## Scriviamo il codice

Scriviamo una pipeline completa in un solo file, con la validazione dei dati e il controllo che decide se promuovere il modello.

```python
import hashlib, json, pathlib, joblib
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

NUM, CAT, TARGET = ["age", "balance"], ["country"], "churned"
CONTRACT = {"age": (16, 110), "balance": (-1e5, 1e7)}

def load(seed=0, n=5000):                                     # stands in for your warehouse query
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"age": r.integers(18, 90, n), "balance": r.normal(2000, 900, n),
                      "country": r.choice(["IT", "FR", "DE"], n)})
    logit = 0.04 * (d["age"] - 60) - d["balance"] / 1500 + (d["country"] == "FR")
    d[TARGET] = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return d

def validate(d):
    problems = [f"missing column {c}" for c in NUM + CAT + [TARGET] if c not in d]
    if not problems:
        problems += [f"{c}: {(~d[c].dropna().between(*r)).sum()} values outside {r}"
                     for c, r in CONTRACT.items() if not d[c].dropna().between(*r).all()]
        problems += [f"{c}: {m:.0%} missing" for c, m in d.isna().mean().items() if m > 0.05]
        if len(d) < 1000: problems.append(f"only {len(d)} rows")
    if problems: raise ValueError("data contract broken: " + "; ".join(problems))
    return d

def build(params):
    prep = ColumnTransformer([("num", SimpleImputer(strategy="median"), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    return make_pipeline(prep, HistGradientBoostingClassifier(random_state=0, **params))

def run(d, params, store=pathlib.Path("registry"), min_gain=0.0):
    validate(d); store.mkdir(exist_ok=True)
    # stable split: a customer never changes side when new rows arrive
    side = pd.util.hash_pandas_object(d[NUM + CAT], index=False) % 5 == 0
    model = build(params).fit(d.loc[~side, NUM + CAT], d.loc[~side, TARGET])
    score = average_precision_score(d.loc[side, TARGET], model.predict_proba(d.loc[side, NUM + CAT])[:, 1])
    current = json.loads((store / "manifest.json").read_text()) if (store / "manifest.json").exists() else None
    if current and score <= current["ap"] + min_gain:
        return f"rejected: {score:.3f} does not beat {current['ap']:.3f}"
    joblib.dump(model, store / "model.joblib")
    manifest = {"ap": score, "params": params, "rows": len(d),
                "data": hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()[:12]}
    (store / "manifest.json").write_text(json.dumps(manifest))
    return f"promoted: {score:.3f}"

data = load()
print(run(data, {"max_iter": 3}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
broken = data.assign(age=data["age"] * 12)                    # someone switched to months
try: run(broken, {})
except ValueError as e: print(e)
```

Per eseguirlo: `python learn.py run 19`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
promoted: 0.514
promoted: 0.525
rejected: 0.525 does not beat 0.525
data contract broken: age: 5000 values outside (16, 110)
```

## In produzione

Un orchestratore come Airflow, Dagster o Prefect serve a pianificare, riprovare e avvisare. La logica lasciala nelle tue funzioni, così puoi eseguirla anche in locale. Blocca le versioni delle dipendenze con un lockfile. E ricorda che i file `joblib` e `pickle` eseguono codice quando li apri: carica solo quelli che hai creato tu.

## Errori tipici

- **Step non idempotenti.** Rilanci dopo un errore e le righe raddoppiano. Ogni step deve sovrascrivere, non aggiungere.
- **Confronto su test set diversi.** Il nuovo modello viene valutato sui dati di oggi, il vecchio con il numero di sei mesi fa. Rivaluta entrambi sugli stessi dati.
- **Requisiti troppo rigidi.** Se la pipeline si blocca ogni lunedì, prima o poi qualcuno disattiverà i controlli.

## Esercizio: Rieseguire solo quello che è cambiato

Una pipeline è affidabile se con gli stessi input dà gli stessi output e se niente viene eseguito due volte senza motivo. Costruiscine una piccola: calcola l'hash del codice, dei parametri e dei risultati degli step precedenti, e riutilizza uno step solo se coincidono tutti e tre.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 19
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Trasforma un tuo notebook in una pipeline che parte con un solo comando. **Hai finito quando** un'altra persona la esegue sul suo computer e ottiene lo stesso manifest, tranne la data.

## Mettiti alla prova

**1. Perché conviene salvare insieme preprocessing e modello?**

- **A.** Occupano meno spazio
- **B.** Così non si può usare per errore una versione diversa
- **C.** È più veloce

<details>
<summary>Risposta</summary>

**B.** Un modello con lo scaler sbagliato non dà errori: dà predizioni sbagliate.

</details>

**2. Quando si deve fermare una pipeline di training?**

- **A.** Appena i dati non rispettano i requisiti
- **B.** Mai, meglio avere comunque un modello
- **C.** Solo se finisce la memoria

<details>
<summary>Risposta</summary>

**A.** Un errore visibile oggi costa meno di un modello addestrato su dati corrotti.

</details>

## Per approfondire

- [scikit-learn: Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)

---

[← 18. L'attention, un tensore alla volta](../../04-essential-deep-learning/18-attention/README.it.md) &nbsp;·&nbsp; [20. Experiment tracking e confronti affidabili →](../20-experiment-tracking/README.it.md)
