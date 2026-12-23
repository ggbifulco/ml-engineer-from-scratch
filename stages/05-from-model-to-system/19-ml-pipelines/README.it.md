[ML Engineer from scratch](../../../README.it.md) / [Dal modello al sistema](../README.it.md)

# Dal notebook alla pipeline

Passi riproducibili, dati validati e un solo artefatto da spostare.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/19-ml-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/ml-pipelines)

## Perché ti serve

Il notebook è ottimo per scoprire e pessimo per ripetere: celle eseguite in ordine sparso, file sul portatile di qualcuno, un filtro di cui nessuno ricorda il motivo. Una pipeline trasforma la scoperta in qualcosa che un collega può rilanciare tra sei mesi.

## Come funziona

Una pipeline di addestramento ha sempre le stesse tappe: **carica → valida → dividi → addestra → valuta → decidi → salva**. Due di queste mancano quasi sempre nei notebook:

- **Valida**: un contratto sui dati, con colonne, tipi, intervalli, quota di valori mancanti, volume minimo.
- **Decidi**: confronto automatico con il modello in uso. Se non è migliore, non si pubblica.

Ogni passo è una funzione senza stato nascosto: stessi ingressi, stessa uscita. Accanto al modello si salva un **manifesto**: impronta dei dati, versione del codice, parametri, metriche.

## Costruiscilo

Una pipeline completa in un file, con contratto sui dati e porta di promozione.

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

Eseguilo: `python learn.py run 19`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
promoted: 0.514
promoted: 0.525
rejected: 0.525 does not beat 0.525
data contract broken: age: 5000 values outside (16, 110)
```

## In produzione

Un orchestratore (Airflow, Dagster, Prefect) serve a pianificare, riprovare e avvisare: la logica resta nelle tue funzioni, così puoi eseguirla anche in locale. Fissa le versioni delle dipendenze con un lockfile. I file `joblib` e `pickle` eseguono codice quando li apri: caricali solo da fonti tue.

## Dove si rompe

- **Passi non ripetibili.** Rilanciare dopo un errore raddoppia le righe. Ogni passo deve sovrascrivere, non aggiungere.
- **Confronto su test diversi.** Il nuovo modello su dati di oggi, il vecchio con il numero di sei mesi fa. Rivaluta entrambi sugli stessi dati.
- **Contratti troppo stretti.** Se la pipeline si ferma ogni lunedì, qualcuno spegnerà i controlli.

## Esercizio: Esegui solo ciò che è cambiato

Una pipeline è affidabile quando gli stessi ingressi danno le stesse uscite e nulla gira due volte senza motivo. Costruiscine una piccola: calcola l'impronta di codice, parametri e risultati a monte, e riusa un passo solo se coincidono tutti e tre.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 19
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Converti un tuo notebook in una pipeline avviabile con un solo comando. **È fatto quando** una persona la esegue su un'altra macchina e ottiene lo stesso manifesto, tranne la data.

## Controlla di aver capito

**1. Perché salvare preprocessing e modello insieme?**

- **A.** Occupa meno spazio
- **B.** Non si può applicare per errore una versione diversa
- **C.** È più veloce

<details>
<summary>Risposta</summary>

**B.** Un modello con lo scaler sbagliato non dà errori: dà previsioni sbagliate.

</details>

**2. Quando deve fermarsi una pipeline di addestramento?**

- **A.** Appena i dati violano il contratto
- **B.** Mai, meglio avere comunque un modello
- **C.** Solo se manca memoria

<details>
<summary>Risposta</summary>

**A.** Un fallimento visibile oggi costa meno di un modello addestrato su dati corrotti.

</details>

## Per approfondire

- [scikit-learn: Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)

---

[← 18. L'attenzione, un tensore alla volta](../../04-essential-deep-learning/18-attention/README.it.md) &nbsp;·&nbsp; [20. Esperimenti che si possono difendere →](../20-experiment-tracking/README.it.md)
