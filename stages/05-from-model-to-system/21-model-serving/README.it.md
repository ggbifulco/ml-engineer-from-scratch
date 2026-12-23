[ML Engineer from scratch](../../../README.it.md) / [Dal modello al sistema](../README.it.md)

# Mettere un modello dietro un'API

Contratti, test, container e rilasci che si possono annullare.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/21-model-serving/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/model-serving)

## Perché ti serve

Un modello crea valore quando qualcosa lo usa. Il passaggio da file a servizio aggiunge problemi nuovi: ingressi malformati, picchi di traffico, versioni che convivono, un rilascio andato male alle 18 di venerdì.

## Come funziona

Prima scelta, **quando** calcolare: in batch se la risposta può aspettare, in tempo reale se dipende da ciò che l'utente sta facendo ora.

Per un'API servono cinque cose: uno **schema** che rifiuta ingressi impossibili, il modello caricato **una volta** all'avvio, controlli di **salute** separati, la **versione** in ogni risposta, un registro delle previsioni.

Il rilascio procede per gradi: **ombra** (il nuovo modello riceve una copia del traffico, le sue risposte non si usano), **canary** (una piccola quota reale), poi tutti. A ogni passo il ritorno indietro deve essere un comando.

## Costruiscilo

Un servizio con validazione, controlli di salute, modello ombra e test, senza avviare alcun server.

```python
from contextlib import asynccontextmanager
import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
X = np.c_[rng.uniform(18, 90, 2000), rng.uniform(0, 5000, 2000)]
y = (X[:, 0] / 90 - X[:, 1] / 5000 + rng.normal(0, .2, 2000) > 0).astype(int)
trained = {"v1": LogisticRegression(max_iter=500).fit(X[:200], y[:200]),
           "v2": LogisticRegression(max_iter=500).fit(X, y)}

MODELS, SHADOW_LOG = {}, []

@asynccontextmanager
async def lifespan(app):
    MODELS.update(live=("v1", trained["v1"]), shadow=("v2", trained["v2"]))   # load once, not per request
    yield
    MODELS.clear()

app = FastAPI(lifespan=lifespan)

class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")              # a typo in a field name must not pass silently
    age: int = Field(ge=16, le=110)
    balance: float = Field(ge=-1e5, le=1e7)

class Prediction(BaseModel):
    probability: float
    version: str

def score(slot, c):
    version, model = MODELS[slot]
    return version, float(model.predict_proba([[c.age, c.balance]])[0, 1])

@app.get("/live")
def live(): return {"ok": True}

@app.get("/ready")
def ready():
    if "live" not in MODELS: raise HTTPException(503, "model not loaded")
    return {"version": MODELS["live"][0]}

@app.post("/predict")
def predict(c: Customer, later: BackgroundTasks) -> Prediction:
    version, p = score("live", c)
    later.add_task(lambda: SHADOW_LOG.append((p, score("shadow", c)[1])))      # never delays the user
    return Prediction(probability=round(p, 4), version=version)

with TestClient(app) as client:
    print(client.get("/ready").json())
    print(client.post("/predict", json={"age": 70, "balance": 300}).json())
    print("age 700  ->", client.post("/predict", json={"age": 700, "balance": 300}).status_code)
    print("typo     ->", client.post("/predict", json={"age": 70, "balanse": 300}).status_code)
    for a, b in X[:100]: client.post("/predict", json={"age": int(a), "balance": float(b)})
gap = np.array(SHADOW_LOG)
print(f"shadow compared on {len(gap)} requests, mean gap {np.abs(gap[:, 0] - gap[:, 1]).mean():.3f}, "
      f"decisions that would flip {((gap > .5)[:, 0] != (gap > .5)[:, 1]).mean():.0%}")
```

Eseguilo: `python learn.py run 21`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
{'version': 'v1'}
{'probability': 0.9971, 'version': 'v1'}
age 700  -> 422
typo     -> 422
shadow compared on 101 requests, mean gap 0.023, decisions that would flip 3%
```

## In produzione

Nel container usa un'immagine di base piccola, un utente non root e dipendenze fissate. Decidi se il modello sta dentro l'immagine (semplice, versione unica) o viene scaricato all'avvio (immagini leggere, avvio lento). Imposta un timeout e una risposta di riserva per quando il modello non risponde: una regola semplice è meglio di una pagina di errore.

## Dove si rompe

- **Funzioni `async` con calcolo pesante.** Bloccano tutte le altre richieste. Per lavoro di CPU usa funzioni normali, come qui.
- **Versioni di libreria diverse** tra addestramento e servizio. Il modello si carica con un avviso e risponde in modo diverso.
- **Nessun registro delle previsioni.** Quando arriveranno le etichette vere non avrai nulla con cui confrontarle.

## Esercizio: Cambiare modello senza perdere richieste

Pubblicare una nuova versione dovrebbe essere noioso. Scrivi il contenitore del modello attivo: valida un candidato prima di esporlo, lo sostituisce in un solo passo mentre altri thread fanno previsioni, può tornare indietro, e lascia che un modello **ombra** veda il traffico reale senza effetti sugli utenti.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 21
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Pubblica un modello in un container su un servizio cloud gratuito. **È fatto quando** passi da v1 a v2 e ritorno senza una richiesta fallita, mentre uno script continua a interrogare l'API.

## Controlla di aver capito

**1. Le previsioni servono una volta al giorno per tutti i clienti. Cosa costruisci?**

- **A.** Un'API in tempo reale
- **B.** Un processo batch che scrive una tabella
- **C.** Un sistema in streaming

<details>
<summary>Risposta</summary>

**B.** Il batch è più semplice, economico e facile da rifare. Il tempo reale va giustificato.

</details>

**2. Differenza tra liveness e readiness?**

- **A.** Nessuna
- **B.** Readiness misura la latenza
- **C.** Liveness: il processo è vivo. Readiness: il modello è caricato e può ricevere traffico

<details>
<summary>Risposta</summary>

**C.** Confonderle manda richieste a un servizio che sta ancora caricando i pesi.

</details>

## Per approfondire

- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Docker: Building best practices](https://docs.docker.com/build/building/best-practices/)

---

[← 20. Esperimenti che si possono difendere](../20-experiment-tracking/README.it.md) &nbsp;·&nbsp; [22. Lo scarto tra training e produzione →](../22-training-serving-skew/README.it.md)
