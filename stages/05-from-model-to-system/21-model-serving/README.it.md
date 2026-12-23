[ML Engineer from scratch](../../../README.it.md) / [Dal modello alla produzione](../README.it.md)

# Esporre un modello con un'API

Schemi, test, container e deploy da cui si può sempre tornare indietro.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/21-model-serving/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/model-serving)

## A cosa serve

Un modello crea valore solo quando qualcuno lo usa. Passando da un file a un servizio arrivano problemi nuovi: input malformati, picchi di traffico, più versioni attive insieme, un deploy andato male alle 18 di venerdì.

## Come funziona

La prima scelta è **quando** calcolare le predizioni: in batch se la risposta può aspettare, in tempo reale se dipende da quello che l'utente sta facendo in quel momento.

Un'API ha bisogno di cinque cose: uno **schema** che rifiuta gli input impossibili, il modello caricato **una sola volta** all'avvio, **health check** separati, la **versione** in ogni risposta e un log delle predizioni.

Il rilascio si fa per gradi: prima in **shadow** (il nuovo modello riceve una copia del traffico, ma le sue risposte non vengono usate), poi in **canary** (una piccola quota di traffico reale), infine per tutti. A ogni passo il rollback deve richiedere un solo comando.

## Scriviamo il codice

Scriviamo un servizio con validazione, health check, modello in shadow e test, senza dover avviare nessun server.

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

Per eseguirlo: `python learn.py run 21`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
{'version': 'v1'}
{'probability': 0.9971, 'version': 'v1'}
age 700  -> 422
typo     -> 422
shadow compared on 101 requests, mean gap 0.023, decisions that would flip 3%
```

## In produzione

Per il container usa un'immagine di base piccola, un utente non root e dipendenze con versioni bloccate. Decidi se mettere il modello dentro l'immagine (più semplice, con una sola versione da gestire) o scaricarlo all'avvio (immagini leggere, partenza più lenta). Imposta un timeout e una risposta di fallback per quando il modello non risponde: una regola semplice è meglio di una pagina di errore.

## Errori tipici

- **Funzioni `async` con calcoli pesanti.** Bloccano tutte le altre richieste. Per il lavoro di CPU usa funzioni normali, come qui.
- **Versioni diverse delle librerie** tra training e serving. Il modello si carica con un warning e dà risposte diverse.
- **Nessun log delle predizioni.** Quando arriveranno le etichette vere, non avrai niente con cui confrontarle.

## Esercizio: Cambiare modello senza perdere richieste

Pubblicare una nuova versione dovrebbe essere un'operazione noiosa. Scrivi la classe che gestisce il modello attivo: controlla il nuovo modello prima di esporlo, fa lo scambio in un colpo solo mentre altri thread chiedono predizioni e permette il rollback. Deve anche supportare un modello in **shadow**, che vede il traffico reale senza effetti sugli utenti.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 21
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Pubblica un modello in un container su un servizio cloud gratuito. **Hai finito quando** passi da v1 a v2 e torni indietro senza perdere neanche una richiesta, mentre uno script continua a chiamare l'API.

## Mettiti alla prova

**1. Le predizioni servono una volta al giorno per tutti i clienti. Che cosa costruisci?**

- **A.** Un'API in tempo reale
- **B.** Un processo batch che scrive in una tabella
- **C.** Un sistema in streaming

<details>
<summary>Risposta</summary>

**B.** Il batch è più semplice, costa meno ed è facile da rilanciare. Il tempo reale va giustificato.

</details>

**2. Che differenza c'è tra liveness e readiness?**

- **A.** Nessuna
- **B.** La readiness misura la latenza
- **C.** Liveness: il processo è vivo. Readiness: il modello è caricato e può ricevere traffico

<details>
<summary>Risposta</summary>

**C.** Se le confondi, mandi richieste a un servizio che sta ancora caricando i pesi.

</details>

## Per approfondire

- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Docker: Building best practices](https://docs.docker.com/build/building/best-practices/)

---

[← 20. Experiment tracking e confronti affidabili](../20-experiment-tracking/README.it.md) &nbsp;·&nbsp; [22. Training-serving skew: quando offline e produzione non coincidono →](../22-training-serving-skew/README.it.md)
