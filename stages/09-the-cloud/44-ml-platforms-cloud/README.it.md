[ML Engineer from scratch](../../../README.it.md) / [Il cloud](../README.it.md)

# Piattaforme ML sul cloud: SageMaker, Azure ML e model registry

Un notebook con GPU dimenticato acceso costa 1.285 dollari al mese. Ricostruisci in piccolo i quattro pezzi di ogni piattaforma, dal job di training all'endpoint, e impari a scegliere quello che costa meno.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/44-ml-platforms-cloud/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/ml-platforms-cloud)

## A cosa serve

Venerdì sera apri un notebook con GPU sul cloud, provi un'idea, chiudi il portatile e vai via. La macchina resta accesa. A fine mese il conto di quella sola dimenticanza è di **1.285 dollari**.

Nella lezione sul deploy hai messo online un container. Con quello puoi già fare quasi tutto. Un progetto di machine learning però ha bisogni suoi: una GPU per due ore e poi basta, un elenco dei modelli con la loro storia, qualcuno che approva prima della produzione.

Le **piattaforme ML** offrono questi pezzi già pronti. Negli annunci di lavoro compaiono con i loro nomi: **SageMaker** (AWS), **Azure Machine Learning**, **Vertex AI** (Google), **Databricks**. Sembrano quattro mondi diversi, ma sotto hanno la stessa struttura. Se la capisci una volta, passare dall'una all'altra vuol dire soprattutto cercare i nomi giusti nella documentazione.

In questa lezione ricostruisci i pezzi in piccolo, sul tuo computer. Poi fai i conti con i prezzi veri, perché su queste piattaforme la differenza tra una scelta e l'altra può essere di cento volte.

## Come funziona

### I quattro pezzi

![Notebook, job, registry, endpoint](figures/pieces.it.svg)

*Un modello attraversa sempre queste quattro stanze, da sinistra a destra.*

Attorno ci sono i dati, quasi sempre su un archivio di file come S3, e i permessi, che decidono chi può fare che cosa.

### Un job di training

Il **notebook** serve a provare. Il training vero va in un **job**: chiedi alla piattaforma una macchina di un certo tipo, le dici quale codice eseguire e su quali dati, e lei fa il resto.

![Che cosa succede in un job](figures/job.it.svg)

*Quello che non finisce nella cartella modello, o nei log, si perde.*

È un **contratto** tra te e la piattaforma, e ha tre regole:

1. i dati si leggono da una cartella, e il suo nome arriva in una **variabile d'ambiente**, un valore che il sistema passa al programma quando lo avvia;
2. i parametri arrivano dalla riga di comando;
3. il modello si scrive in un'altra cartella, anche questa indicata da una variabile.

Se il tuo script rispetta il contratto, gira uguale sul portatile, su una macchina con una GPU e su una con otto.

### Quanto costa una macchina

$$
\text{costo} = \text{ore accese} \times \text{prezzo all'ora}
$$

Conta il tempo **acceso**, non il tempo in cui lavora. Una GPU a 1,76 dollari l'ora costa $1{,}76 \times 730 = 1.285$ dollari al mese se resta sempre accesa (730 sono le ore di un mese) e $1{,}76 \times 20 = 35$ se la usi per venti job da un'ora.

![Tre conti per lo stesso lavoro](figures/costs.it.svg)

*Notebook su una macchina economica, training su una potente ma solo per il tempo che serve.*

### Macchine in offerta

I cloud vendono con forti sconti le macchine che in quel momento nessuno usa. Si chiamano **spot**. In cambio possono riprendersele quando vogliono, con pochissimo preavviso.

![Che cosa succede con un'interruzione](figures/spot.it.svg)

*Il checkpoint trasforma un'interruzione in un piccolo ritardo.*

La regola è semplice: **spot sì, ma con i checkpoint**. Un checkpoint è un salvataggio del modello a metà training, scritto fuori dalla macchina.

### Quattro modi di rispondere

| Modo | Come funziona | Adatto a |
|---|---|---|
| **Tempo reale** | Una o più macchine sempre accese | Molte richieste, risposta immediata |
| **Serverless** | Si accende quando arriva una richiesta, paghi i secondi | Traffico raro o irregolare |
| **Asincrono** | Le richieste vanno in coda, la risposta arriva dopo | File grandi, elaborazioni lunghe |
| **Batch** | Un job che elabora tutto e si spegne | Nessuno sta aspettando |

Il servizio in tempo reale di una piattaforma si chiama di solito **endpoint**: un indirizzo a cui mandare i dati e ricevere la previsione. Il serverless ha un difetto, il **cold start**: dopo una pausa la prima richiesta aspetta che il container parta, anche parecchi secondi.

### Il registro dei modelli

Nella lezione sugli esperimenti hai annotato ogni training. Il **model registry** è il passo dopo: contiene i modelli candidati alla produzione, numerati, con la loro storia.

![Versioni ed etichetta](figures/registry.it.svg)

*L'app chiede sempre "il champion", senza sapere che numero ha.*

Per ogni versione risponde a quattro domande: **quale** job l'ha prodotta, con **quali** dati e codice, **quanto** è buona, **chi** l'ha approvata. Questa storia si chiama **lineage**. Quando qualcosa va storto alle due di notte, è la differenza tra "sposto l'etichetta" e "chi si ricorda che modello c'era prima?".

## Scriviamo il codice

### Passo 1: una piattaforma in miniatura

`SCRIPT` è un file `train.py` come lo scriveresti davvero: legge le cartelle dalle variabili `SM_CHANNEL_TRAIN` e `SM_MODEL_DIR`, che sono i nomi usati da SageMaker. Prevede quali clienti andranno via.

`training_job` fa la parte della piattaforma: crea una cartella vuota al posto della macchina, copia i dati, lancia lo script, porta via il modello.

```python
import json, os, pathlib, subprocess, sys, tempfile
import numpy as np, pandas as pd

SCRIPT = '''
import argparse, json, os, pathlib
import joblib, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

args = argparse.ArgumentParser()
args.add_argument("--C", type=float, default=1.0)
args = args.parse_args()
data, out = pathlib.Path(os.environ["SM_CHANNEL_TRAIN"]), pathlib.Path(os.environ["SM_MODEL_DIR"])

d = pd.concat(pd.read_csv(f) for f in sorted(data.glob("*.csv")))
train, valid = d[d["day"] < 60], d[d["day"] >= 60]
x = ["calls", "age"]
model = LogisticRegression(C=args.C, max_iter=1000).fit(train[x], train["left"])
auc = roc_auc_score(valid["left"], model.predict_proba(valid[x])[:, 1])
joblib.dump(model, out / "model.joblib")
(out / "metrics.json").write_text(json.dumps({"auc": round(auc, 3)}))
print(f"rows {len(d)}  auc {auc:.3f}")
'''
cloud = pathlib.Path(tempfile.mkdtemp())                    # our pretend S3
(cloud / "data").mkdir(); (cloud / "code").mkdir()
(cloud / "code/train.py").write_text(SCRIPT)
rng = np.random.default_rng(0)
d = pd.DataFrame({"day": rng.integers(0, 90, 6000), "calls": rng.poisson(1.5, 6000),
                  "age": rng.integers(18, 90, 6000)})
risk = 1 / (1 + np.exp(1.2 - .9 * d["calls"] + .03 * d["age"]))
d["left"] = (rng.random(6000) < risk).astype(int)
d.to_csv(cloud / "data/customers.csv", index=False)

def training_job(name, params):
    """What the platform does: an empty machine, data in, script, model out, machine off."""
    machine = pathlib.Path(tempfile.mkdtemp())
    for folder in ("train", "model"): (machine / folder).mkdir()
    for f in (cloud / "data").iterdir():
        (machine / "train" / f.name).write_bytes(f.read_bytes())
    env = os.environ | {"SM_CHANNEL_TRAIN": str(machine / "train"),
                        "SM_MODEL_DIR": str(machine / "model")}
    options = [s for k, v in params.items() for s in (f"--{k}", str(v))]
    done = subprocess.run([sys.executable, str(cloud / "code/train.py"), *options],
                          env=env, capture_output=True, text=True)
    if done.returncode:
        return {"job": name, "status": "Failed", "log": done.stderr.strip().splitlines()[-1]}
    saved = cloud / "models" / name
    saved.mkdir(parents=True)
    for f in (machine / "model").iterdir():
        (saved / f.name).write_bytes(f.read_bytes())
    return {"job": name, "status": "Completed", "log": done.stdout.strip(),
            **json.loads((saved / "metrics.json").read_text())}

print(training_job("churn-001", {"C": 1.0}))
print(training_job("churn-002", {"C": "high"}))
```
```text
{'job': 'churn-001', 'status': 'Completed', 'log': 'rows 6000  auc 0.793', 'auc': 0.793}
{'job': 'churn-002', 'status': 'Failed', 'log': "train.py: error: argument --C: invalid float value: 'high'"}
```

Il primo job finisce e riporta la metrica. Il secondo ha un parametro sbagliato, `"high"` invece di un numero: fallisce, e l'unico modo di capire perché è leggere i log. Su un cloud vero l'errore arriva dopo qualche minuto di attesa per la macchina. Per questo conviene **provare lo script in locale** con pochi dati prima di lanciarlo.

### Passo 2: il conto del mese

Prezzi veri di SageMaker a Francoforte, dicembre 2026: 0,276 dollari l'ora per una macchina con 4 CPU, 1,76 per una con GPU.

```python
CPU, GPU = 0.276, 1.76                                      # dollars per hour, Frankfurt, Dec 2026
month = {"notebook with GPU, always on": GPU * 730,
         "the same, 8 hours for 21 days": GPU * 8 * 21,
         "CPU notebook 8 hours + 20 training jobs of 1 hour": CPU * 8 * 21 + GPU * 20}
for name, cost in month.items():
    print(f"{cost:7,.0f} dollars   {name}")
```
```text
  1,285 dollars   notebook with GPU, always on
    296 dollars   the same, 8 hours for 21 days
     82 dollars   CPU notebook 8 hours + 20 training jobs of 1 hour
```

Da 1.285 a 82 dollari senza rinunciare a niente. Il modo più semplice di risparmiare sul cloud è non tenere accese macchine che non lavorano. Tutte le piattaforme permettono di spegnere un notebook dopo un'ora di inattività: attivalo il primo giorno.

### Passo 3: conviene lo spot?

Simuliamo un training di 10 ore su macchine che vengono tolte in media ogni 6-7 ore, con uno sconto del 60%. Lo sconto vero cambia di continuo e dipende dal tipo di macchina.

```python
def spot(hours, per_hour, save_every, seed):
    """Hours paid to finish, on a machine that may be taken away at any moment."""
    r, done, paid = np.random.default_rng(seed), 0.0, 0.0
    while done < hours:
        lasts = r.exponential(1 / per_hour)                 # until the next interruption
        run = min(lasts, hours - done)
        paid += run
        reached = done + run
        done = hours if reached >= hours else reached // save_every * save_every
    return paid

for save_every, label in ((1000, "no checkpoint"), (1, "checkpoint every hour")):
    paid = np.mean([spot(10, .15, save_every, s) for s in range(2000)])
    print(f"{label:22} hours paid {paid:5.1f}   cost {paid * GPU * .4:5.1f} dollars")
print(f"{'normal machine':22} hours paid  10.0   cost {10 * GPU:5.1f} dollars")
```
```text
no checkpoint          hours paid  23.2   cost  16.4 dollars
checkpoint every hour  hours paid  10.8   cost   7.6 dollars
normal machine         hours paid  10.0   cost  17.6 dollars
```

Senza checkpoint servono in media 23 ore per farne 10, perché ogni interruzione riporta all'inizio. Lo sconto se ne va quasi tutto: 16,40 dollari contro 17,60. Con un checkpoint ogni ora le ore pagate sono 10,8 e il costo scende a 7,60, meno della metà.

### Passo 4: quale modo di servire

Lo stesso modello risponde in 0,2 secondi. Confrontiamo due macchine sempre accese, un servizio serverless e un job di mezz'ora ogni notte.

```python
def serving_costs(per_month, seconds=.2):
    """Dollars per month for the same model, offered in three ways."""
    return {"always on": 2 * CPU * 730,                     # two copies, in two buildings
            "serverless": per_month * seconds * .00008,     # 4 GB, paid by the second of work
            "nightly batch": 30 * .5 * CPU}                 # half an hour each night

for n in (10_000, 1_000_000, 50_000_000):
    prices = "   ".join(f"{k} {v:7,.2f}" for k, v in serving_costs(n).items())
    print(f"{n:>10,} requests: {prices}")
limit = 2 * CPU * 730 / (.2 * .00008)
print(f"always on costs less than serverless from {limit:,.0f} requests per month")
```
```text
    10,000 requests: always on  402.96   serverless    0.16   nightly batch    4.14
 1,000,000 requests: always on  402.96   serverless   16.00   nightly batch    4.14
50,000,000 requests: always on  402.96   serverless  800.00   nightly batch    4.14
always on costs less than serverless from 25,185,000 requests per month
```

![Costo dei tre modi](figures/serving.it.svg)

*Le due scale vanno di dieci in dieci. L'endpoint sempre acceso costa uguale anche senza utenti.*

Con 10.000 richieste al mese il serverless costa 16 **centesimi**, le macchine accese 403 dollari. Il pareggio arriva oltre i 25 milioni di richieste. Se poi le previsioni si possono preparare la notte, il batch costa 4 dollari.

Moltissimi modelli in azienda servono una volta al giorno. Un endpoint in tempo reale acceso per loro è lo spreco più frequente.

### Passo 5: il registro, con le regole

Tre regole: una versione nasce "in attesa"; chi l'ha addestrata non può approvarla; solo una versione approvata può diventare champion.

```python
class Registry:
    """Versions that never change, labels that move, and a rule on who may move them."""
    def __init__(self): self.versions, self.labels, self.history = [], {}, []
    def register(self, job, metrics, data, code, by):
        self.versions.append({"version": len(self.versions) + 1, "job": job, "auc": metrics,
                              "data": data, "code": code, "by": by, "status": "Pending"})
        return len(self.versions)
    def approve(self, version, by):
        v = self.versions[version - 1]
        if v["by"] == by:
            raise PermissionError(f"{by} trained it: someone else must approve")
        v["status"] = "Approved"
    def promote(self, version):
        if self.versions[version - 1]["status"] != "Approved":
            raise PermissionError(f"version {version} is not approved")
        self.history.append(self.labels.get("champion"))
        self.labels["champion"] = version
    def rollback(self):
        self.labels["champion"] = self.history.pop()

registry = Registry()
for job, auc, data in (("churn-001", .741, "2026-10"), ("churn-009", .755, "2026-11")):
    n = registry.register(job, auc, data, code="a41f9c", by="ada")
    for action in (lambda: registry.promote(n), lambda: registry.approve(n, "ada"),
                   lambda: registry.approve(n, "bruno"), lambda: registry.promote(n)):
        try: action()
        except PermissionError as e: print("refused:", e)
for k, v in registry.versions[registry.labels["champion"] - 1].items():
    print(f"  {k:8} {v}")
registry.rollback()
print("after the rollback: version", registry.labels["champion"])
```
```text
refused: version 1 is not approved
refused: ada trained it: someone else must approve
refused: version 2 is not approved
refused: ada trained it: someone else must approve
  version  2
  job      churn-009
  auc      0.755
  data     2026-11
  code     a41f9c
  by       ada
  status   Approved
after the rollback: version 1
```

Il registro blocca i tentativi sbagliati e racconta tutto della versione in uso: job, dati di novembre, codice `a41f9c`, chi l'ha addestrata. Il rollback è una riga e non cancella niente: la versione 2 resta lì, pronta da studiare.

La regola dei due paia d'occhi può sembrare burocrazia. In una banca o in un ospedale è spesso obbligatoria, e altrove evita che un modello finisca online di venerdì sera per distrazione.

### Passo 6: tante prove insieme

La ricerca dei parametri che conosci, ma con macchine in parallelo. Ogni prova dura mezz'ora.

```python
def search(max_jobs, together, minutes=30):
    """Random search: each group of jobs runs at the same time on separate machines."""
    r, best, clock, story = np.random.default_rng(3), 0, 0, []
    while max_jobs > 0:
        n = min(together, max_jobs)
        c = 10 ** r.uniform(-4, 3, n)
        auc = .755 - .012 * (np.log10(c) - .3) ** 2 + r.normal(0, .002, n)
        best, clock, max_jobs = max(best, auc.max()), clock + minutes, max_jobs - n
        story.append((clock, round(best, 3)))
    return clock, best, story

for together in (1, 4, 20):
    clock, best, _ = search(20, together)
    print(f"{together:2} at a time: {clock / 60:4.1f} hours   cost {20 * .5 * CPU:.2f} dollars   "
          f"best AUC {best:.3f}")
```
```text
 1 at a time: 10.0 hours   cost 2.76 dollars   best AUC 0.756
 4 at a time:  2.5 hours   cost 2.76 dollars   best AUC 0.757
20 at a time:  0.5 hours   cost 2.76 dollars   best AUC 0.756
```

Da 10 ore a mezz'ora, **allo stesso prezzo**, perché le ore-macchina sono le stesse. È una cosa che con un solo computer non puoi comprare.

C'è una sfumatura: i metodi come Optuna scelgono ogni prova guardando i risultati delle precedenti. Se partono tutte insieme non c'è niente da guardare, e la ricerca torna a essere casuale. Quattro o cinque prove alla volta sono di solito un buon compromesso.

Per eseguirlo: `python learn.py run 44`.

## In produzione

### Lo stesso job su SageMaker

Con la versione 3 della libreria Python. Lo script `train.py` è quello del passo 1, senza modifiche:

```python
from sagemaker.train.model_trainer import ModelTrainer
from sagemaker.train.configs import Compute, InputData, SourceCode, StoppingCondition

trainer = ModelTrainer(
    training_image=IMAGE,                                   # a container with scikit-learn inside
    role=ROLE,                                              # what the job may touch, nothing more
    source_code=SourceCode(source_dir="./src", entry_script="train.py"),
    compute=Compute(instance_type="ml.m5.large", instance_count=1),
    hyperparameters={"C": 1.0},
    stopping_condition=StoppingCondition(max_runtime_in_seconds=3600),   # an hour, then stop
)
trainer.train(input_data_config=[
    InputData(channel_name="train", data_source="s3://my-bucket/churn/train/")])
```

`channel_name="train"` è il motivo per cui la variabile si chiama `SM_CHANNEL_TRAIN`. `stopping_condition` è la tua assicurazione: un ciclo infinito costa al massimo un'ora.

Molti esempi in rete usano ancora la versione 2, con la classe `Estimator`. Nella 3 non c'è più: se copi un esempio e l'import fallisce, controlla prima di tutto la versione.

### Lo stesso job su Azure ML

```python
from azure.ai.ml import Input, MLClient, command
from azure.identity import DefaultAzureCredential

client = MLClient(DefaultAzureCredential(), SUBSCRIPTION, RESOURCE_GROUP, WORKSPACE)
job = command(
    code="./src",
    command="python train.py --data ${{inputs.train}} --C ${{inputs.C}}",
    inputs={"train": Input(type="uri_folder", path="azureml:churn-train:3"), "C": 1.0},
    environment="churn-env:2",                              # image and libraries, with a version
    compute="cpu-cluster",
)
client.jobs.create_or_update(job)
```

Il contratto è lo stesso con un dettaglio diverso: qui la cartella dei dati arriva come parametro, `--data`, e non come variabile. Anche i dati hanno una versione, `churn-train:3`.

### Il registro con MLflow

**MLflow** funziona da solo, su Databricks e dentro Azure ML, e anche SageMaker lo offre. Le etichette si chiamano **alias**:

```python
import mlflow
from mlflow import MlflowClient

mlflow.sklearn.log_model(model, name="model", registered_model_name="churn")

client = MlflowClient()
client.set_registered_model_alias("churn", "champion", 2)         # promote version 2
model = mlflow.sklearn.load_model("models:/churn@champion")       # what the app loads
```

### Un dizionario tra le piattaforme

| Che cosa | SageMaker | Azure ML | Vertex AI | Databricks |
|---|---|---|---|---|
| Job di training | Training job | Command job | Custom job | Job |
| Registro | Model Registry | Model registry | Model Registry | Unity Catalog con MLflow |
| Tempo reale | Real-time endpoint | Managed online endpoint | Endpoint | Model Serving |
| Batch | Batch Transform | Batch endpoint | Batch inference | Job |
| Pipeline | Pipelines | Pipelines | Pipelines | Jobs |

I nomi commerciali cambiano spesso; i concetti no. A un colloquio vale più "so che cosa deve garantire un registro" che ricordare a memoria un menu.

### Mettere online senza rischi

Su un endpoint possono convivere due modelli. Mandi al nuovo il 10% delle richieste, guardi errori e tempi, poi sali: è il canary della lezione sul deploy, già pronto. Alcune piattaforme sanno anche copiare le richieste al modello nuovo senza usarne le risposte: è lo **shadow**, un modo di provarlo con traffico vero e zero rischi.

### Permessi, dati, pulizia

- **Un ruolo per il job e uno per te.** Il job legge la cartella dei dati e scrive quella dei modelli. Non gli serve altro.
- **Stessa regione** per dati e macchine, altrimenti paghi il trasferimento e aspetti.
- **Un'etichetta di progetto** su ogni risorsa, per sapere chi ha speso che cosa.
- **Un avviso di spesa** prima ancora del primo job.
- **Alla fine cancella l'endpoint.** Eliminare il progetto dal tuo computer non spegne niente.

### Ti serve davvero una piattaforma?

Per un modello e una persona possono bastare un container, un job programmato e MLflow su una piccola macchina. Una piattaforma conviene quando servono GPU a ore, quando i modelli sono molti, o quando qualcuno deve poter controllare chi ha fatto che cosa. Il prezzo è legarsi un po' al fornitore. Per limitarlo tieni la logica in script normali, come `train.py`, e la parte specifica in un file a parte.

## Errori tipici

**Salvare il modello nella cartella sbagliata.** Il job finisce con successo, la macchina sparisce e il modello con lei. Controlla sempre che nella cartella di uscita ci sia qualcosa.

**Provare lo script per la prima volta sul cloud.** Cinque minuti di attesa per scoprire una virgola mancante. Fallo girare prima in locale con cento righe.

**Nessun limite di tempo.** Un training che non finisce mai si paga fino a quando qualcuno se ne accorge. Metti sempre un tempo massimo.

**Chiedere più quota all'ultimo momento.** Molti account nuovi partono con zero GPU disponibili. L'aumento si chiede con un modulo e può richiedere giorni.

**Registrare solo i pesi.** Senza la versione delle librerie il modello può non caricarsi più, o dare numeri diversi. Salva anche l'ambiente, e prova a ricaricarlo prima di approvarlo.

**Promuovere guardando una sola metrica.** L'AUC sale di un millesimo e il tempo di risposta raddoppia. Scrivi prima quali numeri devono essere rispettati, tutti insieme.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Piattaforma ML | Un insieme di servizi per addestrare, registrare e servire modelli |
| Job di training | Un training su una macchina creata apposta e poi spenta |
| Variabile d'ambiente | Un valore che il sistema passa al programma quando lo avvia |
| Macchina spot | Una macchina scontata che può essere tolta in qualsiasi momento |
| Checkpoint | Un salvataggio a metà training da cui ripartire |
| Endpoint | L'indirizzo a cui un modello risponde |
| Serverless | Si accende alla richiesta e si paga a secondi |
| Cold start | L'attesa della prima richiesta dopo una pausa |
| Model registry | L'archivio delle versioni candidate alla produzione |
| Lineage | Da quali dati, codice e job viene un modello |
| Alias | Un'etichetta che si sposta da una versione all'altra |
| Shadow | Il modello nuovo riceve il traffico vero, ma le sue risposte non si usano |

## Esercizio: Riprendere, scegliere, tornare indietro

Tre pezzi di una piattaforma ML, senza bisogno di un account.

- **`train`** esegue un training a passi e riparte da dove era arrivato. *Suggerimento: nel checkpoint salva quanti passi sono stati **completati**. Scrivi prima un file temporaneo, poi `os.replace`: se la macchina sparisce a metà, il vecchio checkpoint è ancora intero.*
- **`cheapest`** sceglie tra batch, serverless e macchine sempre accese. *Suggerimento: prima scarta i modi troppo lenti per chi aspetta, poi confronta i costi.*
- **`Registry`** tiene le versioni dei modelli e le regole per usarle. Chi ha addestrato non approva; una versione che peggiora una metrica non passa; una metrica **mancante** vale come peggiorata. *Suggerimento: conserva l'elenco dei champion in ordine. Il rollback toglie l'ultimo e non cancella nessuna versione.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 44
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un training dura 6 ore su una GPU da 1,76 dollari. Quanto costa normale? E su spot, con uno sconto del 70% e 1 ora di lavoro ripetuta? *Suggerimento: sullo spot paghi 7 ore al 30% del prezzo.*
2. **Ogni quanto salvare.** Nel passo 3 ogni checkpoint richiede 2 minuti. Aggiungi questo costo e trova l'intervallo migliore tra 5 minuti e 5 ore. *Suggerimento: salvare troppo spesso costa tempo, troppo di rado costa lavoro perso.*
3. **Metriche minime.** Aggiungi a `Registry` una regola: `approve` rifiuta una versione se l'AUC è più bassa di quella del champion o se manca la versione dei dati. *Suggerimento: alla prima versione non c'è ancora un champion.*
4. **MLflow vero.** Installa MLflow in locale, registra due versioni di un modello, assegna l'alias `champion`, scrivi un programma che carica "il champion" e poi fai il rollback. *Suggerimento: non serve nessun cloud, basta `mlflow ui`.*

**Hai finito quando** puoi cambiare modello in produzione senza toccare il codice dell'app, tornare indietro in un minuto e dire quanto costerà il prossimo mese prima che arrivi la fattura.

## Mettiti alla prova

**1. Che cosa succede alla macchina quando un job di training finisce?**

- **A.** Resta accesa in attesa del prossimo job
- **B.** Viene spenta, e resta solo ciò che è stato salvato fuori
- **C.** Diventa un endpoint

<details>
<summary>Risposta</summary>

**B.** Paghi solo i minuti del training. Per questo lo script deve scrivere il modello nella cartella giusta: il resto sparisce.

</details>

**2. Quando ha senso usare macchine spot?**

- **A.** Per un endpoint che deve rispondere sempre
- **B.** Per un training che salva un checkpoint ogni tanto
- **C.** Per i dati che non vuoi perdere

<details>
<summary>Risposta</summary>

**B.** Costano molto meno, ma possono sparire da un momento all'altro. Con i checkpoint si perde poco lavoro.

</details>

**3. Una previsione al mese per cliente, calcolata la notte. Che cosa scegli?**

- **A.** Un endpoint sempre acceso con due copie
- **B.** Un endpoint per ogni cliente
- **C.** Un job batch

<details>
<summary>Risposta</summary>

**C.** Nessuno aspetta la risposta, quindi basta una macchina per mezz'ora. Nella lezione: 4 dollari al mese contro 403.

</details>

**4. In un model registry, come fai il rollback?**

- **A.** Sposti l'etichetta champion sulla versione precedente
- **B.** Riaddestri il modello vecchio
- **C.** Cancelli la versione nuova

<details>
<summary>Risposta</summary>

**A.** Le versioni non si toccano mai. Cambia solo l'etichetta, e l'app carica la versione che la porta.

</details>

**5. Lanci 20 prove in parallelo invece che una alla volta. Il costo delle macchine…**

- **A.** È venti volte più alto
- **B.** È venti volte più basso
- **C.** È lo stesso, ma finisci molto prima

<details>
<summary>Risposta</summary>

**C.** Le ore-macchina sono le stesse. È uno dei vantaggi veri del cloud, a patto di mettere un limite al numero di prove.

</details>

## Per approfondire

- [SageMaker Python SDK](https://sagemaker.readthedocs.io/en/stable/)
- [Azure Machine Learning: train a model](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-train-model)
- [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)

---

[← 43. Deploy sul cloud: container, Kubernetes e Terraform](../43-cloud-deploy/README.it.md) &nbsp;·&nbsp; [45. A/B test: il modello nuovo serve davvero? →](../../10-monitoring-and-improving/45-ab-testing/README.it.md)
