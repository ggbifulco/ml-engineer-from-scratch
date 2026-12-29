[ML Engineer from scratch](../../../README.it.md) / [Il cloud](../README.it.md)

# Deploy sul cloud: container, Kubernetes e Terraform

Dove far girare un'app AI, quante copie servono e chi le rimette in piedi quando cadono. Scrivi in miniatura il ciclo di Kubernetes, un autoscaler e il piano di Terraform, poi vedi quelli veri.

[English](README.md) · Italiano &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/45-cloud-deploy/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/cloud-deploy)

## A cosa serve

Hai un'immagine Docker che funziona. Il tuo PC però la sera si spegne, e i clienti scrivono anche alle undici.

Serve un computer sempre acceso, da qualche parte. Nella lezione sulle basi del cloud hai visto come affittarlo, chi può toccarlo e quanto costa. Ora devi farci girare la tua app, e rispondere a quattro domande nuove:

- **dove**: una macchina, un container gestito, un servizio AI già pronto?
- **quante copie**, sapendo che alle tre di notte non c'è nessuno e a mezzogiorno arrivano tutti?
- **chi se ne accorge** quando una si blocca?
- **come lo rifaccio**, uguale, se domani devo spostare tutto o un collega deve capire com'è fatto?

Pensa alla gestione di un ristorante. Il direttore non cucina e non serve: decide che in sala devono esserci tre camerieri. Se uno si ammala, ne chiama un altro. Il sabato sera ne mette sei. **Kubernetes** è quel direttore. **Terraform** è la pianta del locale, con scritto dove va ogni cosa: con quella puoi aprirne un secondo identico.

In questa lezione li costruisci in miniatura, tutti e due. Dopo, i file veri non saranno più una lista di parole misteriose.

Ti servono un'API, un'immagine Docker e le basi del cloud: hai visto tutto nelle lezioni precedenti.

## Come funziona

### Quattro modi di stare sul cloud

![Quanto resta a te](figures/ladder.it.svg)

*Scendendo hai meno lavoro e meno controllo.*

| Modo | AWS | Azure | Google Cloud | Quando |
|---|---|---|---|---|
| macchina virtuale | EC2 | Virtual Machines | Compute Engine | GPU particolari, esigenze insolite |
| Kubernetes | EKS | AKS | GKE | tanti servizi, un gruppo che li gestisce |
| container serverless | ECS con Fargate | Container Apps | Cloud Run | **la scelta giusta per cominciare** |
| servizio AI | Bedrock | Foundry | Vertex AI | il modello, senza gestire GPU |

*Serverless* non vuol dire senza server: vuol dire che non li vedi. Consegni l'immagine, e il cloud avvia le copie che servono. Alcuni arrivano fino a zero quando non c'è nessuno.

L'ultima riga si combina con le altre. La tua app gira in un container, e per il modello chiama Bedrock, Foundry o Vertex AI. Molte aziende preferiscono così perché contratto, permessi e fattura sono quelli che hanno già.

### Quante copie?

Se in un bar entrano 2 persone al minuto e ognuna resta 10 minuti, dentro ce ne sono in media 20. È la **legge di Little**, e vale anche per le richieste: in corso = arrivi × durata. Basta dividere per quante ne regge una copia:

$$
N = \left\lceil \frac{\lambda \cdot W}{c \cdot u} \right\rceil
$$

- $\lambda \cdot W$ sono le richieste in corso;
- $c$ è quante ne tiene insieme una copia, da misurare con una prova;
- $u$ è quanto vuoi riempirla, per esempio 0,7: il 30% libero assorbe gli scossoni;
- $\lceil\;\rceil$ significa "arrotonda per eccesso".

Con 10 arrivi al secondo, 8 secondi di durata e $c = 40$: $80 / 28 = 2{,}86$, cioè 3 copie. Se dimezzi la durata ne bastano 2. **Rendere più veloce la risposta è anche un modo per pagare meno macchine.**

### Il ciclo che mantiene la promessa

A Kubernetes non dici "avvia una copia". Dici "**voglio** tre copie della versione af8e". È un modo di comandare chiamato *dichiarativo*: descrivi il risultato, non le mosse.

![Il ciclo che mantiene la promessa](figures/loop.it.svg)

*Se una copia muore alle quattro di notte, il ciclo se ne accorge e la sostituisce.*

Quel ciclo si chiama **riconciliazione**. È sempre lo stesso, sia per un guasto sia per un aggiornamento sia quando chiedi più copie: ogni volta c'è una differenza tra voluto e trovato, e qualcuno la azzera.

Le parole che incontrerai:

| Parola | Che cos'è |
|---|---|
| **pod** | una copia in esecuzione, con il suo container |
| **deployment** | la promessa: quale immagine, quante copie |
| **service** | l'indirizzo fisso che distribuisce le richieste tra i pod |
| **node** | una macchina del cluster |

### Vivo, o pronto?

Il direttore passa in sala e chiede "tutto bene?". Sono due domande diverse:

- **liveness**: sei vivo? Se la risposta è no, la copia viene **riavviata**;
- **readiness**: sei pronto? Se la risposta è no, la copia non riceve richieste, ma **nessuno la tocca**.

Confonderle crea uno dei guasti più tipici delle app AI. Il provider del modello si ferma per tre minuti. Se la liveness prova a chiamare il modello, tutte le copie risultano morte insieme e vengono riavviate insieme.

![Dodici minuti, con un guasto in mezzo](figures/probes.it.svg)

*Nella seconda riga il servizio resta in piedi, e dice almeno "riprova fra poco".*

La regola: la liveness controlla solo **se stessa**, cioè se il processo risponde. È il motivo per cui `/health` della tua API non chiama nessuno.

### Seguire il traffico

L'**autoscaler** cambia il numero di copie da solo. La formula di Kubernetes è una proporzione:

$$
N_{\text{voluto}} = \left\lceil N \cdot \frac{\text{misurato}}{\text{obiettivo}} \right\rceil
$$

Se ogni copia ha 56 richieste in corso e ne vorresti 28, il rapporto è 2: servono il doppio delle copie.

Il punto delicato è **che cosa** misurare. Quasi tutti gli esempi usano la CPU, cioè quanto lavora il processore. Ma un'app AI passa il tempo ad aspettare il modello: può avere 100 richieste aperte, essere al collasso e mostrare una CPU al 30%.

![Con la misura sbagliata le copie non aumentano mai](figures/autoscale.it.svg)

*Stesso traffico, stessa formula. Cambia solo il numero che le si dà.*

Anche con la misura giusta c'è un momento scoperto: tra "servono più copie" e "sono pronte" passa un po' di tempo. Per questo si tiene sempre qualche copia di riserva.

### A consumo o sempre acceso?

Pagare a consumo costa zero con zero utenti. Una copia sempre accesa costa uguale anche se non la usa nessuno. Il punto di pareggio è

$$
R^* = \frac{\text{costo fisso al mese}}{\text{costo di una richiesta}}
$$

![Pagare a consumo o tenere sempre acceso?](figures/cost.it.svg)

*Sotto il punto di pareggio conviene il consumo. I gradini sono le copie che si aggiungono.*

C'è un altro prezzo, non scritto in fattura. Se il servizio si spegne del tutto, la prima persona che arriva aspetta che si riaccenda. È la **partenza a freddo** (*cold start*): qualche secondo per un'API, anche minuti se bisogna caricare un modello su una GPU.

### La pianta del locale

Potresti creare tutto cliccando nel sito del cloud. Funziona, finché qualcuno non chiede: "com'è configurato?", oppure "ne serve uno uguale per le prove".

Con l'**infrastructure as code** scrivi in un file che cosa deve esistere, e uno strumento lo crea. **Terraform** è il più diffuso. Lavora in due tempi:

1. `plan` confronta il file con lo **stato**, cioè il registro di ciò che ha già creato, e **mostra** le differenze;
2. `apply` le esegue.

Il primo tempo è quello prezioso. Alcune modifiche si fanno al volo, altre obbligano a **distruggere e ricreare**. Per un container non cambia niente. Per un database vuol dire perdere i dati.

## Scriviamo il codice

Scriviamo in Python le stesse decisioni che prendono Kubernetes e Terraform. Niente cloud, niente conto da pagare.

### Passo 1: quante copie servono

`day` contiene le richieste al secondo di ogni ora, da mezzanotte.

```python
from math import ceil

def copies(per_second, seconds, each, full=0.7):
    """Requests in progress / requests one copy holds, without filling it to 100%."""
    return max(1, ceil(per_second * seconds / (each * full)))

print("10 requests a second, 8 s each, 40 per copy:", copies(10, 8, 40), "copies")
print("same traffic, answers in 4 s               :", copies(10, 4, 40), "copies")
day = [.5, .5, .5, .5, .5, 1, 3, 8, 15, 22, 25, 25, 20, 18, 22, 25, 24, 20, 15, 10, 8, 5, 2, 1]
needed = [copies(x, 8, 40) for x in day]                  # one value per hour
print("copies hour by hour:", needed)
fixed, elastic = 24 * max(needed), sum(needed)
print(f"always at the peak: {fixed} hours of machine. Following the traffic: {elastic} "
      f"({1 - elastic / fixed:.0%} less)")
```
```text
10 requests a second, 8 s each, 40 per copy: 3 copies
same traffic, answers in 4 s               : 2 copies
copies hour by hour: [1, 1, 1, 1, 1, 1, 1, 3, 5, 7, 8, 8, 6, 6, 7, 8, 7, 6, 5, 3, 3, 2, 1, 1]
always at the peak: 192 hours of machine. Following the traffic: 93 (52% less)
```

Di notte basta una copia, a mezzogiorno ne servono 8. Tenerne 8 sempre accese significa pagare più del doppio di quanto serve.

### Passo 2: il ciclo di Kubernetes in quindici righe

`desired` è quello che vogliamo, `running` quello che c'è. Dopo il primo giro cancelliamo una copia a mano, come farebbe una macchina che si rompe.

```python
def reconcile(desired, running):
    """One turn of the loop: compares what we want with what is there, and corrects."""
    actions = []
    for name in [n for n, version in running.items() if version != desired["version"]]:
        actions.append(f"stop {name}"); del running[name]
    while len(running) > desired["copies"]:
        name, _ = running.popitem(); actions.append(f"stop {name}")
    while len(running) < desired["copies"]:
        reconcile.count += 1
        name = f"api-{reconcile.count}"
        running[name] = desired["version"]; actions.append(f"start {name}")
    return actions or ["nothing to do"]

reconcile.count = 0
desired, running = {"copies": 3, "version": "v1"}, {}
print("first time     :", reconcile(desired, running))
print("again          :", reconcile(desired, running))
del running["api-2"]                                      # a machine breaks at night
print("after a failure:", reconcile(desired, running), list(running))
```
```text
first time     : ['start api-1', 'start api-2', 'start api-3']
again          : ['nothing to do']
after a failure: ['start api-4'] ['api-1', 'api-3', 'api-4']
```

Il secondo giro non fa niente, ed è giusto così: un ciclo del genere si può ripetere mille volte senza danni. Nel terzo nessuno ha detto "è caduta api-2": la differenza tra 3 e 2 è bastata.

Nota i nomi. La copia nuova è `api-4`, non una `api-2` riparata. Le copie sono **usa e getta**, quindi non devono custodire niente di prezioso.

### Passo 3: il guasto di qualcun altro

Il provider del modello è fermo dal minuto 3 al 5 compreso. Confrontiamo le due liveness.

```python
def simulate(liveness_asks_the_model, minutes=12):
    """The model provider is down from minute 3 to minute 6. Three copies, 2 minutes to restart."""
    back, served = [0, 0, 0], []                          # minute when each copy is up again
    for minute in range(minutes):
        provider = not 3 <= minute < 6
        up = [i for i in range(3) if back[i] <= minute]
        if liveness_asks_the_model and not provider:
            for i in up: back[i] = minute + 2             # "not alive": restarted
            up = []
        served.append("model" if up and provider else "message" if up else "-")
    return served

for asks in (True, False):
    served = simulate(asks)
    marks = {"model": "M", "message": "m", "-": "."}
    print(f"liveness asks the model: {str(asks):5s} {''.join(marks[s] for s in served)}  "
          f"minutes with no answer at all: {served.count('-')}")
print("M = normal answer, m = 'try again shortly', . = the service is unreachable")
```
```text
liveness asks the model: True  MMM....MMMMM  minutes with no answer at all: 4
liveness asks the model: False MMMmmmMMMMMM  minutes with no answer at all: 0
M = normal answer, m = 'try again shortly', . = the service is unreachable
```

Nel primo caso i clienti trovano il servizio irraggiungibile per 4 minuti, uno in più del guasto vero, perché le copie stavano ancora ripartendo. Nel secondo hanno sempre avuto una risposta, magari con il modello di riserva.

### Passo 4: aggiornare senza spegnere

Le copie si sostituiscono una alla volta. La versione "cattiva" si avvia ma non riesce a rispondere, per esempio perché manca una chiave.

```python
def roll_out(copies, starts_well, checks_readiness):
    """Replaces one copy at a time. A new copy gets traffic only when it says it is ready."""
    old, new, story = copies, 0, []
    while old:
        if checks_readiness and not starts_well:
            story.append(f"{old} old, {new} new: the new copy is never ready, we stop here")
            break
        old, new = old - 1, new + 1
        story.append(f"{old} old, {new} new")
    working = old + (new if starts_well else 0)
    return story, working

for good, checks in ((True, True), (False, False), (False, True)):
    story, working = roll_out(3, good, checks)
    print(f"version {'good' if good else 'bad':4s} readiness {str(checks):5s}:", " | ".join(story))
    print(f"    copies able to answer: {working} of 3")
```
```text
version good readiness True : 2 old, 1 new | 1 old, 2 new | 0 old, 3 new
    copies able to answer: 3 of 3
version bad  readiness False: 2 old, 1 new | 1 old, 2 new | 0 old, 3 new
    copies able to answer: 0 of 3
version bad  readiness True : 3 old, 0 new: the new copy is never ready, we stop here
    copies able to answer: 3 of 3
```

Senza readiness l'aggiornamento arriva in fondo e nessuna copia funziona. Con la readiness si ferma alla prima, e gli utenti non si accorgono di niente. Sono tre righe di configurazione.

### Passo 5: l'autoscaler

Il traffico passa da 2 a 25 richieste al secondo in cinque minuti. Una copia nuova ne impiega due per partire. Ogni copia regge al massimo 40 richieste insieme.

```python
def autoscale(traffic, metric, target, start_minutes=2, lowest=2, highest=20):
    """Kubernetes' rule: copies x measured / wanted. New copies take a while to start."""
    ready, starting, story = lowest, [], []
    for minute, per_second in enumerate(traffic):
        ready += sum(n for when, n in starting if when == minute)
        starting = [(when, n) for when, n in starting if when > minute]
        load = per_second * 8 / ready                     # requests in progress in each copy
        measured = load if metric == "requests" else 5 + load / 4      # CPU, in percent
        total = ready + sum(n for _, n in starting)
        wanted = min(highest, max(lowest, ceil(ready * measured / target)))
        if wanted > total: starting.append((minute + start_minutes, wanted - total))
        story.append((ready, load))
    return story

traffic = [2] * 4 + [4, 8, 14, 20, 25] + [25] * 9
for metric, target in (("cpu", 60), ("requests", 28)):
    story = autoscale(traffic, metric, target)
    over = sum(load > 40 for _, load in story)
    print(f"{metric:8s} copies: {' '.join(str(r) for r, _ in story)}")
    print(f"         busiest copy: {max(l for _, l in story):.0f} requests, "
          f"minutes over the limit of 40: {over}")
```
```text
cpu      copies: 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2
         busiest copy: 100 requests, minutes over the limit of 40: 12
requests copies: 2 2 2 2 2 2 2 3 4 6 8 8 8 8 8 8 8 8
         busiest copy: 56 requests, minutes over the limit of 40: 3
```

Guardando la CPU le copie restano 2 per tutto il tempo, con 100 richieste addosso a ognuna. Il grafico della CPU, intanto, è rassicurante: 30%.

Guardando le richieste si arriva a 8. Restano 3 minuti difficili, perché il traffico è salito più in fretta delle copie. Se quel picco è prevedibile, per esempio ogni giorno alle nove, conviene avviarle prima.

### Passo 6: il piano di Terraform

`state` è ciò che esiste, `wanted` ciò che descrive il nuovo file.

```python
def plan(wanted, state):
    """What has to change to go from the world as it is to the one described in the files."""
    out = []
    for name in sorted(wanted.keys() | state.keys()):
        if name not in state: out.append(("+ create", name, ""))
        elif name not in wanted: out.append(("- destroy", name, ""))
        else:
            for field in wanted[name]:
                a, b = state[name].get(field), wanted[name][field]
                if a == b: continue
                forced = field == "region"                # a live resource cannot move
                out.append(("-/+ replace" if forced else "~ change", name, f"{field}: {a} -> {b}"))
    return out

state = {"service": {"copies": 2, "image": "api:9972ee6d"},
         "database": {"region": "eu-west", "gb": 50}}
wanted = {"service": {"copies": 3, "image": "api:af8e3208"},
          "database": {"region": "eu-south", "gb": 50}, "bucket": {"region": "eu-west"}}
for action, name, detail in plan(wanted, state): print(f"{action:12s} {name:9s} {detail}")
dangerous = [name for action, name, _ in plan(wanted, state)
             if action[0] == "-" and name == "database"]
print("stop and ask a person:", dangerous)
```
```text
+ create     bucket
-/+ replace  database  region: eu-west -> eu-south
~ change     service   copies: 2 -> 3
~ change     service   image: api:9972ee6d -> api:af8e3208
stop and ask a person: ['database']
```

Tre modifiche tranquille e una pericolosa, in mezzo alle altre. Chi ha cambiato la regione voleva solo "spostare il database più vicino". Lo strumento, però, l'avrebbe cancellato e ricreato vuoto. Leggere il piano richiede un minuto.

### Passo 7: a consumo o sempre acceso

Prezzi inventati ma verosimili. Una copia serve 20 richieste insieme, quindi ogni richiesta paga un ventesimo del tempo.

```python
SECOND, ALWAYS = 0.00006, 60.0       # euros: one second of use, one copy on for a month (made up)
TOGETHER = 20                        # requests one copy handles at the same time

def by_use(requests, seconds=8): return requests * seconds / TOGETHER * SECOND
def always_on(requests, seconds=8):
    return ALWAYS * copies(requests / (30 * 86400), seconds, TOGETHER)

for requests in (10_000, 1_000_000, 2_500_000, 20_000_000):
    print(f"{requests:11,} requests a month: by use {by_use(requests):7.2f} euro, "
          f"always on {always_on(requests):7.2f}")
print(f"even at {ALWAYS / by_use(1):,.0f} requests")
```
```text
     10,000 requests a month: by use    0.24 euro, always on   60.00
  1,000,000 requests a month: by use   24.00 euro, always on   60.00
  2,500,000 requests a month: by use   60.00 euro, always on   60.00
 20,000,000 requests a month: by use  480.00 euro, always on  300.00
even at 2,500,000 requests
```

Con 10.000 richieste al mese paghi 24 centesimi. Il pareggio arriva a due milioni e mezzo. La maggior parte dei progetti non ci arriva mai, eppure molti partono da un cluster sempre acceso.

Attenzione a non perdere le proporzioni: con 8 secondi di risposta, il costo del **modello** è di solito molto più alto di quello del container. È lì che si risparmia davvero.

Per eseguirlo: `python learn.py run 45`.

## In produzione

### Lo stesso servizio su Kubernetes

Ora questo file dovrebbe essere leggibile. Ogni riga è una cosa che hai scritto in miniatura.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: { name: shop-api }
spec:
  replicas: 3                                   # step 2: what we want
  selector: { matchLabels: { app: shop-api } }
  strategy:
    rollingUpdate: { maxUnavailable: 0, maxSurge: 1 }     # step 4: one at a time
  template:
    metadata: { labels: { app: shop-api } }
    spec:
      terminationGracePeriodSeconds: 60         # lets streams in progress finish
      containers:
        - name: api
          image: registry.example.com/shop-api:af8e3208
          ports: [{ containerPort: 8000 }]
          envFrom: [{ secretRef: { name: shop-api-keys } }]
          resources:
            requests: { cpu: 250m, memory: 512Mi }
            limits: { memory: 1Gi }
          livenessProbe:                        # step 3: asks only the service itself
            httpGet: { path: /health, port: 8000 }
            periodSeconds: 10
          readinessProbe:                       # keys loaded, database reachable
            httpGet: { path: /ready, port: 8000 }
            periodSeconds: 5
```

`terminationGracePeriodSeconds` merita attenzione: quando una copia viene sostituita può avere venti risposte in streaming aperte. Questo è il tempo che le resta per finirle.

### Con Terraform, su un container serverless

Lo stesso servizio su Cloud Run. Per Container Apps e Fargate cambiano i nomi, le idee no.

```hcl
resource "google_cloud_run_v2_service" "api" {
  name     = "shop-api"
  location = "europe-west1"

  template {
    scaling {
      min_instance_count = 1     # no cold start for the first customer
      max_instance_count = 10    # a cap on spending too
    }
    max_instance_request_concurrency = 40
    timeout                          = "120s"

    containers {
      image = "europe-docker.pkg.dev/my-project/apps/shop-api:af8e3208"
      liveness_probe {
        http_get { path = "/health" }
      }
      env {
        name = "ANTHROPIC_API_KEY"
        value_source {
          secret_key_ref {
            secret  = "anthropic-key"
            version = "3"
          }
        }
      }
    }
  }
}

resource "google_sql_database_instance" "main" {
  # ...
  deletion_protection = true
  lifecycle { prevent_destroy = true }     # the plan of step 6 would stop with an error
}
```

Lo **stato** di Terraform va tenuto in uno spazio condiviso e protetto, mai nella repository: può contenere password, e due persone che lo modificano insieme si pestano i piedi.

### Il modello, attraverso il cloud

Cambia il client, il resto del codice resta uguale. I permessi arrivano dall'account cloud, quindi non c'è nessuna chiave del modello da custodire.

```python
from anthropic import AnthropicBedrock, AnthropicVertex

aws = AnthropicBedrock(aws_region="us-east-1")
google = AnthropicVertex(project_id="my-project", region="global")

reply = google.messages.create(
    model="claude-opus-5-6", max_tokens=500,        # names differ slightly on each cloud
    messages=[{"role": "user", "content": "Do you ship to Rome?"}],
)
```

Prima di scegliere controlla tre cose, perché cambiano spesso: **quali modelli** ci sono in quel cloud, **in quali regioni** vengono elaborati i dati (se devono restare in Europa conta molto) e se la regione scelta ha un prezzo diverso.

### Permessi: il minimo indispensabile

Vale quello che hai costruito nelle basi del cloud: ogni servizio ha un ruolo proprio, con i soli permessi che usa. All'API ne servono due: chiamare il modello e leggere il suo database. Tutto il resto, dai file degli altri progetti alle impostazioni dell'account, le deve restare vietato.

### Un ordine sensato

1. **Container serverless**, database gestito, modello via API. Basta per moltissimi prodotti.
2. **Terraform** quando nasce il secondo ambiente: uno per le prove, uno per i clienti.
3. **Una coda e dei worker** quando arrivano i lavori lunghi.
4. **Kubernetes** quando i servizi sono tanti e c'è qualcuno che se ne occupa per mestiere.
5. **GPU proprie** per ultime, e solo se tenerle accese costa meno di un servizio che paghi a consumo.

Prima di tutto, però, imposta un **avviso di spesa** sull'account. Si fa in cinque minuti ed evita le storie più tristi.

## Errori tipici

- **Partire da Kubernetes con un servizio solo.** Passi le settimane a gestire il cluster invece del prodotto.
- **La liveness che chiama il modello o il database.** Un loro guasto riavvia tutte le tue copie insieme.
- **Scalare sulla CPU.** Per un'app che aspetta è un termometro rotto. Usa le richieste in corso.
- **Nessun massimo alle copie.** Un ciclo sbagliato in un client, e l'autoscaler asseconda la follia. E la fattura.
- **Salvare file nel container.** Alla prima sostituzione spariscono.
- **`apply` senza leggere il piano.** Cerca sempre le righe con *destroy* e *replace*.
- **Modifiche a mano dal sito del cloud.** Al prossimo `apply` Terraform le annulla, di solito nel momento peggiore.
- **Timeout diversi lungo la strada.** Se il servizio aspetta 120 secondi ma il livello davanti taglia a 60, i clienti vedono errori che nei tuoi log non esistono.

## Le parole da ricordare

| Termine | Significato |
|---|---|
| **Serverless** | Consegni il programma, il cloud decide dove e quante copie. |
| **Cluster** | Un gruppo di macchine gestite come una sola. |
| **Pod** | In Kubernetes, una copia in esecuzione. |
| **Deployment** | La promessa: quale immagine e quante copie. |
| **Riconciliazione** | Confrontare voluto e trovato, e correggere, in continuazione. |
| **Liveness** | "Sei vivo?" Se no, si riavvia. |
| **Readiness** | "Sei pronto?" Se no, non riceve richieste. |
| **Autoscaling** | Cambiare da solo il numero di copie secondo il traffico. |
| **Cold start** | L'attesa di chi arriva quando il servizio è spento. |
| **Infrastructure as code** | Descrivere macchine e servizi in un file. |

## Esercizio: Un piccolo Kubernetes e un piccolo Terraform

Le decisioni che il cloud prende al posto tuo, scritte da te.

- **`copies`** calcola quante copie servono con la legge di Little. *Suggerimento: arrotonda per eccesso, e almeno una copia deve restare.*
- **`reconcile`** confronta quello che vuoi con quello che c'è. Se è già tutto a posto non deve fare niente.
- **`autoscale`** applica la proporzione di Kubernetes. Per piccole differenze il numero non cambia, altrimenti le copie andrebbero su e giù di continuo.
- **`plan`** elenca le modifiche come fa Terraform. Se una risorsa protetta sta per essere eliminata o ricreata, si ferma con un errore che la nomina.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 45
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Riscaldamento.** Il tuo servizio riceve 6 richieste al secondo da 10 secondi. Ogni copia ne regge 25 e vuoi riempirla al 60%. Quante copie servono? *Suggerimento: prima le richieste in corso, poi dividi.*
2. **Scendere con calma.** `autoscale` sa solo aumentare. Fallo anche diminuire, ma togliendo copie solo se ne servono meno da almeno 5 minuti. Prova con un traffico che va su e giù ogni due minuti: quante volte cambierebbe senza quella pausa?
3. **Un piano più prudente.** Aggiungi a `plan` un elenco di risorse protette. Se una sta per essere distrutta o ricreata, il piano deve fallire con un messaggio che la nomina.
4. **Online davvero.** Metti la tua immagine su un container serverless, con massimo di copie, chiavi in un archivio di segreti e avviso di spesa. Poi spegni il modello, usando una chiave sbagliata, e guarda che cosa vedono gli utenti.

**Hai finito quando** l'app risponde a un indirizzo pubblico, un aggiornamento non interrompe chi la sta usando, e puoi cancellare tutto e ricrearlo con un comando.

## Mettiti alla prova

**1. Che cosa fa Kubernetes quando una copia del servizio si rompe?**

- **A.** Manda un'email e aspetta
- **B.** Si accorge che ne manca una rispetto a quelle volute e ne avvia un'altra
- **C.** Ferma anche le altre

<details>
<summary>Risposta</summary>

**B.** Confronta di continuo quello che hai chiesto con quello che c'è, e corregge.

</details>

**2. Il provider del modello non risponde. Che cosa deve dire la liveness probe del tuo servizio?**

- **A.** Che il servizio è vivo
- **B.** Che il servizio è morto
- **C.** Niente

<details>
<summary>Risposta</summary>

**A.** Riavviare le tue copie non ripara un guasto altrui, e toglie anche il messaggio di scuse.

</details>

**3. Perché la CPU è una cattiva misura per decidere quante copie servono a un'app AI?**

- **A.** Perché non si può misurare
- **B.** Perché cambia troppo in fretta
- **C.** Perché il servizio passa il tempo ad aspettare il modello, e la CPU resta bassa anche quando è pieno

<details>
<summary>Risposta</summary>

**C.** Conta le richieste in corso, non la fatica del processore.

</details>

**4. Nel piano di Terraform leggi `-/+ replace database`. Che cosa significa?**

- **A.** Il database viene aggiornato senza interruzioni
- **B.** Il database viene eliminato e ricreato
- **C.** Il database viene copiato

<details>
<summary>Risposta</summary>

**B.** Se non hai preparato una migrazione, i dati si perdono.

</details>

**5. Hai 200 richieste al giorno. Da dove conviene partire?**

- **A.** Un container serverless, che si spegne quando non serve
- **B.** Un cluster Kubernetes con tre macchine
- **C.** Una GPU dedicata

<details>
<summary>Risposta</summary>

**A.** Paghi pochi centesimi e non gestisci niente. Al resto si passa quando serve davvero.

</details>

## Per approfondire

- [Kubernetes: Liveness, readiness and startup probes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/)
- [Kubernetes: Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)
- [Google Cloud: Deploying to Cloud Run](https://docs.cloud.google.com/run/docs/deploying)
- [Terraform: State](https://developer.hashicorp.com/terraform/language/state)
- [Claude on Amazon Bedrock](https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock)

---

[← 44. Le basi del cloud: permessi, reti, segreti e costi](../44-cloud-basics/README.it.md) &nbsp;·&nbsp; [46. Piattaforme ML sul cloud: SageMaker, Azure ML e model registry →](../46-ml-platforms-cloud/README.it.md)
