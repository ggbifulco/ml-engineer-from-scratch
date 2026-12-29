[ML Engineer from scratch](../../../README.md) / [The cloud](../README.md)

# Deploying to the cloud: containers, Kubernetes and Terraform

Where to run an AI app, how many copies you need and who puts them back up when they fall. You write miniature versions of Kubernetes' loop, an autoscaler and Terraform's plan, then see the real ones.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/45-cloud-deploy/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/cloud-deploy)

## Why you need it

You have a Docker image that works. Your PC, however, is switched off in the evening, and customers also write at eleven at night.

You need a computer that is always on, somewhere. In the lesson on cloud basics you saw how to rent one, who can touch it and what it costs. Now you must run your app on it, and answer four new questions:

- **where**: a machine, a managed container, a ready-made AI service?
- **how many copies**, knowing that at three in the morning there is nobody and at noon everybody arrives?
- **who notices** when one gets stuck?
- **how do I do it again**, identical, if tomorrow I have to move everything or a colleague has to understand how it is made?

Think of running a restaurant. The manager does not cook or serve: they decide there must be three waiters in the room. If one falls ill, they call another. On Saturday night they put six. **Kubernetes** is that manager. **Terraform** is the floor plan, saying where everything goes: with it you can open a second identical place.

In this lesson you build both of them in miniature. Afterwards, the real files will no longer be a list of mysterious words.

You need an API, a Docker image and cloud basics: you have met all of them in the previous lessons.

## How it works

### Four ways of being in the cloud

![How much is left to you](figures/ladder.en.svg)

*Going down you have less work and less control.*

| Way | AWS | Azure | Google Cloud | When |
|---|---|---|---|---|
| virtual machine | EC2 | Virtual Machines | Compute Engine | particular GPUs, unusual needs |
| Kubernetes | EKS | AKS | GKE | many services, a team that manages them |
| serverless container | ECS with Fargate | Container Apps | Cloud Run | **the right choice to begin** |
| AI service | Bedrock | Foundry | Vertex AI | the model, without managing GPUs |

*Serverless* does not mean without servers: it means you do not see them. You hand over the image, and the cloud starts the copies needed. Some go down to zero when there is nobody.

The last row combines with the others. Your app runs in a container, and for the model it calls Bedrock, Foundry or Vertex AI. Many companies prefer it because contract, permissions and invoice are those they already have.

### How many copies?

If 2 people a minute walk into a café and each stays 10 minutes, there are 20 inside on average. It is **Little's law**, and it holds for requests too: in progress = arrivals × duration. You only have to divide by how many one copy can hold:

$$
N = \left\lceil \frac{\lambda \cdot W}{c \cdot u} \right\rceil
$$

- $\lambda \cdot W$ is the requests in progress;
- $c$ is how many one copy holds together, to be measured with a test;
- $u$ is how full you want it, for example 0.7: the free 30% absorbs the bumps;
- $\lceil\;\rceil$ means "round up".

With 10 arrivals per second, 8 seconds of duration and $c = 40$: $80 / 28 = 2.86$, that is, 3 copies. If you halve the duration, 2 are enough. **Making the answer faster is also a way of paying for fewer machines.**

### The loop that keeps the promise

You do not tell Kubernetes "start a copy". You say "I **want** three copies of version af8e". It is a way of giving orders called *declarative*: you describe the result, not the moves.

![The loop that keeps the promise](figures/loop.en.svg)

*If a copy dies at four in the morning, the loop notices and replaces it.*

That loop is called **reconciliation**. It is always the same, for a failure, for an update or when you ask for more copies: each time there is a difference between wanted and found, and someone brings it to zero.

The words you will meet:

| Word | What it is |
|---|---|
| **pod** | a running copy, with its container |
| **deployment** | the promise: which image, how many copies |
| **service** | the fixed address that spreads requests among the pods |
| **node** | a machine of the cluster |

### Alive, or ready?

The manager walks through the room and asks "all well?". Those are two different questions:

- **liveness**: are you alive? If the answer is no, the copy is **restarted**;
- **readiness**: are you ready? If the answer is no, the copy gets no requests, but **nobody touches it**.

Mixing them up creates one of the most typical failures of AI apps. The model provider stops for three minutes. If liveness tries to call the model, all the copies turn out dead together and are restarted together.

![Twelve minutes, with a fault in the middle](figures/probes.en.svg)

*In the second row the service stays up, and at least says "try again shortly".*

The rule: liveness checks only **itself**, that is, whether the process answers. It is the reason why your API's `/health` calls nobody.

### Following the traffic

The **autoscaler** changes the number of copies by itself. Kubernetes' formula is a proportion:

$$
N_{\text{wanted}} = \left\lceil N \cdot \frac{\text{measured}}{\text{target}} \right\rceil
$$

If each copy has 56 requests in progress and you would like 28, the ratio is 2: you need twice the copies.

The delicate point is **what** to measure. Almost all examples use CPU, that is, how hard the processor works. But an AI app spends its time waiting for the model: it can have 100 requests open, be on the verge of collapse and show a CPU at 30%.

![The wrong metric never adds copies](figures/autoscale.en.svg)

*Same traffic, same formula. Only the number it is given changes.*

Even with the right measure there is an uncovered moment: between "we need more copies" and "they are ready" some time passes. That is why you always keep some spare capacity.

### By use or always on?

Paying by use costs zero with zero users. A copy that is always on costs the same even if nobody uses it. The break-even point is

$$
R^* = \frac{\text{fixed cost per month}}{\text{cost of one request}}
$$

![Paying by use or always on?](figures/cost.en.svg)

*Below the break-even point paying by use is better. The steps are the copies being added.*

There is another price, not written on the invoice. If the service switches off completely, the first person to arrive waits for it to come back on. That is the **cold start**: a few seconds for an API, even minutes if a model has to be loaded onto a GPU.

### The floor plan

You could create everything by clicking on the cloud's website. It works, until someone asks: "how is it configured?", or "we need an identical one for testing".

With **infrastructure as code** you write in a file what must exist, and a tool creates it. **Terraform** is the most widespread. It works in two stages:

1. `plan` compares the file with the **state**, that is, the record of what it has already created, and **shows** the differences;
2. `apply` carries them out.

The first stage is the precious one. Some changes are made on the fly, others force it to **destroy and create again**. For a container nothing changes. For a database it means losing the data.

## Build it

We write in Python the same decisions Kubernetes and Terraform take. No cloud, no bill to pay.

### Step 1: how many copies you need

`day` contains the requests per second of every hour, from midnight.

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

At night one copy is enough, at noon you need 8. Keeping 8 always on means paying more than twice what you need.

### Step 2: Kubernetes' loop in fifteen lines

`desired` is what we want, `running` what is there. After the first turn we delete a copy by hand, as a breaking machine would.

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

The second turn does nothing, and rightly so: a loop like this can be repeated a thousand times without harm. In the third nobody said "api-2 is down": the difference between 3 and 2 was enough.

Notice the names. The new copy is `api-4`, not a repaired `api-2`. Copies are **disposable**, so they must not hold anything precious.

### Step 3: somebody else's fault

The model provider is down from minute 3 to minute 5 included. We compare the two liveness probes.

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

In the first case customers find the service unreachable for 4 minutes, one more than the real fault, because the copies were still restarting. In the second they always got an answer, perhaps from the backup model.

### Step 4: updating without switching off

Copies are replaced one at a time. The "bad" version starts but cannot answer, for example because a key is missing.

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

Without readiness the update goes all the way and no copy works. With readiness it stops at the first, and users notice nothing. It is three lines of configuration.

### Step 5: the autoscaler

Traffic goes from 2 to 25 requests per second in five minutes. A new copy takes two to start. Each copy holds at most 40 requests together.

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

Looking at CPU the copies stay at 2 the whole time, with 100 requests on each. The CPU chart, meanwhile, is reassuring: 30%.

Looking at requests you get to 8. Three difficult minutes remain, because traffic rose faster than the copies. If that peak is predictable, for example every day at nine, it is better to start them earlier.

### Step 6: Terraform's plan

`state` is what exists, `wanted` what the new file describes.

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

Three harmless changes and a dangerous one, in the middle of the others. Whoever changed the region only wanted to "move the database closer". The tool, however, would have deleted it and created it again empty. Reading the plan takes a minute.

### Step 7: by use or always on

Made-up but plausible prices. One copy serves 20 requests together, so each request pays a twentieth of the time.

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

With 10,000 requests a month you pay 24 cents. Break-even comes at two and a half million. Most projects never get there, and yet many start from an always-on cluster.

Mind the proportions: with 8-second answers, the cost of the **model** is usually much higher than that of the container. That is where the real savings are.

Run it: `python learn.py run 45`.

## In production

### The same service on Kubernetes

This file should now be readable. Each line is something you wrote in miniature.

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

`terminationGracePeriodSeconds` deserves attention: when a copy is replaced it may have twenty streamed answers open. This is the time it has left to finish them.

### With Terraform, on a serverless container

The same service on Cloud Run. For Container Apps and Fargate the names change, the ideas do not.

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

Terraform's **state** must be kept in a shared, protected place, never in the repository: it may contain passwords, and two people changing it at once step on each other's toes.

### The model, through the cloud

The client changes, the rest of the code stays the same. Permissions come from the cloud account, so there is no model key to look after.

```python
from anthropic import AnthropicBedrock, AnthropicVertex

aws = AnthropicBedrock(aws_region="us-east-1")
google = AnthropicVertex(project_id="my-project", region="global")

reply = google.messages.create(
    model="claude-opus-5-6", max_tokens=500,        # names differ slightly on each cloud
    messages=[{"role": "user", "content": "Do you ship to Rome?"}],
)
```

Before choosing check three things, because they change often: **which models** that cloud has, **in which regions** data is processed (it matters a lot if it must stay in Europe) and whether the chosen region has a different price.

### Permissions: the bare minimum

What you built in cloud basics applies: every service has its own role, with only the permissions it uses. The API needs two: calling the model and reading its own database. Everything else, from the files of other projects to the account settings, must stay forbidden to it.

### A sensible order

1. **Serverless container**, managed database, model via API. Enough for a great many products.
2. **Terraform** when the second environment is born: one for testing, one for customers.
3. **A queue and workers** when long jobs arrive.
4. **Kubernetes** when services are many and there is someone who looks after them for a living.
5. **Your own GPUs** last, and only if keeping them on costs less than a service you pay by use.

Before everything else, though, set a **spending alert** on the account. It takes five minutes and avoids the saddest stories.

## Where it breaks

- **Starting from Kubernetes with a single service.** You spend the weeks managing the cluster instead of the product.
- **Liveness calling the model or the database.** One of their faults restarts all your copies together.
- **Scaling on CPU.** For an app that waits it is a broken thermometer. Use requests in progress.
- **No maximum on the copies.** One wrong loop in a client, and the autoscaler goes along with the madness. So does the invoice.
- **Saving files in the container.** At the first replacement they disappear.
- **`apply` without reading the plan.** Always look for the lines with *destroy* and *replace*.
- **Changes by hand from the cloud's website.** At the next `apply` Terraform undoes them, usually at the worst moment.
- **Different timeouts along the way.** If the service waits 120 seconds but the layer in front cuts at 60, customers see errors that do not exist in your logs.

## Key terms

| Term | Meaning |
|---|---|
| **Serverless** | You hand over the program, the cloud decides where and how many copies. |
| **Cluster** | A group of machines managed as one. |
| **Pod** | In Kubernetes, a running copy. |
| **Deployment** | The promise: which image and how many copies. |
| **Reconciliation** | Comparing wanted and found, and correcting, continuously. |
| **Liveness** | "Are you alive?" If not, it is restarted. |
| **Readiness** | "Are you ready?" If not, it gets no requests. |
| **Autoscaling** | Changing the number of copies by itself according to traffic. |
| **Cold start** | The wait of whoever arrives when the service is off. |
| **Infrastructure as code** | Describing machines and services in a file. |

## Exercise: A small Kubernetes and a small Terraform

The decisions the cloud takes for you, written by you.

- **`copies`** computes how many copies you need with Little's law. *Hint: round up, and at least one copy must remain.*
- **`reconcile`** compares what you want with what is there. If everything is already in place it must do nothing.
- **`autoscale`** applies Kubernetes' proportion. For small differences the number does not change, otherwise copies would go up and down all the time.
- **`plan`** lists the changes as Terraform does. If a protected resource is about to be deleted or recreated, it stops with an error naming it.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 45
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Warm-up.** Your service receives 6 requests per second lasting 10 seconds. Each copy holds 25 and you want to fill it to 60%. How many copies do you need? *Hint: first the requests in progress, then divide.*
2. **Going down calmly.** `autoscale` can only increase. Make it decrease too, but removing copies only if fewer have been needed for at least 5 minutes. Try with traffic going up and down every two minutes: how many times would it change without that pause?
3. **A more careful plan.** Add to `plan` a list of protected resources. If one is about to be destroyed or created again, the plan must fail with a message naming it.
4. **Really online.** Put your image on a serverless container, with a maximum number of copies, keys in a secret store and a spending alert. Then switch the model off, using a wrong key, and look at what users see.

**Done when** the app answers at a public address, an update does not interrupt those using it, and you can delete everything and create it again with one command.

## Check your understanding

**1. What does Kubernetes do when a copy of the service breaks?**

- **A.** Sends an email and waits
- **B.** Notices one is missing compared with those wanted and starts another
- **C.** Stops the others too

<details>
<summary>Answer</summary>

**B.** It continuously compares what you asked for with what is there, and corrects.

</details>

**2. The model provider does not answer. What must your service's liveness probe say?**

- **A.** That the service is alive
- **B.** That the service is dead
- **C.** Nothing

<details>
<summary>Answer</summary>

**A.** Restarting your copies does not repair someone else's fault, and takes away the apology too.

</details>

**3. Why is CPU a poor measure for deciding how many copies an AI app needs?**

- **A.** Because it cannot be measured
- **B.** Because it changes too fast
- **C.** Because the service spends its time waiting for the model, and CPU stays low even when it is full

<details>
<summary>Answer</summary>

**C.** Count the requests in progress, not the processor's effort.

</details>

**4. In Terraform's plan you read `-/+ replace database`. What does it mean?**

- **A.** The database is updated without interruption
- **B.** The database is deleted and created again
- **C.** The database is copied

<details>
<summary>Answer</summary>

**B.** Unless you have prepared a migration, the data is lost.

</details>

**5. You have 200 requests a day. Where is it best to start?**

- **A.** A serverless container, which switches off when not needed
- **B.** A Kubernetes cluster with three machines
- **C.** A dedicated GPU

<details>
<summary>Answer</summary>

**A.** You pay a few cents and manage nothing. You move on to the rest when it is really needed.

</details>

## Go deeper

- [Kubernetes: Liveness, readiness and startup probes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/)
- [Kubernetes: Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)
- [Google Cloud: Deploying to Cloud Run](https://docs.cloud.google.com/run/docs/deploying)
- [Terraform: State](https://developer.hashicorp.com/terraform/language/state)
- [Claude on Amazon Bedrock](https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock)

---

[← 44. Cloud basics: permissions, networks, secrets and costs](../44-cloud-basics/README.md) &nbsp;·&nbsp; [46. ML platforms in the cloud: SageMaker, Azure ML and the model registry →](../46-ml-platforms-cloud/README.md)
