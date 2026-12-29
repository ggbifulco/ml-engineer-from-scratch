[ML Engineer from scratch](../../../README.md) / [The cloud](../README.md)

# ML platforms in the cloud: SageMaker, Azure ML and the model registry

A GPU notebook left running costs 1,285 dollars a month. You rebuild on a small scale the four pieces of every platform, from the training job to the endpoint, and learn to choose the one that costs least.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/09-the-cloud/44-ml-platforms-cloud/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/ml-platforms-cloud)

## Why you need it

On Friday evening you open a notebook with a GPU in the cloud, try an idea, close your laptop and leave. The machine stays on. At the end of the month the bill for that one oversight is **1,285 dollars**.

In the lesson on deployment you put a container online. With that you can already do almost everything. A machine learning project, though, has needs of its own: a GPU for two hours and no more, a list of the models with their history, somebody who approves before production.

**ML platforms** offer these pieces ready-made. In job ads they appear by name: **SageMaker** (AWS), **Azure Machine Learning**, **Vertex AI** (Google), **Databricks**. They look like four different worlds, but underneath they have the same structure. If you understand it once, moving from one to another mostly means finding the right names in the documentation.

In this lesson you rebuild the pieces on a small scale, on your computer. Then you do the sums with real prices, because on these platforms the difference between one choice and another can be a hundredfold.

## How it works

### The four pieces

![Notebook, job, registry, endpoint](figures/pieces.en.svg)

*A model always goes through these four rooms, from left to right.*

Around them are the data, almost always in a file store such as S3, and the permissions, which decide who can do what.

### A training job

The **notebook** is for trying things. The real training goes into a **job**: you ask the platform for a machine of a certain type, tell it which code to run on which data, and it does the rest.

![What happens in a job](figures/job.en.svg)

*Whatever does not end up in the model folder, or in the logs, is lost.*

It is a **contract** between you and the platform, and it has three rules:

1. the data are read from a folder, whose name arrives in an **environment variable**, a value the system passes to the program when it starts it;
2. the parameters arrive on the command line;
3. the model is written to another folder, also given by a variable.

If your script respects the contract, it runs the same way on your laptop, on a machine with one GPU and on one with eight.

### What a machine costs

$$
\text{cost} = \text{hours on} \times \text{price per hour}
$$

What counts is the time it is **on**, not the time it is working. A GPU at 1.76 dollars an hour costs $1.76 \times 730 = 1{,}285$ dollars a month if it is always on (730 is the hours in a month) and $1.76 \times 20 = 35$ if you use it for twenty one-hour jobs.

![Three bills for the same work](figures/costs.en.svg)

*Notebook on a cheap machine, training on a powerful one but only for the time it takes.*

### Machines on offer

Clouds sell the machines nobody is using at that moment at a steep discount. They are called **spot**. In exchange they can take them back whenever they like, with very little notice.

![What happens with an interruption](figures/spot.en.svg)

*A checkpoint turns an interruption into a small delay.*

The rule is simple: **spot yes, but with checkpoints**. A checkpoint is a save of the half-trained model, written outside the machine.

### Four ways of answering

| Way | How it works | Good for |
|---|---|---|
| **Real time** | One or more machines always on | Many requests, immediate answer |
| **Serverless** | It switches on when a request arrives, you pay by the second | Rare or irregular traffic |
| **Asynchronous** | Requests go into a queue, the answer comes later | Large files, long processing |
| **Batch** | A job that processes everything and switches off | Nobody is waiting |

A platform's real-time service is usually called an **endpoint**: an address to which you send the data and from which you get the prediction. Serverless has a flaw, the **cold start**: after a pause the first request waits for the container to start, sometimes for many seconds.

### The register of models

In the lesson on experiments you noted down every training run. The **model registry** is the next step: it holds the models that are candidates for production, numbered, with their history.

![Versions and label](figures/registry.en.svg)

*The app always asks for "the champion", without knowing its number.*

For every version it answers four questions: **which** job produced it, with **which** data and code, **how good** it is, **who** approved it. This history is called **lineage**. When something goes wrong at two in the morning, it is the difference between "I move the label" and "who remembers which model was there before?".

## Build it

### Step 1: a miniature platform

`SCRIPT` is a `train.py` file as you would really write it: it reads the folders from the variables `SM_CHANNEL_TRAIN` and `SM_MODEL_DIR`, which are the names SageMaker uses. It predicts which customers will leave.

`training_job` plays the part of the platform: it creates an empty folder in place of the machine, copies the data, launches the script, takes the model away.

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

The first job finishes and reports the metric. The second has a wrong parameter, `"high"` instead of a number: it fails, and the only way to understand why is to read the logs. On a real cloud the error arrives after waiting a few minutes for the machine. That is why it pays to **try the script locally** with little data before launching it.

### Step 2: the month's bill

Real SageMaker prices in Frankfurt, December 2026: 0.276 dollars an hour for a machine with 4 CPUs, 1.76 for one with a GPU.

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

From 1,285 to 82 dollars without giving anything up. The simplest way to save in the cloud is not to keep machines on when they are not working. All platforms let you switch off a notebook after an hour of inactivity: turn that on on day one.

### Step 3: is spot worth it?

We simulate a 10-hour training run on machines that are taken away every 6-7 hours on average, at a 60% discount. The real discount changes all the time and depends on the type of machine.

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

Without checkpoints it takes 23 hours on average to do 10, because every interruption takes you back to the start. The discount almost all goes: 16.40 dollars against 17.60. With a checkpoint every hour the hours paid are 10.8 and the cost drops to 7.60, less than half.

### Step 4: which way of serving

The same model answers in 0.2 seconds. We compare two machines always on, a serverless service and a half-hour job every night.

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

![Cost of the three ways](figures/serving.en.svg)

*Both scales go up tenfold at each mark. The always-on endpoint costs the same even without users.*

With 10,000 requests a month serverless costs 16 **cents**, the machines always on 403 dollars. They break even beyond 25 million requests. And if the predictions can be prepared at night, batch costs 4 dollars.

A great many models in companies are needed once a day. A real-time endpoint kept on for them is the most frequent waste.

### Step 5: the registry, with its rules

Three rules: a version is born "pending"; whoever trained it cannot approve it; only an approved version can become champion.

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

The registry blocks the wrong attempts and tells everything about the version in use: job, November data, code `a41f9c`, author. The rollback is one line and deletes nothing: version 2 is still there, ready to be studied.

The rule of two pairs of eyes may look like bureaucracy. In a bank or a hospital it is often mandatory, and elsewhere it prevents a model from going online on a Friday evening by oversight.

### Step 6: many trials together

The parameter search you know, but with machines in parallel. Each trial takes half an hour.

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

From 10 hours to half an hour, **at the same price**, because the machine-hours are the same. It is something you cannot buy with a single computer.

There is a nuance: methods such as Optuna choose each trial by looking at the results of the previous ones. If they all start together there is nothing to look at, and the search goes back to being random. Four or five trials at a time are usually a good compromise.

Run it: `python learn.py run 44`.

## In production

### The same job on SageMaker

With version 3 of the Python library. The `train.py` script is the one from step 1, unchanged:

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

`channel_name="train"` is why the variable is called `SM_CHANNEL_TRAIN`. `stopping_condition` is your insurance: an infinite loop costs an hour at most.

Many examples online still use version 2, with the `Estimator` class. In version 3 it is gone: if you copy an example and the import fails, check the version first of all.

### The same job on Azure ML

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

The contract is the same with one different detail: here the data folder arrives as a parameter, `--data`, and not as a variable. The data have a version too, `churn-train:3`.

### The registry with MLflow

**MLflow** works on its own, on Databricks and inside Azure ML, and SageMaker offers it as well. The labels are called **aliases**:

```python
import mlflow
from mlflow import MlflowClient

mlflow.sklearn.log_model(model, name="model", registered_model_name="churn")

client = MlflowClient()
client.set_registered_model_alias("churn", "champion", 2)         # promote version 2
model = mlflow.sklearn.load_model("models:/churn@champion")       # what the app loads
```

### A dictionary between platforms

| What | SageMaker | Azure ML | Vertex AI | Databricks |
|---|---|---|---|---|
| Training job | Training job | Command job | Custom job | Job |
| Registry | Model Registry | Model registry | Model Registry | Unity Catalog with MLflow |
| Real time | Real-time endpoint | Managed online endpoint | Endpoint | Model Serving |
| Batch | Batch Transform | Batch endpoint | Batch inference | Job |
| Pipeline | Pipelines | Pipelines | Pipelines | Jobs |

Commercial names change often; the concepts do not. In an interview "I know what a registry must guarantee" is worth more than remembering a menu by heart.

### Going online without risks

Two models can live on one endpoint. You send 10% of the requests to the new one, watch errors and times, then go up: it is the canary from the deployment lesson, ready-made. Some platforms can also copy the requests to the new model without using its answers: this is **shadow**, a way of trying it with real traffic and zero risk.

### Permissions, data, cleaning up

- **One role for the job and one for you.** The job reads the data folder and writes the models folder. It needs nothing else.
- **The same region** for data and machines, otherwise you pay for the transfer and wait.
- **A project label** on every resource, to know who spent what.
- **A spending alert** even before the first job.
- **Delete the endpoint at the end.** Removing the project from your computer switches nothing off.

### Do you really need a platform?

For one model and one person a container, a scheduled job and MLflow on a small machine may be enough. A platform pays off when you need GPUs by the hour, when there are many models, or when somebody must be able to check who did what. The price is tying yourself to the vendor a little. To limit that, keep the logic in ordinary scripts, such as `train.py`, and the specific part in a separate file.

## Where it breaks

**Saving the model in the wrong folder.** The job ends successfully, the machine disappears and the model with it. Always check that there is something in the output folder.

**Trying the script for the first time in the cloud.** Five minutes of waiting to discover a missing comma. Run it locally first with a hundred rows.

**No time limit.** A training run that never ends is paid for until somebody notices. Always set a maximum time.

**Asking for more quota at the last moment.** Many new accounts start with no GPUs available. The increase is requested through a form and may take days.

**Registering only the weights.** Without the versions of the libraries the model may no longer load, or may give different numbers. Save the environment too, and try reloading it before approving.

**Promoting by looking at a single metric.** AUC goes up by a thousandth and the response time doubles. Write down beforehand which numbers must be respected, all together.

## Key terms

| Term | What it means |
|---|---|
| ML platform | A set of services to train, register and serve models |
| Training job | A training run on a machine created on purpose and then switched off |
| Environment variable | A value the system passes to the program when it starts it |
| Spot machine | A discounted machine that can be taken away at any moment |
| Checkpoint | A save halfway through training from which to resume |
| Endpoint | The address at which a model answers |
| Serverless | It switches on at the request and is paid for by the second |
| Cold start | The wait of the first request after a pause |
| Model registry | The archive of the versions that are candidates for production |
| Lineage | Which data, code and job a model comes from |
| Alias | A label that moves from one version to another |
| Shadow | The new model receives real traffic, but its answers are not used |

## Exercise: Resume, choose, go back

Three pieces of an ML platform, with no account needed.

- **`train`** runs a training in steps and resumes from where it had got to. *Hint: in the checkpoint save how many steps have been **completed**. First write a temporary file, then `os.replace`: if the machine disappears halfway, the old checkpoint is still whole.*
- **`cheapest`** chooses among batch, serverless and machines always on. *Hint: first discard the ways that are too slow for whoever is waiting, then compare the costs.*
- **`Registry`** keeps the versions of the models and the rules for using them. Whoever trained does not approve; a version that makes a metric worse does not pass; a **missing** metric counts as worse. *Hint: keep the list of champions in order. The rollback removes the last one and deletes no version.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 44
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A training run takes 6 hours on a GPU at 1.76 dollars. How much does it cost normally? And on spot, with a 70% discount and 1 hour of work repeated? *Hint: on spot you pay for 7 hours at 30% of the price.*
2. **How often to save.** In step 3 each checkpoint takes 2 minutes. Add this cost and find the best interval between 5 minutes and 5 hours. *Hint: saving too often costs time, too rarely costs lost work.*
3. **Minimum metrics.** Add a rule to `Registry`: `approve` refuses a version if its AUC is lower than the champion's or if the version of the data is missing. *Hint: with the first version there is no champion yet.*
4. **Real MLflow.** Install MLflow locally, register two versions of a model, assign the alias `champion`, write a program that loads "the champion" and then roll back. *Hint: no cloud is needed, `mlflow ui` is enough.*

**Done when** you can change the model in production without touching the app's code, go back within a minute, and say how much next month will cost before the bill arrives.

## Check your understanding

**1. What happens to the machine when a training job ends?**

- **A.** It stays on, waiting for the next job
- **B.** It is switched off, and only what was saved outside remains
- **C.** It becomes an endpoint

<details>
<summary>Answer</summary>

**B.** You pay only for the minutes of training. That is why the script must write the model in the right folder: the rest disappears.

</details>

**2. When does it make sense to use spot machines?**

- **A.** For an endpoint that must always answer
- **B.** For a training run that saves a checkpoint now and then
- **C.** For data you do not want to lose

<details>
<summary>Answer</summary>

**B.** They cost much less, but may vanish at any moment. With checkpoints little work is lost.

</details>

**3. One prediction a month per customer, computed at night. What do you choose?**

- **A.** An always-on endpoint with two copies
- **B.** An endpoint for each customer
- **C.** A batch job

<details>
<summary>Answer</summary>

**C.** Nobody is waiting for the answer, so one machine for half an hour is enough. In the lesson: 4 dollars a month against 403.

</details>

**4. In a model registry, how do you roll back?**

- **A.** You move the champion label to the previous version
- **B.** You retrain the old model
- **C.** You delete the new version

<details>
<summary>Answer</summary>

**A.** Versions are never touched. Only the label changes, and the app loads the version that carries it.

</details>

**5. You launch 20 trials in parallel instead of one at a time. The cost of the machines…**

- **A.** Is twenty times higher
- **B.** Is twenty times lower
- **C.** Is the same, but you finish much sooner

<details>
<summary>Answer</summary>

**C.** The machine-hours are the same. It is one of the real advantages of the cloud, provided you cap the number of trials.

</details>

## Go deeper

- [SageMaker Python SDK](https://sagemaker.readthedocs.io/en/stable/)
- [Azure Machine Learning: train a model](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-train-model)
- [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)

---

[← 43. Deploying to the cloud: containers, Kubernetes and Terraform](../43-cloud-deploy/README.md) &nbsp;·&nbsp; [45. A/B tests: does the new model really help? →](../../10-monitoring-and-improving/45-ab-testing/README.md)
