"""Deploying to the cloud: containers, Kubernetes and Terraform

Where to run an AI app, how many copies you need and who puts them back up when they fall. You write miniature versions of Kubernetes' loop, an autoscaler and Terraform's plan, then see the real ones.
https://futureintelligence.space/academy/paths/ml-engineer/cloud-deploy
"""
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

SECOND, ALWAYS = 0.00006, 60.0       # euros: one second of use, one copy on for a month (made up)
TOGETHER = 20                        # requests one copy handles at the same time

def by_use(requests, seconds=8): return requests * seconds / TOGETHER * SECOND
def always_on(requests, seconds=8):
    return ALWAYS * copies(requests / (30 * 86400), seconds, TOGETHER)

for requests in (10_000, 1_000_000, 2_500_000, 20_000_000):
    print(f"{requests:11,} requests a month: by use {by_use(requests):7.2f} euro, "
          f"always on {always_on(requests):7.2f}")
print(f"even at {ALWAYS / by_use(1):,.0f} requests")
