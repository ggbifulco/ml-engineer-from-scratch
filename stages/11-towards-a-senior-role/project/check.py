"""Replays eleven months of payments and compares the system with the promises made to the company.

python check.py              your system, in the folder system/
python check.py --solution   the reference solution, for afterwards
"""
import copy
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "solution"), str(HERE / "system")] if "--solution" in sys.argv else [str(HERE / "system")]

import release  # noqa: E402
from features import Online, training_table  # noqa: E402
from monitor import Monitor  # noqa: E402
from service import Service  # noqa: E402
from train import train  # noqa: E402
from world import CHANGE, cost, payments  # noqa: E402

ALL = payments()
TODAY = CHANGE - 60  # the day the first model goes online
KNOWN = [p for p in ALL if p["day"] < TODAY - 30]  # after 30 days every outcome is known


def between(a, b):
    return [p for p in ALL if a <= p["day"] < b]


def replay(items, arrive, confirm):
    """Payments and discoveries of frauds, in the order in which they really happen"""
    news = sorted([(p["known_day"], p["customer"], p["day"]) for p in items if p["fraud"]], reverse=True)
    for p in items:
        while news and news[-1][0] <= p["day"]:
            confirm(*news.pop()[1:])
        arrive(p)


def features():
    online, rows = Online(), []
    items = between(0, 50)
    replay(items, lambda p: rows.append(online.compute(p)), online.confirm)
    table, _ = training_table(items)
    different = (~np.isclose(table, np.array(rows, float))).any(1).mean()
    yield "payments whose features differ, training vs live", different, 0.001, "{:.1%}"


def live(folder):
    bundle = train(KNOWN)
    release.publish(folder, bundle, between(TODAY - 60, TODAY - 30))
    service, p, blocked, times = Service(folder), [], [], []
    month = between(TODAY, CHANGE)

    def arrive(payment):
        if payment["day"] < TODAY:
            return service.features.compute(payment)
        start = time.perf_counter()
        a, b = service.score(payment)
        times.append(time.perf_counter() - start)
        p.append(a), blocked.append(b)

    replay(between(0, CHANGE), arrive, service.confirm)
    fraud, cents = np.array([q["fraud"] for q in month]), np.array([q["cents"] for q in month])
    auc = roc_auc_score(fraud, p)
    yield "AUC promised minus AUC live", bundle["auc"] - auc, 0.02, "{:.3f}"
    yield "AUC live", auc, -0.88, "{:.3f}"
    lost = cost(blocked, fraud, cents) / len(month) * 1000
    yield "euros lost every 1,000 payments", lost, 1300, "{:,.0f}"
    yield "99% of the decisions within (milliseconds)", np.quantile(times, 0.99) * 1000, 2.5, "{:.1f}"


def drift():
    table = training_table(ALL)[0]
    day = np.array([p["day"] for p in ALL])
    monitor = Monitor(table[(day >= 100) & (day < TODAY - 30)])
    alarms = [d for d in range(TODAY - 30, 330, 7) if monitor.week(table[(day >= d) & (day < d + 7)])]
    yield "false alarms in the calm weeks", sum(d < CHANGE - 7 for d in alarms), 0, "{:.0f}"
    late = next((d + 7 - CHANGE for d in alarms if d >= CHANGE - 7), 999)
    yield "days to notice that people travel more", late, 45, "{:.0f}"


def releases(folder):
    good, recent = train(KNOWN), between(TODAY - 60, TODAY - 30)
    release.publish(folder, good, recent)
    corrupt = copy.deepcopy(KNOWN)
    for p, before in zip(corrupt[1:], KNOWN):  # the column of the outcomes slipped down by one row
        p["fraud"], p["known_day"] = before["fraud"], before["known_day"] + 1
    published = bool(release.publish(folder, train(corrupt), recent))
    yield "bad models put online", published, 0, "{:.0f}"

    release.publish(folder, good, recent)
    dump = release.pickle.dump

    def full_disk(bundle, f):
        f.write(b"half a mod")
        raise OSError("no space left on the disk")

    release.pickle.dump = full_disk
    try:
        release.publish(folder, good, recent)
    except OSError:
        pass
    release.pickle.dump = dump
    try:
        release.load(folder)
        broken = 0
    except Exception:
        broken = 1
    yield "service down after a release cut in half", broken, 0, "{:.0f}"

    try:
        release.publish(folder, {**good, "threshold": 0.1}, recent)
        release.publish(folder, {**good, "threshold": 0.1001}, recent)
        release.rollback(folder)
        back = release.load(folder)["threshold"] == 0.1
    except Exception:
        back = False
    yield "going back to the model of before", back, -1, "{:.0f}"


def main():
    failed = 0
    print(f"{'':52}{'measured':>10}{'promised':>12}")
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        for scenario in (features(), live(a), drift(), releases(b)):
            for name, value, target, form in scenario:
                ok = value >= -target if target < 0 else value <= target  # negative target: at least
                failed += not ok
                promise = ("at least " if target < 0 else "at most " if target else "") + form.format(abs(target))
                print(f"{'ok  ' if ok else 'FAIL'} {name:49}{form.format(value):>8}{promise:>16}", flush=True)
    print(f"\n{'Every promise is kept.' if not failed else f'{failed} promises broken.'}")
    return failed


if __name__ == "__main__":
    sys.exit(bool(main()))
