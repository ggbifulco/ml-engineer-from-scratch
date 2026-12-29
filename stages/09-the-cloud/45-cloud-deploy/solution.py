"""A small Kubernetes and a small Terraform: reference solution"""
import math


def copies(arrivals, seconds, each, full=0.7):
    """Copies needed: requests in progress, divided by what a copy holds when filled to `full`. At least 1."""
    return max(1, math.ceil(arrivals * seconds / (each * full) - 1e-9))


def reconcile(wanted, running):
    """What to do to go from `running` to `wanted`. Returns (names to stop, how many to start).

    wanted: {"copies": int, "version": str}. running: {name: version}.
    Copies of another version are stopped, and so are the extra ones (last in alphabetical order first).
    """
    good = sorted(n for n, version in running.items() if version == wanted["version"])
    stop = {n for n in running if n not in good} | set(good[wanted["copies"]:])
    return sorted(stop), max(0, wanted["copies"] - len(good))


def autoscale(now, measured, target, least, most, tolerance=0.1):
    """Kubernetes' proportion, rounded up and kept between `least` and `most`.

    If measured/target is within `tolerance` of 1, nothing changes.
    """
    ratio = measured / target
    if abs(ratio - 1) <= tolerance:
        return now
    return min(most, max(least, math.ceil(now * ratio - 1e-9)))


def plan(wanted, state, forces_new, protected):
    """Compares the file with what exists. Returns {name: "create", "update", "replace" or "destroy"}.

    wanted, state: {name: {property: value}}. forces_new: properties that oblige to recreate.
    If a protected resource would be replaced or destroyed, raise ValueError with its name.
    """
    out = {}
    for name in sorted(wanted.keys() | state.keys()):
        if name not in state:
            out[name] = "create"
        elif name not in wanted:
            out[name] = "destroy"
        else:
            keys = wanted[name].keys() | state[name].keys()
            changed = {k for k in keys if wanted[name].get(k) != state[name].get(k)}
            if changed:
                out[name] = "replace" if changed & set(forces_new) else "update"
        if out.get(name) in ("destroy", "replace") and name in protected:
            raise ValueError(f"{name} is protected")
    return out
