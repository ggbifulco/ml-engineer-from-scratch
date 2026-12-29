"""A small Kubernetes and a small Terraform

Instructions in README.md. Check your work with: python learn.py check 43
"""
import math


def copies(arrivals, seconds, each, full=0.7):
    """Copies needed: requests in progress, divided by what a copy holds when filled to `full`. At least 1."""
    raise NotImplementedError("your turn")


def reconcile(wanted, running):
    """What to do to go from `running` to `wanted`. Returns (names to stop, how many to start).

    wanted: {"copies": int, "version": str}. running: {name: version}.
    Copies of another version are stopped, and so are the extra ones (last in alphabetical order first).
    """
    raise NotImplementedError("your turn")


def autoscale(now, measured, target, least, most, tolerance=0.1):
    """Kubernetes' proportion, rounded up and kept between `least` and `most`.

    If measured/target is within `tolerance` of 1, nothing changes.
    """
    raise NotImplementedError("your turn")


def plan(wanted, state, forces_new, protected):
    """Compares the file with what exists. Returns {name: "create", "update", "replace" or "destroy"}.

    wanted, state: {name: {property: value}}. forces_new: properties that oblige to recreate.
    If a protected resource would be replaced or destroyed, raise ValueError with its name.
    """
    raise NotImplementedError("your turn")
