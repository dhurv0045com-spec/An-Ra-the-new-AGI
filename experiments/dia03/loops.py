"""Prospective second intervention after the random exploration failure."""

from .loom import request


def stress(job):
    """Look for false self-loops. The counterexample itself must be bought."""
    checks = job["checks"]
    fallback = request(job)
    if checks == job["checks"]:
        return fallback
    prog = job["candidate"]
    for count in (2, 3, 5, 8, 13):
        for i, edges in enumerate(prog["next"]):
            for index, dest in enumerate(edges):
                if i != dest:
                    continue
                prefix = job["basis"][i] + job["alphabet"][index] * count
                for experiment in job["tests"]:
                    word = prefix + experiment
                    if word not in job["seen"]:
                        job["waiting"] = word
                        return word
    return fallback
