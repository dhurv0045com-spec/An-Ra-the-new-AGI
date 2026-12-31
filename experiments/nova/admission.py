"""Keep the parent intact. Choose a program only after post-proposal audit feedback."""

from .engine import evolve, examples, induce


def challenge(parent, candidate, x, y, audit_x, audit_y, limit=6):
    x, y = examples(x, y)
    audit_x, audit_y = examples(audit_x, audit_y)
    seen = set(map(tuple, audit_x))
    if len(seen) != len(audit_x) or seen.intersection(map(tuple, x)):
        raise ValueError("fresh audit examples required")
    if x.shape[1] != audit_x.shape[1]:
        raise ValueError("mismatched widths")
    old = induce(x, y, parent, limit)
    new = induce(x, y, candidate, limit)
    chosen, receipt = evolve(old, new, audit_x, audit_y)
    return chosen, {**receipt, "parent": old.export(), "candidate": new.export()}
