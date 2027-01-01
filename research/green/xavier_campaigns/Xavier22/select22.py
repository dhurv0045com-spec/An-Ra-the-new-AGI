"""No evaluation stream participates in checkpoint selection."""
from statistics import mean
from eval21 import panel,criterion
from tasks19 import DOMAINS


def validate(model,n):
    panels = []
    for key in (901100000,901200000,901300000):
        data = panel(model,n,key)
        row = criterion(data)
        row.update({name:data[name]["exact"] for name in (*DOMAINS,"complete","program_4","program_8","program_16")})
        panels.append(row)
    return dict(**{key:mean(r[key] for r in panels) for key in panels[0]},panels=panels)


def superior(candidate,baseline):
    # Replace the default only with a reproducible gain across disjoint panels.
    if len(candidate["panels"])!=3 or len(baseline["panels"])!=3:
        raise ValueError("Incomplete selection evidence")
    wins = sum(a["utility"]>b["utility"] for a,b in zip(candidate["panels"],baseline["panels"]))
    stable = all(candidate[k]>=baseline[k]-.01 for k in ("old","new","challenge"))
    safe = all(candidate[k]>=baseline[k]-.04 for k in (*DOMAINS,"complete","program_4","program_8","program_16"))
    return wins==3 and stable and safe and candidate["utility"]>baseline["utility"]+.005
