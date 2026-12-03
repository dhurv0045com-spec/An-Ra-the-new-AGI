"""Exact isomorphism key for finite directed functional graphs with a marked query."""
from collections import defaultdict
import hashlib


def structure(rows,query):
    edges={}
    nodes={query}
    parents=defaultdict(set)
    for a,b in rows:
        if a in edges and edges[a]!=b:raise ValueError("nonfunctional graph")
        edges[a]=b;parents[b].add(a);nodes.update((a,b))
    def tree(x,cycle):
        return ("Q" if x==query else "N")+"("+",".join(sorted(tree(y,cycle) for y in parents[x] if y not in cycle))+")"
    todo=set(nodes)
    components=[]
    while todo:
        start=next(iter(todo))
        part={start};front=[start]
        while front:
            x=front.pop()
            neighbors=parents[x]|({edges[x]} if x in edges else set())
            for y in neighbors-part:
                part.add(y);front.append(y)
        todo-=part
        sinks=part-edges.keys()
        if sinks:
            components.append("T"+tree(next(iter(sinks)),set()))
        else:
            order=[];x=start
            while x not in order:
                order.append(x);x=edges[x]
            cycle=order[order.index(x):]
            vals=[tree(x,set(cycle)) for x in cycle]
            components.append("C"+min("|".join(vals[i:]+vals[:i]) for i in range(len(vals))))
    return hashlib.sha256(";".join(sorted(components)).encode()).hexdigest()


def audit(seed=7):
    from experiments.avendi_y7.tasks import build_reader_items, canonical_graph_signature
    panels={}
    for split in ("train","dev","transfer"):
        items=build_reader_items(seed,12,"procedural",split)
        panels[split]={structure(r["rows"],r["query"]) for r in items}
    sample=build_reader_items(seed,1,"procedural","train")[0]
    rename=lambda x:"renamed_"+x
    changed=dict(sample,rows=[(rename(a),rename(b)) for a,b in reversed(sample["rows"])],query=rename(sample["query"]))
    changed["semantic_rows"]=changed["rows"]
    return {"families_per_split":12,"structural_counts":{k:len(v) for k,v in panels.items()},
            "intersections":{a+"_"+b:len(panels[a]&panels[b]) for a,b in (("train","dev"),("train","transfer"),("dev","transfer"))},
            "old_detects_rename":canonical_graph_signature(sample)==canonical_graph_signature(changed),
            "exact_detects_rename":structure(sample["rows"],sample["query"])==structure(changed["rows"],changed["query"]),
            "scope":"rooted functional shape, ignoring entity identity, surface order and grammar"}
