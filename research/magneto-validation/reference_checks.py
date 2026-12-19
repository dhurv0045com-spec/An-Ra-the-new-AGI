"""Independent finite controls on the unmodified MCK-4 reference implementation."""
import itertools
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "Magneto/reference_kernel"))
import mck4_reference_engine as mck

OPS = {"G": (1,2,3,0), "H": (1,0,2,3), "T": (1,3,3,3)}


def truth(state, word):
    for name in word:
        state = OPS[name][state]
    return state


def fit(seed, missing=False):
    bank = mck.LatentQuotientOperatorBank(mck.make_random_orthonormal_embedding(12,4,seed))

    def pairs(word):
        return [(bank.encode(s), bank.encode(truth(s,word))) for s in range(3 if missing else 4)]
    bank.acquire_from_coprime_and_catalyst("G", pairs("GG"), pairs("GGG"),
                                          {"H":pairs("HG"), "T":pairs("TG")})
    return bank


def endpoint_counts():
    # Aggregate words by their exact map. Multiplicities are Python integers.
    counts = Counter({tuple(range(4)): 1})
    history = {}
    for depth in range(1,65):
        following = Counter()
        for mapping,multiplicity in counts.items():
            for op in OPS.values():
                following[tuple(op[s] for s in mapping)] += multiplicity
        counts = following
        if depth in (2,3,8,16,32,64):
            constant = sum(n for mapping,n in counts.items() if len(set(mapping))==1)
            assert sum(counts.values()) == 3**depth
            history[depth] = dict(distinct_maps=len(counts),constant_words=constant,
                                  all_words=3**depth,constant_fraction=constant/3**depth)
    return history


def composition():
    rng = random.Random(2026)
    word = ''.join(rng.choice(list(OPS)) for _ in range(64))
    original = [truth(i,word) for i in range(4)]
    rng = random.Random(449)
    words = [''.join(rng.choice("GH") for _ in range(64)) for _ in range(64)]
    words += [''.join(rng.choice("GH") for _ in range(31))+"T"+
              ''.join(rng.choice("GH") for _ in range(32)) for _ in range(64)]
    assert len(set(words)) == len(words)
    panels=[]
    for seed,missing in itertools.product((7,19,41),(False,True)):
        bank = fit(seed,missing)
        correct = sum(bank.execute_word(s,[op]) == table[s]
                      for op,table in OPS.items() for s in range(4))
        # One-step agreement at each snapped state is sufficient by induction.
        if not missing:
            assert correct == 12
        for name,subset in (("permutations",words[:64]),("one_merge",words[64:])):
            matches = Counter()
            for w in subset:
                for s in range(4):
                    y = truth(s,w)
                    matches["snapped"] += bank.execute_word(s,w) == y
                    matches["suffix_only"] += truth(s,w[-4:]) == y
                    matches["wrong_order"] += bank.execute_word(s,w[::-1]) == y
            panels.append(dict(seed=seed,omitted_input_3=missing,one_step_hits=correct,
                               panel=name,n=4*len(subset),**matches))
    return dict(original_word=word,original_targets=original,depths=endpoint_counts(),controls=panels)


def collision():
    bank=mck.LatentQuotientOperatorBank(mck.eye(4))
    def matrix(mapping):
        return [[float(v==i) for v in mapping] for i in range(4)]
    # Same fixed point and tree depth traces, different in-degree multisets.
    a,b=(0,0,0,0),(0,0,1,2)
    bank.register_operator("star",matrix(a))
    bank.register_operator("chain",matrix(b))
    assert bank.fingerprints["star"] == bank.fingerprints["chain"]
    return dict(fingerprints=bank.fingerprints,star=list(a),chain=list(b),
                chain_identified_as=bank.identify_conjugate_class_by_fingerprint(matrix(b)))


def interference():
    rows=[]
    for rho in (0,.1,.5,.9,1):
        memory=mck.ProjectiveTombstoneMemory(2)
        a,b=[1.,0.],[rho,math.sqrt(1-rho*rho)]
        memory.write(a,[1.,0.])
        memory.write(b,[0.,1.])
        memory.erase(b)
        value,presence=memory.read(a)
        assert math.isclose(value[0],1-rho**2,abs_tol=1e-12)
        rows.append(dict(cosine=rho,retained=value[0],presence=presence,erased=memory.read(b)[1]))
    return rows


def decision():
    gate=mck.FactoredVoCGate()
    cells=[]
    for p,q,price in itertools.product((.6,.75,.9),(.55,.7,.85,1.),(.04,.16,.36,.64)):
        base=gate.act_ev(p)[1]
        chosen=gate.decide_query_or_act(p,price)[0]
        # A signal returns a mandatory answer of known accuracy q.
        buy=2*q-1-price
        cells.append(dict(p=p,q=q,fee=price,chosen=chosen,
                          regret=max(base,buy)-(buy if chosen=="QUERY" else base)))
    return dict(cells=cells,positive_regret=sum(x["regret"]>1e-10 for x in cells),
                maximum_regret=max(x["regret"] for x in cells))


def continual():
    cases=[]
    for seed in (7,19,41):
        for conflict in (True,False):
            head=mck.ContinualSFPEHead(4,2,1,seed)
            xs=mck.eye(4)
            old=head.fit_task(xs[:2],[[1.],[-1.]])
            predictions=[head.forward(x)[0] for x in xs[:2]]
            new=head.fit_task(xs[:2] if conflict else xs[2:], [[-1.],[1.]])
            drift=max(abs(head.forward(x)[0]-y) for x,y in zip(xs,predictions))
            cases.append(dict(seed=seed,same_inputs_reversed_labels=conflict,
                              old_fit=old["mse"],new_fit=new["mse"],drift=drift,
                              expanded=bool(new["sfpe_expanded"])))
    return cases


if __name__=="__main__":
    receipt=mck.run_closed_loop_mck4_gauntlet()
    saved=json.loads((ROOT/"Magneto/reference_kernel/mck4_closed_loop_results.json").read_bytes())
    report=dict(reference_matches=receipt==saved,reference=receipt,composition=composition(),
                interference=interference(),fingerprint=collision(),decisions=decision(),
                continual=continual(),fp32_bits=dict(canonical_plus_program=3*4*4*32+128,
                ambient_ops_plus_program=3*12*12*32+128,encoder=12*4*32,memory=(12*12+12)*32))
    (HERE/"reference_checks.json").write_text(json.dumps(report,indent=2)+"\n")
