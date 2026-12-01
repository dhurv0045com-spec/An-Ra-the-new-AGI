from public_machine import example, ambiguous_pair
from qualification import exact_witnesses

def test_live_ambiguity_and_query():
    for depth in (2,16,32):
        for case in range(5):
            rows=ambiguous_pair("automata","dev",case,depth)
            assert rows[0]["input_ids"]==rows[1]["input_ids"] and rows[0]["target"]!=rows[1]["target"]
            resolved=ambiguous_pair("automata","dev",case,depth,policy="twin")
            assert resolved[0]["input_ids"]!=resolved[1]["input_ids"]
            assert [r["target"] for r in rows]==[r["target"] for r in resolved]
            assert all(r["audit"]["resolved"] and len(r["audit"]["queries"])<=2 for r in resolved)

def test_endpoint_oracle_reads_public_tables():
    for task in ("composition","retrieval","new_a","new_b"):
        row=example("automata","dev",9,3,32,task,policy="twin")
        ids=row["input_ids"]
        end=ids.index(63)
        transitions={(ids[i],ids[i+1]):ids[i+2] for i in range(0,end,4)}
        x=ids[end+1]
        for op in ids[end+2:]:
            if (x,op) in transitions:
                x=transitions[x,op]
            else:
                # Missing last image of the publicly observed permutation.
                images={v for (_,a),v in transitions.items() if a==op}
                x,=set(range(65,81))-images
        assert x==row["target"]
    assert exact_witnesses()["even_depth_pair_equivalence"]
