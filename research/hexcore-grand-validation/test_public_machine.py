from public_machine import example, ambiguous_pair, semantic_edit_pair, register_witnesses, parse_register_witness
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

def test_independent_families_run_through_learner_interface():
    # Keep a cheap sweep across the supported family/task/depth surface. The
    # learner-facing shape is identical while each family has a distinct rule.
    from public_machine import oracle_target
    for family in ("register", "pointer", "prose"):
        for task in ("composition", "retrieval", "new_a", "new_b"):
            for depth in (1, 2, 16, 32):
                row = example(family, "transfer", 30007, 13, depth, task,
                              renderer=2, policy="twin")
                assert set(row) == {"input_ids", "target", "audit"}
                assert len(row["input_ids"]) <= 512
                assert all(type(t) is int and 1 <= t <= 255 for t in row["input_ids"])
                ids=row["input_ids"]
                marker=ids.index(63)
                base=marker-4*len(row["audit"]["records"])
                assert base>=0
                state_tokens={}
                operation_tokens={}
                transitions={}
                for i,(state,op,result) in enumerate(row["audit"]["records"]):
                    token_state,token_op,token_result=ids[base+4*i:base+4*i+3]
                    state_tokens[token_state]=state
                    state_tokens[token_result]=result
                    operation_tokens[token_op]=op
                    transitions[token_state,token_op]=token_result
                state=ids[marker+1]
                for op_token in ids[marker+2:]:
                    state=transitions[state,op_token]
                assert state==row["target"]
                if task == "retrieval":
                    shown={s:y for s,k,y in row["audit"]["records"] if k==3}
                    assert row["audit"]["semantic_target"] == shown[row["audit"]["query"]]
                else:
                    assert row["audit"]["semantic_target"] == oracle_target(
                        family, "transfer", 30007, 13, depth, task, "twin")
        for depth in (16, 32):
            a, b = ambiguous_pair(family, "confirm", 4, depth)
            assert a["input_ids"] == b["input_ids"]
            assert a["target"] != b["target"]
            assert a["audit"]["witness"]["answer_c1"] != a["audit"]["witness"]["answer_c2"]
        left, right = semantic_edit_pair(family, "dev", 10003, 9, 16, "composition")
        assert left["input_ids"] != right["input_ids"]
        assert left["target"] != right["target"]
        rendered=[example(family,"dev",10003,9,16,"composition",renderer=r) for r in range(4)]
        assert len({row["audit"]["semantic_target"] for row in rendered})==1
        assert len({tuple(row["input_ids"]) for row in rendered})==4
        new_a=example(family,"transfer",30007,13,16,"new_a",policy="twin")
        new_b=example(family,"transfer",30007,13,16,"new_b",policy="twin")
        assert new_a["input_ids"][:new_a["input_ids"].index(63)] == new_b["input_ids"][:new_b["input_ids"].index(63)]
        assert new_a["input_ids"] != new_b["input_ids"]

def test_register_calibration_covers_states_primitives_and_words():
    rows=register_witnesses(731)
    assert len(rows)==48
    starts={parse_register_witness(row["input_ids"])[0] for row in rows}
    assert len(starts)==16
    words={parse_register_witness(row["input_ids"])[1] for row in rows}
    assert len(words)==3
    assert all(row["target"] in starts for row in rows)
    assert rows==register_witnesses(731)
