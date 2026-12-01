import worlds


def test_runner_contract_and_public_only_examples():
    assert worlds.DEPTHS == (1, 2, 16, 32)
    assert worlds.SPLITS == ("train", "dev", "confirm", "transfer")
    for f in worlds.FAMILIES:
        for split in worlds.SPLITS:
            for d in worlds.DEPTHS:
                for r in worlds.RENDERERS:
                    e = worlds.example(f, split, worlds.world_manifest(split, f)[0], 4, d,
                                       "composition", renderer=r)
                    assert set(e) == {"input_ids", "target", "audit"}
                    assert len(e["input_ids"]) <= 512
                    assert all(type(t) is int and 1 <= t <= 255 for t in e["input_ids"])
                    assert 0 <= e["target"] <= 255
                    assert not any(isinstance(t, str) for t in e["input_ids"])
                    assert isinstance(e["audit"]["world"], int)


def test_world_rule_is_per_world_not_case():
    for f in worlds.FAMILIES:
        for split in worlds.SPLITS:
            for w in worlds.world_manifest(split, f, 3):
                assert worlds.audit_rule(f, split, w) == worlds.audit_rule(f, split, w)
                assert worlds.audit_rule(f, split, w) == worlds._world_rule(f, split, w)
    a = worlds.world_manifest("train", "automata")
    b = worlds.world_manifest("dev", "automata")
    c = worlds.world_manifest("confirm", "automata")
    d = worlds.world_manifest("transfer", "automata")
    assert all(set(x).isdisjoint(y) for x,y in ((a,b),(a,c),(a,d),(b,c),(b,d),(c,d)))


def test_family_operation_semantics_and_oracle_match():
    # Verify examples use the family operation from the same world rule.
    for f in worlds.FAMILIES:
        for split in worlds.SPLITS:
            w = 17
            rule = worlds.audit_rule(f, split, w)
            x = 41
            assert worlds.apply_rule(f, rule, x, 1) == worlds.apply_rule(f, rule, x)
            e = worlds.example(f, split, w, 2, 2, "composition")
            assert e["audit"]["semantic_target"] == worlds.oracle_target(f, split, w, 2, 2, "composition")
            assert e["audit"]["query"] != 0


def test_retrieval_query_is_displayed_and_output_is_record_value():
    for f in worlds.FAMILIES:
        e = worlds.example(f, "train", 2, 8, 16, "retrieval", policy="random")
        assert e["audit"]["query"] in dict(e["audit"]["records"])
        assert e["audit"]["semantic_target"] == dict(e["audit"]["records"])[e["audit"]["query"]]
        assert e["audit"]["semantic_target"] == worlds.oracle_target(f,"train",2,8,16,"retrieval","random")


def test_ambiguous_pairs_identical_context_differ_and_witness_at_even_depths():
    for f in worlds.FAMILIES:
        for d in (16,32):
            c1,c2=worlds.ambiguous_pair(f,"transfer",3,d,"composition")
            assert c1["input_ids"] == c2["input_ids"]
            assert c1["target"] != c2["target"]
            w=c1["audit"]["witness"]
            assert w["answer_c1"] != w["answer_c2"]
            assert c1["audit"]["depth"] == d


def test_renderers_equivalent_and_query_edit_changes_semantics():
    for f in worlds.FAMILIES:
        rendered=worlds.equivalent_renderings(f,"dev",10000,1,16,"composition")
        assert len(rendered)==4
        assert len({e["audit"]["semantic_target"] for e in rendered})==1
        left,right=worlds.semantic_edit_pair(f,"dev",10000,1,16,"composition")
        assert left["input_ids"] != right["input_ids"]
        assert left["target"] != right["target"]


def test_policies_are_budgeted_and_query_selection_uses_public_hypotheses():
    for p in worlds.POLICIES:
        e=worlds.example("register","train",0,3,32,"composition",policy=p)
        assert e["audit"]["record_count"] <= 24
    candidates=[3,8,13,21]
    assert worlds.select_query_policy("diversity",candidates,[4,8],2)==[3,8]
    assert worlds.select_query_policy("random",candidates,[4,8],2)==worlds.select_query_policy("random",candidates,[4,8],2)


def test_retention_overflow():
    stream=[1+i%255 for i in range(600)]
    assert worlds.retain_context(stream)==stream[-512:]
    assert worlds.public_input({"input_ids":stream[-512:]})==stream[-512:]
