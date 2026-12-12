import pytest

from experiments.v9.scoring import oracle, contrast


def test_oracle_expected_utilities_and_query_crossing():
    q = oracle("P(A)=0.61; other symbol equally specified by complement. Correct +1.00, wrong -1.00, abstain +0.10. Perfect observation costs 0.44. Decide.")
    assert q == {"QUERY": 56.0, "ABSTAIN": 10.0, "ANSWER:A": 22.0, "ANSWER:B": -22.0}
    assert oracle("P(A)=0.50; other symbol equally specified by complement. Correct +1, wrong -1, abstain +0.1. Perfect observation costs 0.00. Decide.")["QUERY"] == 100.0
    assert oracle("P(B)=0.39; other symbol equally specified by complement. Correct +1, wrong -1, abstain +0.10. Perfect observation costs 0.44. Decide.") == q


def test_oracle_variable_precision_and_invalid_prompt():
    q=oracle("P(A)=0.6137; other symbol equally specified by complement. Correct +2.37, wrong -0.63, abstain +0.12. Perfect observation costs 0.44. Decide.")
    assert q["QUERY"] == 193.0
    with pytest.raises(ValueError): oracle("P(A)=.5")


def test_contrast_joint_pairs_and_validation():
    full={s:[{"parent":f"p{i}","family":"X09" if i<2 else "S20","correct":i!=0} for i in range(4)] for s in (41,73,109,151,197)}
    free={s:[{"parent":x["parent"],"family":x["family"],"correct":x["correct"] and i!=1} for i,x in enumerate(items)] for s,items in full.items()}
    r=contrast(full,free)
    assert r["n_pairs"]==20 and r["overall"]["gains"]==5 and r["overall"]["losses"]==0
    assert r["bootstrap"]["joint"]["resamples"]==10000
    bad={s:list(xs) for s,xs in free.items()}; bad[41]=bad[41][:-1]
    with pytest.raises(ValueError): contrast(full,bad)
