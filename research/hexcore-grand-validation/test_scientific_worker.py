from scientific_worker import _endpoint_complete, _primary_score, _mean_endpoint


def _metrics(tasks=("composition", "retrieval"), families=("automata",)):
    endpoints = {}
    for family in families:
        for task in tasks:
            for depth in (2, 16, 32):
                endpoints[f"{family}/{task}/{depth}"] = {
                    "accuracy": 0.5, "both": 0.4, "n": 10
                }
    return {"endpoints": endpoints, "perplexity": 1.2}


def test_registered_completion_needs_every_endpoint_and_g_adaptation():
    g = {"group": "G"}
    assert not _endpoint_complete(g, _metrics())
    adapted = _metrics(("composition", "retrieval", "new_a", "new_b"))
    adapted["adaptation_protocol"] = {"sigma": 0.05, "decay": 0.05, "replay": False}
    adapted["retention"] = {"old_before": 0.9, "old_after": 0.9,
                            "norm_matched_sham": 0.9, "noise_norm": 0.1}
    assert _endpoint_complete(g, adapted)
    assert not _endpoint_complete({"group": "R"}, _metrics())


def test_promotion_scores_use_l32_and_retrieval():
    metrics = _metrics()
    assert _primary_score({"group": "G"}, metrics) == 0.4
    assert _mean_endpoint(metrics, "retrieval") == 0.5
