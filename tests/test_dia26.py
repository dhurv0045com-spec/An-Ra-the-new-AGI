import torch

from experiments.dia24 import periodic_filter
from experiments.dia26 import filters, lifetime, stream, summarize, templates
from experiments.janus_unified.mind import Conditioned


def test_no_future_leakage_and_reference():
    z = torch.rand(
        64, 2, dtype=torch.double, generator=torch.Generator().manual_seed(23)
    )
    full, modes = filters(z, None, True)
    prefix, early = filters(z[:29], None, True)
    flipped, _ = filters(z.flip(1), None, True)
    assert early == modes[:29]
    for arm, estimate in full.items():
        assert ((0 <= estimate) & (estimate <= 1)).all()
        torch.testing.assert_close(prefix[arm], estimate[:29])
        torch.testing.assert_close(1 - estimate, flipped[arm])
    torch.testing.assert_close(full["periodic"], periodic_filter(z))
    assert torch.equal(full["adaptive"], full["cold"])


def test_two_observation_template_marginal():
    z = torch.tensor([[0.9, 0.1], [0.8, 0.2]], dtype=torch.double)
    post, log_mass, _ = templates(z)
    # Only length one reuses the first observation at the second step.
    mass = (0.5 * (0.9 * 0.8 + 0.1 * 0.2) + 63 * 0.25) / 64
    numerator = (0.5 * 0.9 * 0.8 + 63 * 0.25 * 0.8) / 64
    assert abs(float(log_mass[-1].exp()) - mass) < 1e-12
    assert abs(float(post[-1]) - numerator / mass) < 1e-12


def test_matched_break():
    a, _ = stream(567, False, "periodic")
    b, _ = stream(567, False, "broken")
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x[:32], y[:32])
    assert torch.equal(a[5][32:], ~b[5][32:])
    assert torch.equal(a[-1], b[-1])


def test_unknown_patterns():
    for panel in ("motif", "long"):
        data, period = stream(109, True, panel)
        assert torch.equal(data[5][:-period], data[5][period:])
        assert 2 <= period <= 28
        if panel == "long":
            assert period >= 20


def test_lifetime():
    row = lifetime(Conditioned().eval(), 0, True)
    report = summarize([row])
    assert report["after"]["n"] == 256
    assert report["irregular"]["n"] == 2048
    assert len(report["checks"]) == 3
    for arm, scores in row["panels"]["broken"]["scores"].items():
        for i, record in enumerate(scores):
            assert (
                record["trajectory"][:32]
                == row["panels"]["periodic"]["scores"][arm][i]["trajectory"][:32]
            )


def test_clock_bank_matches_explicit_paths():
    from experiments.dia26 import clock_bank

    z = torch.rand(
        64, 2, dtype=torch.double, generator=torch.Generator().manual_seed(12)
    )
    estimate, log_z = clock_bank(z)
    path = (torch.arange(64)[:, None] // torch.arange(1, 33)) % 2
    path = torch.cat((path, 1 - path), 1)
    likelihood = z.gather(1, path).cumprod(0)
    torch.testing.assert_close(log_z[:, 1], likelihood.mean(1).log())
    torch.testing.assert_close(
        estimate[:, 1], (likelihood * (path == 0)).sum(1) / likelihood.sum(1)
    )


def test_compact_run():
    row = lifetime(Conditioned().eval(), 0, True, compact=True)
    report = summarize([row], compact=True)
    assert report["offset"]["n"] == 512
    assert len(report["checks"]) == 4
    for k in report["long"]["correct"]:
        assert report["long"]["correct"][k][1] == sum(
            report[g]["correct"][k][1] for g in ("early_long", "late_long")
        )


def test_renew():
    from experiments.dia26 import clock_bank, renewing_clock

    z = torch.rand(64, 2, dtype=torch.double)
    for new, ref in zip(renewing_clock(z, 0), clock_bank(z), strict=True):
        torch.testing.assert_close(new, ref[:, 0])
    torch.testing.assert_close(renewing_clock(z[:21])[0], renewing_clock(z)[0][:21])
    row = lifetime(Conditioned().eval(), 0, True, True, True)
    assert 0 < sum(row["panels"]["missing"]["missing"]) < 64
    assert row["panels"]["change"]["choices"] == row["panels"]["missing"]["choices"]
    assert "DIA30" in summarize([row], True, True)["checks"]
