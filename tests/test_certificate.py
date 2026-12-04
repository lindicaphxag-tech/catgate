import math

import numpy as np
import pytest

from catgate.certificate import certify_mcnemar, empirical_bernstein_interval, mcnemar_interval


def test_empirical_bernstein_contains_mean():
    rng = np.random.default_rng(0)
    z = rng.normal(0.2, 0.3, size=200)
    lcb, ucb = empirical_bernstein_interval(z, 0.05, loss_bound=2.0)
    assert lcb <= z.mean() <= ucb
    assert lcb < 0.2 < ucb


def test_empirical_bernstein_rejects_out_of_bound():
    with pytest.raises(ValueError):
        empirical_bernstein_interval([0.0, 5.0], 0.05, loss_bound=1.0)


def test_empirical_bernstein_needs_two_samples():
    with pytest.raises(ValueError):
        empirical_bernstein_interval([0.1], 0.05, loss_bound=1.0)


def test_mcnemar_positive_when_teacher_clearly_better():
    lcb, ucb = mcnemar_interval(70, 10, 0.05, 200)
    assert lcb > 0
    assert ucb > lcb


def test_mcnemar_negative_when_teacher_worse():
    lcb, _ = mcnemar_interval(10, 70, 0.05, 200)
    assert lcb < 0


def test_mcnemar_zero_discordant():
    assert mcnemar_interval(0, 0, 0.05, 100) == (0.0, 0.0)


def test_certificate_opens_only_helpful_unit():
    # good: 40 discordant in the teacher's favour, 5 against, 35 concordant
    # bad:  5 in the teacher's favour, 40 against, 35 concordant
    sw = np.array([1.0] * 40 + [0.0] * 5 + [0.0] * 35 + [1.0] * 5 + [0.0] * 40 + [0.0] * 35)
    tw = np.array([0.0] * 40 + [1.0] * 5 + [0.0] * 35 + [0.0] * 5 + [1.0] * 40 + [0.0] * 35)
    ids = ["good"] * 80 + ["bad"] * 80
    certs = certify_mcnemar(ids, sw, tw, delta=0.05, min_n=40)
    assert certs["good"].lcb > 0
    assert certs["bad"].lcb < 0


def test_certificate_marks_thin_units_as_infinite_bound():
    certs = certify_mcnemar(["a"] * 5 + ["b"] * 50, [1.0] * 55, [0.0] * 55, delta=0.05, min_n=20)
    assert certs["a"].lcb == -math.inf


def test_certificate_is_deterministic():
    rng = np.random.default_rng(1)
    sw = rng.integers(0, 2, 300).astype(float)
    tw = rng.integers(0, 2, 300).astype(float)
    ids = ["u"] * 300
    first = certify_mcnemar(ids, sw, tw)["u"]
    second = certify_mcnemar(ids, sw, tw)["u"]
    assert first.lcb == second.lcb
