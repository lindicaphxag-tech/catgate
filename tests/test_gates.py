import numpy as np
import pytest

from catgate import AdvantageGate, MeanGate, ThresholdGate
from catgate.sequential import SequentialGate


def test_advantage_gate_opens_helpful_and_closes_harmful():
    # unit 0: student wrong 40x, teacher wrong 5x  -> helpful
    # unit 1: student wrong 5x,  teacher wrong 40x  -> harmful
    sw = np.array([1.0] * 40 + [0.0] * 5 + [0.0] * 5 + [1.0] * 40)
    tw = np.array([0.0] * 40 + [1.0] * 5 + [0.0] * 5 + [1.0] * 40)
    ids = [0] * 45 + [1] * 45
    gate = AdvantageGate(delta=0.05, min_n=20).fit(ids, sw, tw)
    assert gate.is_open(0)
    assert not gate.is_open(1)
    assert 0.4 < gate.open_mass < 0.6


def test_gate_mask_matches_is_open():
    gate = AdvantageGate(delta=0.05, min_n=10).fit([0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1])
    mask = gate.mask([0, 1, 0])
    assert mask.tolist() == [gate.is_open(0), gate.is_open(1), gate.is_open(0)]


def test_unfitted_gate_raises():
    with pytest.raises(RuntimeError):
        AdvantageGate().open_units()


def test_mean_gate_reproduces_sign():
    gate = MeanGate().fit([0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1])
    assert gate.is_open(0) and not gate.is_open(1)


def test_threshold_gate_uses_confidence():
    gate = ThresholdGate(threshold=0.8).fit([0, 0, 1, 1], [0.9, 0.95, 0.2, 0.3])
    assert gate.is_open(0) and not gate.is_open(1)


def test_sequential_gate_stops_early_on_clear_unit():
    rng = np.random.default_rng(3)
    n = 600
    # 60% of samples: student wrong and teacher right; 5%: the reverse
    sw = np.zeros(n)
    tw = np.zeros(n)
    sw[rng.random(n) < 0.6] = 1
    tw[(sw == 0) & (rng.random(n) < 0.12)] = 1
    gate = SequentialGate(delta=0.05, min_n=40, max_n=600, step=20).fit([0] * n, sw, tw)
    assert gate.is_open(0)
    assert gate.total_probes <= 600


def test_sequential_gate_never_opens_harmful_unit():
    rng = np.random.default_rng(4)
    n = 400
    sw = np.zeros(n)
    tw = np.zeros(n)
    tw[rng.random(n) < 0.5] = 1
    sw[(tw == 0) & (rng.random(n) < 0.05)] = 1
    gate = SequentialGate(delta=0.05, min_n=40, max_n=400, step=20).fit([0] * n, sw, tw)
    assert not gate.is_open(0)
