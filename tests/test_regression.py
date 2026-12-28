"""Frozen output of the planned case. If this fails, the numbers changed: find out why.

Values were produced by version 0.1.0 after it passed test_verification.py.
"""
import numpy as np

from thermoflux import simulate

TIMES = [1, 5, 20, 60, 300, 1200]
EXPECTED = {
    "T1": [21.609811, 25.982641, 28.508718, 27.162612, 26.56633, 26.008837],
    "T2": [21.0, 21.025432, 22.568764, 25.774049, 26.562813, 26.005802],
}


def test_planned_case_is_unchanged(planned):
    s = simulate(planned.case, planned.t_end, planned.dt)
    for q in planned.sensors[:2]:
        got = q.read(s)[np.rint(np.array(TIMES) / planned.dt).astype(int)]
        assert np.abs(got - EXPECTED[q.name]).max() < 2e-6, q.name


def test_same_input_gives_identical_output(planned):
    a, b = (simulate(planned.case, 60, 0.1) for _ in range(2))
    assert np.array_equal(a.T, b.T)
