"""Several simulations can reuse kernels initialized once. From the second set
of settings on, a reused object gives bitwise the results of a fresh one with
its own init_kernels(). (In the first set of settings, both modes run the same
calls.) The last set of settings repeats the first, and the reused object gives
bitwise the results of its first run again. So nothing leaks from one run into
the next, also from a run that stopped with an error.
"""

import numpy as np
import pytest

from support.reuse_runner import CONFIGS, UNIT_SETUPS, apply_config
from support.runs import config, run_reuse
from support.scenarios import dump_state
from support.setups import evolve, new


@pytest.fixture(scope="module")
def runs():
    return {
        (s, m): run_reuse("mojo", s, m, rerun=True)
        for s in UNIT_SETUPS
        for m in ("reused", "fresh")
    }


def bitwise_diff(A, B):
    assert A.keys() == B.keys()
    return [n for n in A if not np.array_equal(A[n], B[n], equal_nan=True)]


# In ssc_external and exotic, the first two sets of settings set user arrays
# and the third does not. So the third shows that clear_am3() resets them.
@pytest.mark.parametrize("setup", list(UNIT_SETUPS))
def test_reused_equals_fresh(runs, setup):
    reused, fresh = runs[setup, "reused"], runs[setup, "fresh"]
    last = len(CONFIGS) - 1
    differ = {
        f"set of settings {k}, reused against fresh": bitwise_diff(
            config(reused, k), config(fresh, k)
        )
        for k in range(1, len(CONFIGS))
    }
    differ["last set of settings against the first"] = bitwise_diff(
        config(reused, last), config(reused, 0)
    )
    assert {k: v for k, v in differ.items() if v} == {}


# Without clear_am3(), a run starts from the state that the run before it left.
# So its results differ from those of a fresh object (the reuse figures show
# this mode). They must still be the same in every process. (A solver's step in
# a batch of 4 lanes after a step alone once wrote past the end of its arrays
# of crossing points. These runs then came out different every time.)
def test_no_clear_is_reproducible():
    a = run_reuse("mojo", "leptohadronic", "no_clear", rerun=True)
    A = [config(a, k) for k in range(len(CONFIGS))]  # (read before the rerun)
    b = run_reuse("mojo", "leptohadronic", "no_clear", rerun=True)
    for k in range(len(CONFIGS)):
        assert bitwise_diff(A[k], config(b, k)) == [], f"set of settings {k}"


@pytest.fixture(scope="module")
def object_and_state():
    a = new()
    apply_config(a, CONFIGS[0])
    return a, dump_state(evolve(a, 5))


# An error can come while other threads still work on the step. The step then
# waits for them before it raises the exception. Here, the overflow of the
# source stops the step in the electrons.
def test_object_after_an_error(object_and_state):
    a, expected = object_and_state
    a.clear_am3()
    apply_config(a, CONFIGS[0])
    evolve(a, 2)
    a.set_injection_rate_electrons(np.full(a.get_grid_size_lep(), 1e308))
    with pytest.raises(Exception, match="not finite"):
        evolve(a, 2)
    a.clear_am3()
    apply_config(a, CONFIGS[0])
    assert bitwise_diff(dump_state(evolve(a, 5)), expected) == []
