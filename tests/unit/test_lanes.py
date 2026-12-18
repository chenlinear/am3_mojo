"""Results do not depend on the batches of the solver.

A component's step takes the same operations in any SIMD lane of any batch and
alone (_LANE_ARITHMETIC in solver/step.mojo). So runs with AM3_MOJO_LANES=1
(each component alone) and 4 (the default: up to 4 in a batch) must be bitwise
identical. Some tests compare a component between runs with other processes on
and off. They rely on this, because those runs batch the component with other
components.
"""

import numpy as np

from support.runs import run_scenario


def test_alone_equals_batched(tmp_path):
    # This scenario has the most components of every species to batch.
    a, b = (
        run_scenario(
            "mojo",
            "leptohadronic_all",
            tmp_path / f"{lanes}.npz",
            steps=100,
            every=50,
            env={"AM3_MOJO_LANES": lanes},
        )
        for lanes in ("1", "4")
    )
    assert a.files == b.files
    assert [
        k for k in a.files if not np.array_equal(a[k], b[k], equal_nan=True)
    ] == []
