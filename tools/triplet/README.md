# Triplet pair production tables

These scripts compute the tables of triplet pair production, $\mathrm{e}^\pm\gamma$ $\to \mathrm{e}^\pm\mathrm{e}^+\mathrm{e}^-$, in `src/am3_mojo/physics/electron_gamma/triplet_tables.mojo`, which `src/am3_mojo/physics/electron_gamma/triplet.mojo` uses. The [triplet pair production page](../../tests/literature_checks/triplet/README.md) of the literature checks describes the method and derives the equations that use the tables. The four scripts:
- `qed_triplet.py`: the lowest-order QED matrix element, from all eight Feynman diagrams.
- `kinematics.py`: the three-body phase space in the rest frame of the target electron.
- `produce.py`: the cross section and the distributions of the products' energy fractions at 60 photon energies, integrated with VEGAS.
- `make_tables.py`: the Mojo tables from the output of `produce.py`.

To regenerate the tables after `uv sync`, which installs `vegas` and `gvar` with the rest of the [development set-up](../../README.md#development-set-up):

```bash
.venv/bin/python tools/triplet/produce.py results/tools/triplet \
    && .venv/bin/python tools/triplet/make_tables.py results/tools/triplet src/am3_mojo/physics/electron_gamma/triplet_tables.mojo
```

A new run reproduces the tables in `src/` within their Monte Carlo errors, not bit for bit. The docstrings of `produce.py` and `make_tables.py` tell why, and when the scripts compute a file again or stop.

After new tables, run `make test-unit`. Two tests of `tests/unit/test_added_processes.py` cover the tables:
- `test_triplet_cross_section_tables` compares the tabulated cross section with the threshold and high-energy expansions of Lee, Lyubyakin & Stotsky (2021), which the page gives.
- `test_triplet_kernels` tests the products' distributions, also above the last node, where `triplet.mojo` extends them.
