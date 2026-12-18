"""Each folder holds what happens when two kinds of things meet, with one file
for each product or process. Two processes share their kinematics or their
cross section only where the same things meet. So what the files of a folder
share is in its common.mojo, and no folder needs another one. The cooling rates
that the solver takes are physics too: the inverse-Compton rates in
electron_gamma/ic_cooling.mojo and the quantum synchrotron loss in
magnetic_field/syn_cooling.mojo.

Import rule: a module of physics/ imports no physics module outside its own
folder. What several folders need is in model/ or utils/. The numerical methods
of utils/ know no particles. The data of one process that another process needs
go through simulation/manager.mojo.
tests/unit/test_structure.py checks the rule.
"""
