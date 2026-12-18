"""The pair production in the magnetic field, in photon-photon collisions and in
the target gas share the deposit of an e+- on the lepton grid.

The function is in model/, because a module of physics/ imports no physics
module outside its own folder."""

from am3_mojo.model.arrays import AM3Arrays
from am3_mojo.utils.buffers import FPtr, pd
from am3_mojo.utils.libm import c_log
from am3_mojo.utils.linalg import MatD
from am3_mojo.utils.specfun import grid_share

# The solver of AM3 keeps the lepton bins below this one empty.
comptime FIRST_LEPTON_BIN = 2


def deposit_lepton(dat: AM3Arrays, mut K: MatD, j: Int, g: Float64, w: Float64):
    """The two bins around g share the e+-, so that the deposit keeps their
    number and their energy."""
    deposit_lepton_row(dat, pd(K.data).unsafe_offset(j * dat.nbins_lep), g, w)


@always_inline
def deposit_lepton_row(dat: AM3Arrays, row: FPtr, g: Float64, w: Float64):
    """A loop that takes the column j of K once writes only the column. With
    K, the compiler stores the fields of K again after each deposit, and
    threads that share K then fight over its cache lines. The Compton and pair
    kernels of the target gas, one row per task, then took longer on 4 threads
    than on one."""
    var nl = dat.nbins_lep
    var l: Int
    var share: Float64
    if g >= dat.egrid_lep[nl - 1]:
        l = nl - 2
        share = 1.0
    else:
        l, share = grid_share(
            g, pd(dat.egrid_lep), c_log(dat.egrid_lep[0]), dat.dlnE, nl
        )
    if l < 0:
        return
    if l >= FIRST_LEPTON_BIN:
        row[unsafe_offset=l] += w * (1.0 - share)
    if l + 1 >= FIRST_LEPTON_BIN:
        row[unsafe_offset=l + 1] += w * share
