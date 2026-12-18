"""tests/literature_checks/magnetic_pairs/README.md derives the synchrotron loss
of a particle in the quantum regime, over the classical one.

The loss is the power of the quantum-synchrotron emission of the e+-: that of
Berestetskii, Lifshitz & Pitaevskii (eq. 90.25), averaged over the directions of
the particles. So the e+- lose the energy that they emit.

AM3 takes an interpolation instead, 1 / (1 + sqrt(2) chi^(2/3))^2, with the chi
of a particle that moves across the field. AM3 also rounds m_e c^2 / B_cr to
1.2e-8 eV/G. Its e+- of chi = 0.1 to 3000 thus emit 1.17 to 1.46 times the
energy that they lose (an AM3 bug)."""

from std.math import sqrt
from am3_mojo.utils.buffers import Vec, WD, pd
from am3_mojo.utils.constants import PI
from am3_mojo.utils.libm import c_exp, c_pow
from am3_mojo.utils.specfun import mean_k23

# The trapezoidal rule in ln z converges faster than any power of its step. With
# this step, the factor is right to 1e-9. The nodes run from z = 30 down to
# 6e-20, which serves chi up to 1e12. Above, the factor falls as chi^(-4/3), its
# quantum limit, to 3e-8.
comptime LOSS_STEP: Float64 = 0.4
comptime LOSS_NODES = 15 * WD
comptime LOSS_CHI_MAX: Float64 = 1.0e12


struct QuantumLoss(Copyable, Movable):
    var a: Vec
    var w: Vec

    def __init__(out self):
        self.a = Vec()
        self.w = Vec()

    def _build(mut self):
        var norm = 9.0 * sqrt(3.0) / (16.0 * PI) * LOSS_STEP
        for k in range(LOSS_NODES):
            var z = 30.0 * c_exp(-LOSS_STEP * Float64(k))
            self.a.append(1.5 * z)
            self.w.append(norm * z * z * mean_k23(z))

    def __call__(mut self, chi: Float64) -> Float64:
        # The nodes depend on neither the particle nor the field.
        if len(self.w) == 0:
            self._build()
        if chi > LOSS_CHI_MAX:
            return self(LOSS_CHI_MAX) * c_pow(chi / LOSS_CHI_MAX, -4.0 / 3.0)
        comptime V = SIMD[DType.float64, WD]
        var a = pd(self.a)
        var w = pd(self.w)
        var s = V(0.0)
        for k in range(0, LOSS_NODES, WD):
            var r = 1.0 / a.unsafe_offset(k).unsafe_load[width=WD]().fma(
                V(chi), V(1.0)
            )
            s += (
                w.unsafe_offset(k).unsafe_load[width=WD]()
                * r
                * r
                * (4.0 - 3.0 * r * (1.0 - r))
            )
        return s.reduce_add()
