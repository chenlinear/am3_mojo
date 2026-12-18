"""The cold e+- below the lepton grid.

The solver of AM3 keeps the lepton bins 0 and 1 empty (gamma < e^0.15 = 1.16).
While gas annihilation acts, the e+- that cool below the grid join a store of
cold e+- at rest, instead of leaving.
tests/literature_checks/gas_annihilation/README.md derives the step.

Limits:
  * The e+- that the processes make below the grid do not join the store. They
    leave, as in AM3, because the kernels of the processes leave them out (for
    example deposit_lepton), and the solver drops the sources of bins 0 and 1.
  * The solver takes the annihilations with the cold e+- at a guess, the cold
    densities at the start of the step. cold_pair_step corrects them for the
    densities at its end. So a steady state does not depend on the time step.
    Neither do its 511 keV line and the split between its annihilations in
    flight and at rest. But where the cold densities change within a step, the
    result depends on the length of the step (the next two points). Steps well
    below the time in which the cold densities change avoid this.
  * Where the cold partners fall within a step, the bins keep the e+- that the
    partners no longer take (PartnerTerms). The step leaves them on the grid,
    and they cool or escape in the next steps. Where the partners fall far
    below their density at the start of a step, these are up to all the e+-
    that went through a bin in the step. For example, take e+ injected at
    gamma = 55, 1 per cm^3 and s, that cool in 20 s per e-fold through a store
    of 1e14 cold e- per cm^3. The cold e- escape in 1e4 s, and their feed
    stops. 1e4 s later, the grid holds 23.2 e+ per cm^3 in steps of 10 s, 24.5
    in steps of 1e3 s and 33.2 in one step. 1e5 s later, it holds 70.6 in steps
    of 10 s, 86.3 in steps of 1e4 s and 7.0e4 in one step.
  * Where the partners rise within a step, the losses that the solver passed on
    at the guess stay passed on. So the bins below and the store get the e+-
    that the partners take in the bins above in the exact solution. The grid
    then holds too many e+- until the partners settle. If the store of the
    example above fills from 0 instead, the grid holds 44.6 e+ per cm^3 after
    1e3 s in steps of 10 s and 69.7 in one step. After 1e4 s, it holds 16.6 in
    steps of 10 s and 56.3 in one step, and after 3e4 s, 12.6 in steps of 10 s
    and 13.4 in steps of 1e4 s.
  * A step makes the pairs of the absorbed photons from the photons at its
    start (tests/reference/README.md, Kept as in AM3). Far beyond the step
    limit of these processes, in a box without escape, the e- of the pairs
    fill the store. In one such box, a step of 1e246 s leaves 3e219 cold e-
    per cm^3. The getters of that step are finite. But the photon source of
    their scattering at rest then exceeds the largest double in 1/cm^3/s. So
    every later step raises "the source of photon is not finite", until
    clear_particle_densities().
"""

from std.math import isfinite, sqrt
from am3_mojo.utils.buffers import (
    FPtr,
    Vec,
    fill_zero,
    resize_zero,
    zeros,
)
from am3_mojo.utils.libm import c_exp, c_expm1

# LOSS_ROUNDING bounds the rounding of the loss of a bin in LossSplit.run, per
# unit of the magnitudes that it adds. The bound is four operations, with a
# margin of two.
comptime LOSS_ROUNDING = 4.0 * 2.220446049250313e-16
comptime LOSS_TRUST = 0.01
# This cap of beta of PartnerTerms keeps beta z of a partner density near 0 from
# being inf times 0.
comptime BETA_MAX = 1e300


def cooled_below_grid(
    n0: Vec,
    n1: Vec,
    q: Vec,
    a: Vec,
    A: Vec,
    m: Vec,
    lo: Int,
    dt: Float64,
    drop: Float64,
    escape_alone: Float64,
) -> Float64:
    """A bin loses particles to its sink and, by cooling, to the bin below. The
    rates are a + m and |A| / drop, both times the integral of its density over
    the step. Here m holds the rates of the slow-Compton moves, which the solver
    adds to the sink a (SolverAlgorithm.slow_move). So the loss of a bin,
    n0 - n1 + q dt plus the inflow from the bin above, splits in the ratio of
    the two rates. The part of cooling is the inflow of the bin below. The step
    of the solver leaves out the top bin.

    The split holds exactly where the solver takes the donor-cell equations
    (regime 2 of solver/step.mojo) or cooling alone. Where it takes escape and
    cooling along the characteristics (regime 3), the flux through a face is not
    that of the mean density of the bin. So the split is approximate there.

    A bin whose |A| is below escape_alone times its a takes escape alone
    (regime 1), and the solver does not cool it. Here escape_alone is the
    threshold_esc_dom of the solver, 0.01 by default. The moves do not count in
    this test, as in the test of the solver. Such a bin passes on nothing if the
    bin below takes escape alone too or is below the grid.

    A balance of the whole grid with the sinks a n1 dt is wrong. The sinks of
    the solver are exponentials, so such a balance puts about (a dt)^2 / 2 of
    the particles below the grid, a quarter of them at a dt = 1. A loss below
    zero comes from rounding, and counts as zero."""
    var split = LossSplit(a, A, m, lo, len(n0), drop, escape_alone)
    var moved = Vec()
    return split.run[False](n0, n1, q, dt, len(n0) - 2, moved)


struct LossSplit(Copyable, Movable):
    """The shares of the cooling and of the slow-Compton moves in the loss of
    each bin (cooled_below_grid) depend on the rates alone. So one split serves
    all the e+- with these rates."""

    var lo: Int
    var cool: Vec
    var move: Vec
    var rate: Vec

    def __init__(
        out self,
        a: Vec,
        A: Vec,
        m: Vec,
        lo: Int,
        nb: Int,
        drop: Float64,
        escape_alone: Float64,
    ):
        self.lo = lo
        self.cool = zeros(nb)
        self.move = zeros(nb)
        self.rate = zeros(nb)
        var nm = len(m)
        for i in range(lo, nb - 1):
            var ai = max(a[i], 0.0)
            var ci = max(A[i], 0.0)
            if ci < escape_alone * ai and (
                i == lo
                or max(A[i - 1], 0.0) < escape_alone * max(a[i - 1], 0.0)
            ):
                ci = 0.0
            var mi = max(m[i], 0.0) if i < nm else 0.0
            ai += mi
            var k = ci / drop
            var total = ai + k
            if total > 0.0:
                self.cool[i] = k / total
                self.move[i] = mi / total
                self.rate[i] = total

    def run[
        record: Bool
    ](
        self,
        n0: Vec,
        n1: Vec,
        q: Vec,
        dt: Float64,
        top: Int,
        mut moved: Vec,
    ) -> Float64:
        """The chain starts at the bin top, so the bins above it must hold
        nothing. The part of the moves in the loss of a bin (moved) is exact
        where cooled_below_grid is.

        Without record, a bin whose loss comes out below 0 passes nothing on.
        With record, the loss counts as it is, so that the moves stay linear in
        the densities. Where the solver steps along the characteristics with
        escape (regime 3), the split is not exact, and such losses come from it.

        With record, the chain also carries a bound of its error. The loss of a
        bin is a difference of nearly equal numbers where the step changes the
        bin little. So in the tail of a spectrum, below bins that hold many more
        e+-, the rounding of those bins can outgrow the loss. Below bins with
        1e10 to 1e60 times more e+-, it gave moves of -3e-3 and 2.5e-2 of a bin
        where the true moves were 1e-17 of it. Where the bound exceeds
        LOSS_TRUST of the loss, the bin takes the local estimate (_local). The
        estimate can miss by either value, and the bins below take that miss in
        their inflow, so it joins the bound. A bin below whose own loss is not
        much larger takes the estimate too. So a tail takes the estimates, which
        hold the error of its own bins alone."""
        var inflow = 0.0
        var err = 0.0
        comptime if record:
            fill_zero(moved)
        for i in range(min(top, len(n0) - 2), self.lo - 1, -1):
            var lost = n0[i] - n1[i] + q[i] * dt + inflow
            comptime if record:
                err += LOSS_ROUNDING * (
                    abs(n0[i]) + abs(n1[i]) + abs(q[i] * dt) + abs(inflow)
                )
                # A bin that nothing entered or left, as in a row that the
                # solver left idle (the rule of AM3 for a source below 1e-100),
                # lost nothing. Its estimate is rate * n dt, which creates e+-
                # for a huge dt.
                var still = q[i] == 0.0 and inflow == 0.0 and n0[i] == n1[i]
                if err > LOSS_TRUST * abs(lost) and not still:
                    var local = self._local(i, n0[i], n1[i], dt)
                    # The estimate can miss the loss by either value, and the
                    # bins below take the miss in their inflow.
                    err += abs(lost) + abs(local)
                    lost = local
                moved[i] = lost * self.move[i]
                inflow = lost * self.cool[i]
                err *= self.cool[i]
            else:
                inflow = lost * self.cool[i] if lost > 0.0 else 0.0
        return inflow

    def partners(
        self,
        n0: Vec,
        n1: Vec,
        q: Vec,
        dt: Float64,
        top: Int,
        R: Vec,
        guess: Float64,
        mut T: PartnerTerms,
    ) -> Float64:
        """The sink of the bin i holds R_i guess for the annihilations in flight
        with the cold partners (PartnerTerms). R_i is their rate coefficient,
        and guess is the density of the cold partners that the solver took. So
        they take the share R_i guess over the rate of all its losses
        (self.rate) of its loss, and its other losses take the rest.

        The chain is that of run[False], and its result is the same. So the cold
        partners take the share of the loss that the feed leaves, and the count
        and the feed add up to the loss of the grid."""
        T.reset(len(n1), guess)
        var inflow = 0.0
        for i in range(min(top, len(n0) - 2), self.lo - 1, -1):
            var lost = n0[i] - n1[i] + q[i] * dt + inflow
            var r = self.rate[i]
            if lost > 0.0 and r > 0.0 and i < len(R) and R[i] > 0.0:
                # The share is at most 1, as the sink holds R_i guess.
                T.set(
                    i,
                    n1[i],
                    lost,
                    min(R[i] * guess / r, 1.0),
                    R[i] * (lost / r),
                )
            inflow = lost * self.cool[i] if lost > 0.0 else 0.0
        return inflow

    def moved_lanes[
        W: Int
    ](
        self,
        n1: Array[FPtr, W],
        q: Array[FPtr, W],
        tops: Array[Int, W],
        dt: Float64,
        dst: FPtr,
    ):
        """One chain waits for the inflow of the bin above in each bin, so it
        keeps the core idle. The lanes run W chains at once. Each lane takes the
        operations of run[True] in their order, with n0 = 0, so it gives the
        same numbers to the bit. A lane takes 0 above its top, so its chain
        starts there, as in run[True]. dst must hold zeros below lo."""
        comptime V = SIMD[DType.float64, W]
        var top = self.lo - 1
        var tv = SIMD[DType.int64, W](0)
        comptime for l in range(W):
            top = max(top, tops[l])
            tv[l] = Int64(tops[l])
        var zero = V(0.0)
        var inflow = V(0.0)
        var err = V(0.0)
        for i in range(top, self.lo - 1, -1):
            var nv = V(0.0)
            var qv = V(0.0)
            # The lanes have a constant index, because an index that the loop
            # computes takes a trip through memory.
            comptime for l in range(W):
                nv[l] = n1[l][unsafe_offset=i]
                qv[l] = q[l][unsafe_offset=i]
            var valid = tv.ge(Int64(i))
            nv = valid.select(nv, zero)
            qv = valid.select(qv, zero)
            var lost = zero - nv + qv * dt + inflow
            err += LOSS_ROUNDING * (
                abs(zero) + abs(nv) + abs(qv * dt) + abs(inflow)
            )
            var trust = err.gt(LOSS_TRUST * abs(lost))
            if trust.reduce_or():
                for l in range(W):
                    if trust[l]:
                        var local = self._local(i, 0.0, nv[l], dt)
                        err[l] += abs(lost[l]) + abs(local)
                        lost[l] = local
            dst.unsafe_offset(i * W).unsafe_store(lost * self.move[i])
            inflow = lost * self.cool[i]
            err *= self.cool[i]

    def _local(self, i: Int, n0: Float64, n1: Float64, dt: Float64) -> Float64:
        """This estimate of the loss of the bin i takes an inflow that does not
        change in the step (integral). Its rounding is that of the bin, and it
        is at least 0 for n0, n1 >= 0."""
        return self.rate[i] * self.integral(i, n0, n1, 0.0, dt)

    def ramp(self, i: Int, n0_up: Float64, n1_up: Float64) -> Float64:
        return self.rate[i + 1] * self.cool[i + 1] * (n1_up - n0_up)

    def held_terms(self, i: Int, dt: Float64) -> HeldTerms:
        """The factors of integral for the bin i depend on its rates alone. So
        the rows with these rates take them once for all."""
        var x = self.rate[i] * dt
        var p1 = _phi1(x)
        var p2 = _phi2(x)
        return HeldTerms(p1, c_exp(-x), p2 / p1, _phi3(x) - p2 * p2 / p1)

    @staticmethod
    def integral_of(
        t: HeldTerms, n0: Float64, n1: Float64, g: Float64, dt: Float64
    ) -> Float64:
        """integral_of takes the operations of integral, with the factors of
        held_terms."""
        return dt * (n0 * t.p1 + (n1 - n0 * t.e) * t.r + g * dt * t.s)

    def integral(
        self, i: Int, n0: Float64, n1: Float64, g: Float64, dt: Float64
    ) -> Float64:
        """The integral of the density of the bin i over the step takes an
        inflow that changes linearly in the step, F = F0 + g t / dt (ramp).
        With x the rate of the losses of the bin times dt,
        n1 = n0 e^-x + F0 dt phi1(x) + g dt phi2(x), and the integral is
        dt (n0 phi1 + F0 dt phi2 + g dt phi3). F0 follows from n1, so the
        integral is
        dt (n0 phi1 + (n1 - n0 e^-x) phi2 / phi1 + g dt (phi3 - phi2^2 / phi1)).

        The integral is linear in n0, n1 and g. It is exact for escape alone
        (regime 1), and for the donor-cell equations (regime 2) where the
        inflow changes linearly in the step. With g = 0, it is at least 0 for
        n0, n1 >= 0. With g > 0, it comes out below 0 where the inflow grows
        much faster than linearly, as at a steep front of e+- that cool into
        the bin."""
        var x = self.rate[i] * dt
        var p1 = _phi1(x)
        var p2 = _phi2(x)
        return dt * (
            n0 * p1
            + (n1 - n0 * c_exp(-x)) * (p2 / p1)
            + g * dt * (_phi3(x) - p2 * p2 / p1)
        )


@fieldwise_init
struct HeldTerms(Copyable, ImplicitlyCopyable, Movable):
    var p1: Float64
    var e: Float64
    var r: Float64
    var s: Float64


def _phi1(t: Float64) -> Float64:
    if t == 0.0:
        return 1.0
    return -c_expm1(-t) / t


def _phi2(t: Float64) -> Float64:
    """Near 0, the function takes the series of (t - 1 + e^-t) / t^2, because
    the difference cancels."""
    if abs(t) < 0.1:
        var term = 0.5
        var s = 0.0
        for n in range(14):
            s += term
            term *= -t / Float64(n + 3)
        return s
    if t >= 1e8:
        # e^-t is gone, and t^2 overflows from t = 1.3e154.
        return (1.0 - 1.0 / t) / t
    return (t + c_expm1(-t)) / (t * t)


def _phi3(t: Float64) -> Float64:
    """Near 0, the function takes the series of (1/2 - _phi2(t)) / t, because
    the difference cancels."""
    if abs(t) < 0.1:
        var term = 1.0 / 6.0
        var s = 0.0
        for n in range(14):
            s += term
            term *= -t / Float64(n + 4)
        return s
    return (0.5 - _phi2(t)) / t


@always_inline
def _times(a: Float64, b: Float64) -> Float64:
    """The product is 0 if either factor is 0, also if the other factor is
    inf."""
    if a == 0.0 or b == 0.0:
        return 0.0
    return a * b


struct PartnerTerms(Movable):
    """The sink of the solver held R_i guess for the annihilations in flight of
    the e- or e+ of the grid with the cold partners (LossSplit.partners). Of the
    loss of the bin i in the step, they took C_i, the count of the solver. The
    other losses of the bin (cooling, moves, escape and the other sinks) took
    O_i. With n1_i its density at the end of the step, S_i = n1_i + C_i and
    I_i = S_i + O_i, all that the bin held in the step.

    At a partner density z below the guess, the e+- that the partners do not
    take stay in the bin. As one cell of backward Euler with the annihilations
    alone, the bin keeps n1_i (1 + beta_i guess) / (1 + beta_i z) (partner_keep)
    and loses S_i beta_i z / (1 + beta_i z) to the partners. Here beta_i is R_i
    times the integral of its density over the step, per unit of n1_i. In the
    exact solution, the e+- that the partners do not take cool or escape like
    the others of the bin. But these losses put them where the store cannot take
    them in this step.

    Above the guess, the losses that the solver passed on stay passed on, and
    the bin pays the extra annihilations from its density. As one cell of
    backward Euler with all its losses, it keeps
    n1_i (1 + beta_up_i guess) / (1 + beta_up_i z). Here beta_up_i is the same
    integral per unit of n1_i + O_i. So the bin keeps at least its share of a
    steady state at z, however long the step. It loses
    c_i + K_i beta_up_i z / (1 + beta_up_i z), with
    K_i = n1_i (1 + beta_up_i guess) and c_i = C_i O_i / (n1_i + O_i).

    Both sides lose C_i at z = guess (partner_count). There, the slope above is
    S_i / I_i of the slope below. So the loss rises and is concave in z. beta_i
    and beta_up_i stop at BETA_MAX."""

    var guess: Float64
    var S: Vec
    var beta: Vec
    var K: Vec
    var c: Vec
    var beta_up: Vec

    def __init__(out self):
        self.guess = 0.0
        self.S = Vec()
        self.beta = Vec()
        self.K = Vec()
        self.c = Vec()
        self.beta_up = Vec()

    def reset(mut self, n: Int, guess: Float64):
        self.guess = guess
        resize_zero(self.S, n)
        resize_zero(self.beta, n)
        resize_zero(self.K, n)
        resize_zero(self.c, n)
        resize_zero(self.beta_up, n)

    def set(
        mut self, i: Int, n1: Float64, lost: Float64, phi: Float64, b: Float64
    ):
        """K_i and c_i take the ratios n1 / (n1 + O) and O / (n1 + O), which are
        at most 1, so that neither overflows."""
        var C = lost * phi
        var O = lost - C
        var held = n1 + O
        self.S[i] = n1 + C
        self.beta[i] = min(b / n1, BETA_MAX) if n1 > 0.0 else BETA_MAX
        if held > 0.0:
            self.beta_up[i] = min(b / held, BETA_MAX)
            self.K[i] = n1 + C * (n1 / held)
            self.c[i] = C * (O / held)
        else:
            # The partners took all that the bin held.
            self.beta_up[i] = BETA_MAX
            self.c[i] = C


@always_inline
def partner_count(T: PartnerTerms, i: Int, z: Float64) -> Float64:
    if z <= T.guess:
        return T.S[i] * _taken(T.beta[i] * z)
    return T.c[i] + T.K[i] * _taken(T.beta_up[i] * z)


@always_inline
def partner_keep(T: PartnerTerms, i: Int, z: Float64) -> Float64:
    """The code divides both terms of the share (1 + b guess) / (1 + b z) of
    PartnerTerms by b. So neither product overflows, and the share is 1 at
    z = guess. Where the share overflows, at a guess above 1e-300 / b times the
    largest number, the bin keeps all."""
    var b = T.beta[i] if z <= T.guess else T.beta_up[i]
    if not (b > 0.0):
        return 1.0
    var inv = 1.0 / b
    var keep = (inv + T.guess) / (inv + z)
    return keep if isfinite(keep) else 1.0


struct _Shares(Movable):
    """The bins with beta_i z_max <= 1e-6 take the series of
    sum_i W_i dlnE beta_i z / (1 + beta_i z) to the third order, as three sums.
    The series is right to 1e-18 of their part."""

    var w: Vec
    var b: Vec
    var m1: Float64
    var m2: Float64
    var m3: Float64

    def __init__(out self, W: Vec, beta: Vec, dlnE: Float64, z_max: Float64):
        self.w = Vec()
        self.b = Vec()
        self.m1 = 0.0
        self.m2 = 0.0
        self.m3 = 0.0
        for i in range(min(len(W), len(beta))):
            var w = W[i] * dlnE
            var b = beta[i]
            if not (w > 0.0 and b > 0.0):
                continue
            if b * z_max <= 1e-6:
                self.m1 += w * b
                self.m2 += w * b * b
                self.m3 += w * b * b * b
            else:
                self.w.append(w)
                self.b.append(b)

    def loss(self, z: Float64) -> Float64:
        var s = z * (self.m1 - z * (self.m2 - z * self.m3))
        for k in range(len(self.w)):
            s += self.w[k] * _taken(self.b[k] * z)
        return s

    def slope(self, z: Float64) -> Float64:
        var s = self.m1 - z * (2.0 * self.m2 - 3.0 * z * self.m3)
        for k in range(len(self.w)):
            var d = 1.0 + self.b[k] * z
            s += self.w[k] * self.b[k] / (d * d)
        return s

    def empty(self) -> Bool:
        return self.m1 == 0.0 and len(self.w) == 0


struct GridPartners(Movable):
    """At the partner density z, the store and the grid lose
      L(z) = dlnE sum_i partner_count(T, i, z)
    in a step, one of each per annihilation. L(0) = 0, and L(guess) is the count
    of the solver. L rises and is concave in z, as each of its terms does
    (PartnerTerms)."""

    var guess: Float64
    var c: Float64
    var below: _Shares
    var above: _Shares

    def __init__(out self, T: PartnerTerms, dlnE: Float64, z_max: Float64):
        self.guess = T.guess
        var c = 0.0
        for i in range(len(T.c)):
            c += T.c[i]
        self.c = c * dlnE
        self.below = _Shares(T.S, T.beta, dlnE, min(z_max, T.guess))
        self.above = _Shares(T.K, T.beta_up, dlnE, z_max)

    def loss(self, z: Float64) -> Float64:
        if z <= self.guess:
            return self.below.loss(z)
        return self.c + self.above.loss(z)

    def slope(self, z: Float64) -> Float64:
        if z <= self.guess:
            return self.below.slope(z)
        return self.above.slope(z)

    def empty(self) -> Bool:
        """A bin with terms has S_i > 0, so the side below is enough."""
        return self.below.empty()


@always_inline
def _taken(u: Float64) -> Float64:
    """Where u overflows, the share u / (1 + u) is 1."""
    return u / (1.0 + u) if u < 1e300 else 1.0


def _inner(
    u: Float64, g: Float64, P: GridPartners, T: Float64
) -> Tuple[Float64, Float64]:
    """The left side of z (1 + u) + g L(z) = T rises and is concave in z. So
    from the root without L, an upper bound, a Newton step falls below the root,
    and the steps from below rise to it."""
    if not (T > 0.0):
        return (0.0, 0.0)
    if not isfinite(u):
        # z = T / (1 + u) is 0, and the mutual term takes all of T.
        return (0.0, T)
    var hi = T / (1.0 + u)
    if P.empty() or g == 0.0:
        return (hi, u * hi)
    var lo = 0.0
    var z = hi
    # fl is a lower bound of the root, as L(z) <= L'(0) z (concave), halved
    # against rounding. Halvings from the start reach only 2^-200 of it in the
    # 200 steps, so a root far below takes the geometric splits (_split).
    var fl = 0.5 * (T / ((1.0 + u) + g * P.slope(0.0)))
    var floor = fl if isfinite(fl) and fl > 0.0 else 0.0
    for _ in range(200):
        var h = z * (1.0 + u) + g * P.loss(z) - T
        if h == 0.0:
            break
        if h > 0.0:
            hi = z
        else:
            lo = z
        var d = (1.0 + u) + g * P.slope(z)
        var zn = z - h / d
        if not (zn > lo and zn < hi):
            zn = _split(lo, hi, floor)
        if abs(zn - z) <= 2e-16 * zn or hi - lo <= 2e-16 * hi:
            z = zn
            break
        z = zn
    return (z, _times(u, z))


def _split(lo: Float64, hi: Float64, floor: Float64) -> Float64:
    var low = max(lo, floor)
    if low > 0.0 and hi > 4.0 * low:
        return sqrt(low) * sqrt(hi)
    return 0.5 * (lo + hi)


def _start_scaled(X: Float64, Y: Float64, c_y: Float64, r: Float64) -> Float64:
    """Where c_y X or c_x Y overflows, the quadratic of _start divided by c_y
    gives the root: x^2 + B x - C = 0 with B = 1/c_y + r Y - X and C = X / c_y
    (r = c_x / c_y). c_y must be finite and above 0."""
    var B = 1.0 / c_y + r * Y - X
    var C = X / c_y
    var rc = 2.0 * sqrt(C)
    var s = max(abs(B), rc)
    if not (s > 0.0 and isfinite(s)):
        return 0.5 * X
    var pb = B / s
    var qc = rc / s
    var w = sqrt(pb * pb + qc * qc)
    var x: Float64
    if B >= 0.0:
        x = (2.0 * (C / s)) / (pb + w)
    else:
        x = s * (0.5 * (w - pb))
    return x if x > 0.0 and x < X else 0.5 * X


def _start(X: Float64, Y: Float64, c_x: Float64, c_y: Float64) -> Float64:
    """x1 without the grid is the positive root of
      c_y x^2 + (1 + c_x Y - c_y X) x - X = 0,
    as u = x / X of m u^2 + beta u - 1 = 0 with m = c_y X. The larger of
    |beta| and 2 sqrt(m) scales the square root of beta^2 + 4 m, so that no
    square overflows. The two forms do not cancel for either sign of beta.
    Where c_y X or c_x Y overflows, the quadratic divided by c_y gives the
    root (_start_scaled). There c_x is finite too: the step passes
    l_x >= l_y, so c_x <= c_y."""
    var m = c_y * X
    var beta = 1.0 + c_x * Y - m
    if not (isfinite(m) and isfinite(beta) and m > 0.0):
        return _start_scaled(X, Y, c_y, c_x / c_y)
    var r = 2.0 * sqrt(m)
    var s = max(abs(beta), r)
    var p = beta / s
    var q = r / s
    var t = sqrt(p * p + q * q)
    var u: Float64
    if beta >= 0.0:
        u = (2.0 / s) / (p + t)
    else:
        u = (s / m) * (0.5 * (t - p))
    var x = X * u
    return x if x > 0.0 and x < X else 0.5 * X


def cold_pair_step(
    x0: Float64,
    y0: Float64,
    f_x: Float64,
    f_y: Float64,
    dt: Float64,
    l_x: Float64,
    l_y: Float64,
    k: Float64,
    T_ele: PartnerTerms,
    T_pos: PartnerTerms,
    dlnE: Float64,
) -> Tuple[Float64, Float64, Float64, Float64]:
    """The cold e+ (x) and e- (y) follow
      dx/dt = F_x - l_x x - k x y - S_x,  dy/dt = F_y - l_y y - k x y - S_y.
    The feed f = F dt spreads evenly over the step. l_x and l_y are the linear
    loss rates (the gas included in l_x), and k is the rate coefficient of
    annihilation at rest. S_x and S_y are the annihilations in flight with the
    e- and e+ of the grid. The step of the solver took them at a guess of the
    cold densities, and T_ele and T_pos are its terms for the e- and the e+
    (LossSplit.partners). A step loses L_x(x1) and L_y(y1) of them
    (GridPartners), and the grid loses the same number, bin by bin
    (GasAnnihilation.exchange).

    The step holds the product x y and the partner densities at their values at
    the end of the step. Then, with t = l dt and g = (1 - e^-t) / t,
      x1 = x0 e^-t_x + g_x (f_x - k dt x1 y1 - L_x(x1)),
      y1 = y0 e^-t_y + g_y (f_y - k dt x1 y1 - L_y(y1)).
    Each annihilation takes one e+ and one e-. So the charge of the store and
    the grid changes only by the feed and the linear losses, at any dt. Without
    the annihilations, the step is exact for a constant feed at any dt, and a
    store without feed decays as e^-t. A steady state of the equations is a
    steady state of the step.

    For a given x1, the second equation has one root y1 (_inner), which falls as
    x1 rises. The first equation then rises in x1. So a Newton iteration on x1
    finds the one solution. The mutual term of the first equation is g_x / g_y
    times that of the second, so it stays finite where k dt x1 y1 overflows.

    The mean of x over the step,
      x0 g_x + (f_x - k dt x1 y1 - L_x(x1)) (1 - g_x) / t_x,
    gives the annihilations of the cold e+ with the gas."""
    var t_x = dt * l_x
    var t_y = dt * l_y
    var g_x = _phi1(t_x)
    var g_y = _phi1(t_y)
    var X = max(_times(x0, c_exp(-t_x)) + _times(g_x, f_x), 0.0)
    var Y = max(_times(y0, c_exp(-t_y)) + _times(g_y, f_y), 0.0)
    # _times gives k dt g without the inf times 0 of an overflowing k dt and a g
    # of 0.
    var c_x = _times(k, _times(dt, g_x))
    var c_y = _times(k, _times(dt, g_y))
    var E = GridPartners(T_ele, dlnE, X)
    var P = GridPartners(T_pos, dlnE, Y)
    var x: Float64
    var y: Float64
    var mut_y: Float64
    if X == 0.0:
        x = 0.0
        y, mut_y = _inner(0.0, g_y, P, Y)
    elif Y == 0.0 or c_y == 0.0:
        y, mut_y = _inner(0.0, g_y, P, Y)
        x, _ = _inner(0.0, g_x, E, X)
    elif not isfinite(c_y):
        # k dt overflows. In the limit, x1 y1 = 0, and the mutual term takes
        # all of the smaller side, by X against (c_x / c_y) Y. The in-flight
        # share b x1 of the side that vanishes has a finite limit, which this
        # branch leaves out.
        var ratio = g_x / g_y
        if ratio * Y >= X:
            x = 0.0
            y, _ = _inner(0.0, g_y, P, Y - X / ratio)
            mut_y = X / ratio
        else:
            y = 0.0
            x, _ = _inner(0.0, g_x, E, X - ratio * Y)
            mut_y = Y
    else:
        var r = g_x / g_y
        var lo = 0.0
        var hi = X
        x = _start(X, Y, c_x, c_y)
        # fl is a lower bound of the root, as in _inner.
        var fl = 0.5 * (X / ((1.0 + _times(c_x, Y)) + g_x * E.slope(0.0)))
        var floor = fl if isfinite(fl) and fl > 0.0 else 0.0
        y = 0.0
        mut_y = 0.0
        for _ in range(200):
            y, mut_y = _inner(_times(c_y, x), g_y, P, Y)
            var G = x + r * mut_y + g_x * E.loss(x) - X
            if G == 0.0:
                break
            if G > 0.0:
                hi = x
            else:
                lo = x
            var lp = g_y * P.slope(y)
            var dm = _times(c_y, y) * (1.0 + lp) / (1.0 + _times(c_y, x) + lp)
            var d = 1.0 + r * dm + g_x * E.slope(x)
            var xn = x - G / d
            if not (xn > lo and xn < hi):
                xn = _split(lo, hi, floor)
            if abs(xn - x) <= 2e-16 * xn or hi - lo <= 2e-16 * hi:
                x = xn
                y, mut_y = _inner(_times(c_y, x), g_y, P, Y)
                break
            x = xn
    var s = mut_y / g_y if g_y > 0.0 else 0.0
    var xbar = _times(x0, g_x) + (f_x - s - E.loss(x)) * _phi2(t_x)
    return (x, y, max(xbar, 0.0), s)
