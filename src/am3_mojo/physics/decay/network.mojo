"""The charm decays (charm.mojo) and the particles that decay at once
(short_lived.mojo) share this decay network. The file holds no process of its
own, so it has no switch."""

from std.math import floor, sqrt
from am3_mojo.model.decay_particles import (
    CP_EM,
    CP_EP,
    CP_GAM,
    CP_KL,
    CP_KM,
    CP_KP,
    CP_KS,
    CP_MUML,
    CP_MUPL,
    CP_N,
    CP_NUE,
    CP_NUEB,
    CP_NUM,
    CP_NUMB,
    CP_NUT,
    CP_NUTB,
    CP_P,
    CP_PI0,
    CP_PIM,
    CP_PIP,
    N_CPROD,
    N_X,
    N_XFIN,
    X_CHARM,
    X_EP,
    X_K0,
    X_MUM,
    X_MUP,
    X_TAUP,
    x_mass,
)
from am3_mojo.physics.decay.common import (
    N_DALITZ,
    _bin_node,
    _bins_to_table,
    _dalitz_line,
    _emax,
    _sin2_angles,
    _sin2_node,
    l3_density,
)
from am3_mojo.physics.decay.lambda_c_semileptonic import (
    BL3FormFactors,
    bl3_density,
)
from am3_mojo.utils.buffers import FPtr, Vec, nonzero_range, pd, zeros
from am3_mojo.utils.constants import MASS_TAU
from am3_mojo.utils.libm import c_log
from am3_mojo.utils.specfun import gauss_legendre

comptime XK_TWO = 0
comptime XK_PS = 1
comptime XK_PL3 = 2
comptime XK_VL3 = 3
comptime XK_BL3 = 4
comptime XK_MICHEL = 5


struct XMode(Copyable, Movable):
    var kind: Int
    var br: Float64
    var prod: List[Int]
    var P0: Float64
    var a0: Float64
    var mp: Float64
    var alpha: Float64
    var m0: Float64
    var rV: Float64
    var r2: Float64
    var mV: Float64
    var mA: Float64
    var bl: Int

    def __init__(out self, kind: Int, br: Float64, var prod: List[Int]):
        self.kind = kind
        self.br = br
        self.prod = prod^
        self.P0 = 0.0
        self.a0 = 0.0
        self.mp = 0.0
        self.alpha = 0.0
        self.m0 = 0.0
        self.rV = 0.0
        self.r2 = 0.0
        self.mV = 0.0
        self.mA = 0.0
        self.bl = 0


def x_two(
    br: Float64, a: Int, b: Int, P0: Float64 = 0.0, a0: Float64 = 0.0
) -> XMode:
    var m = XMode(XK_TWO, br, [a, b])
    m.P0 = P0
    m.a0 = a0
    return m^


def x_ps(br: Float64, var prod: List[Int]) -> XMode:
    if len(prod) == 2:
        return x_two(br, prod[0], prod[1])
    return XMode(XK_PS, br, prod^)


def x_pl3(
    br: Float64,
    h: Int,
    l: Int,
    nu: Int,
    mp: Float64,
    alpha: Float64,
    m0: Float64,
) -> XMode:
    var m = XMode(XK_PL3, br, [h, l, nu])
    m.mp = mp
    m.alpha = alpha
    m.m0 = m0
    return m^


def x_vl3(
    br: Float64,
    v: Int,
    l: Int,
    nu: Int,
    rV: Float64,
    r2: Float64,
    mV: Float64,
    mA: Float64,
    m0: Float64,
) -> XMode:
    var m = XMode(XK_VL3, br, [v, l, nu])
    m.rV = rV
    m.r2 = r2
    m.mV = mV
    m.mA = mA
    m.m0 = m0
    return m^


def x_bl3(br: Float64, b: Int, l: Int, nu: Int, bl: Int) -> XMode:
    var m = XMode(XK_BL3, br, [b, l, nu])
    m.bl = bl
    return m^


def x_michel(br: Float64, l: Int, nul: Int, nut: Int) -> XMode:
    return XMode(XK_MICHEL, br, [l, nul, nut])


comptime V4 = SIMD[DType.float64, 4]


@inline(.always)
def _mdot(a: V4, b: V4) -> Float64:
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


@inline(.always)
def _det3(
    a0: Float64,
    a1: Float64,
    a2: Float64,
    b0: Float64,
    b1: Float64,
    b2: Float64,
    c0: Float64,
    c1: Float64,
    c2: Float64,
) -> Float64:
    return (
        a0 * (b1 * c2 - b2 * c1)
        - a1 * (b0 * c2 - b2 * c0)
        + a2 * (b0 * c1 - b1 * c0)
    )


def _eps_low(a: V4, b: V4, c: V4) -> V4:
    """The sign convention is eps_{0123} = +1."""
    return V4(
        _det3(a[1], a[2], a[3], b[1], b[2], b[3], c[1], c[2], c[3]),
        -_det3(a[0], a[2], a[3], b[0], b[2], b[3], c[0], c[2], c[3]),
        _det3(a[0], a[1], a[3], b[0], b[1], b[3], c[0], c[1], c[3]),
        -_det3(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]),
    )


@inline(.always)
def _raise(e: V4) -> V4:
    return V4(e[0], -e[1], -e[2], -e[3])


@inline(.always)
def _eps4(a: V4, b: V4, c: V4, d: V4) -> Float64:
    var e = _eps_low(b, c, d)
    return a[0] * e[0] + a[1] * e[1] + a[2] * e[2] + a[3] * e[3]


def vl3_density(
    md: XMode,
    M: Float64,
    mV: Float64,
    ml: Float64,
    EV: Float64,
    El: Float64,
    pol: Bool,
) -> Float64:
    """With pol, the V-A lepton tensor takes P = m_l s instead of P = p_l. This
    follows the rule |M|^2(s) = 1/2 |M|^2(p_l -> p_l + m_l s) for a massless
    neutrino."""
    var Enu = M - EV - El
    var pV = sqrt(max(EV * EV - mV * mV, 0.0))
    var pl = sqrt(max(El * El - ml * ml, 0.0))
    if pV <= 0.0 or pl <= 0.0 or Enu <= 0.0:
        return 0.0
    var c = (Enu * Enu - pV * pV - pl * pl) / (2.0 * pV * pl)
    c = min(1.0, max(-1.0, c))
    var s = sqrt(max(1.0 - c * c, 0.0))
    var p = V4(M, 0.0, 0.0, 0.0)
    var k = V4(EV, 0.0, 0.0, pV)
    var l = V4(El, pl * s, 0.0, pl * c)
    var nu = p - k - l
    var q = p - k
    var t = _mdot(q, q)
    var P: V4
    if pol:
        P = V4(pl, El * s, 0.0, El * c)
    else:
        P = l
    var Vt = md.rV / (1.0 - t / (md.mV * md.mV))
    var A1 = 1.0 / (1.0 - t / (md.mA * md.mA))
    var A2 = md.r2 / (1.0 - t / (md.mA * md.mA))
    var A00 = ((M + mV) - (M - mV) * md.r2) / (2.0 * mV)
    var A0 = A00 / (1.0 - t / (md.m0 * md.m0))
    var A3 = ((M + mV) * A1 - (M - mV) * A2) / (2.0 * mV)
    var cv = 2.0 * Vt / (M + mV)
    var pk = p + k
    var res = 0.0
    for pi in range(3):
        var e: V4
        if pi == 0:
            e = V4(0.0, 1.0, 0.0, 0.0)
        elif pi == 1:
            e = V4(0.0, 0.0, 1.0, 0.0)
        else:
            e = V4(pV / mV, 0.0, 0.0, EV / mV)
        var Jr = cv * _raise(_eps_low(e, p, k))
        var eq = _mdot(e, q)
        var Ji = -(
            (M + mV) * A1 * e
            - (A2 / (M + mV) * eq) * pk
            - (2.0 * mV / t * (A3 - A0) * eq) * q
        )
        res += 8.0 * (
            2.0 * (_mdot(nu, Jr) * _mdot(P, Jr) + _mdot(nu, Ji) * _mdot(P, Ji))
            - _mdot(nu, P) * (_mdot(Jr, Jr) + _mdot(Ji, Ji))
        ) + 16.0 * _eps4(Jr, Ji, nu, P)
    return res


def pl3_density(
    md: XMode,
    M: Float64,
    mh: Float64,
    ml: Float64,
    Eh: Float64,
    El: Float64,
    pol: Bool,
) -> Float64:
    var t = M * M + mh * mh - 2.0 * M * Eh
    var Fp = 1.0 / (
        (1.0 - t / (md.mp * md.mp)) * (1.0 - md.alpha * t / (md.mp * md.mp))
    )
    var F0 = 1.0 / (1.0 - t / (md.m0 * md.m0))
    var Fm = (F0 - Fp) * (M * M - mh * mh) / t
    return l3_density(M, mh, ml, Eh, El, Fp, Fm, pol)


def _dalitz_density(
    md: XMode, M: Float64, E0: Float64, E1: Float64, pol: Bool
) -> Float64:
    var mh = x_mass(md.prod[0])
    var ml = x_mass(md.prod[1])
    if md.kind == XK_PL3:
        return pl3_density(md, M, mh, ml, E0, E1, pol)
    if md.kind == XK_VL3:
        return vl3_density(md, M, mh, ml, E0, E1, pol)
    var ff = (
        BL3FormFactors.lambdac_lambda() if md.bl
        == 0 else BL3FormFactors.lambdac_neutron()
    )
    return bl3_density(M, mh, ml, E0, E1, pol, ff)


def _two_body(m: Float64, a: Float64, b: Float64) -> Float64:
    var m2 = m * m
    var lam = (m2 - (a + b) * (a + b)) * (m2 - (a - b) * (a - b))
    return sqrt(max(lam, 0.0)) / m2


def _phase_space(m: Float64, masses: FPtr, n: Int, gl: XRules) -> Float64:
    """The recursion reads the masses in place, because it makes about
    N_PSG^(n - 2) calls. A list per call takes more than half the time of
    charm_decay_tables."""
    if n == 1:
        return 1.0
    if n == 2:
        return _two_body(m, masses[unsafe_offset=0], masses[unsafe_offset=1])
    var lo = 0.0
    for j in range(1, n):
        lo += masses[unsafe_offset=j]
    var hi = m - masses[unsafe_offset=0]
    if hi <= lo:
        return 0.0
    var s = 0.0
    for k in range(N_PSG):
        var mr: Float64
        var w: Float64
        mr, w = gl.ps_node(k, lo, hi)
        s += (
            w
            * 2.0
            * mr
            * _two_body(m, masses[unsafe_offset=0], mr)
            * _phase_space(mr, masses.unsafe_offset(1), n - 1, gl)
        )
    return s


comptime N_CREST = 128
comptime N_PSG = 16
comptime N_BOX = 16
comptime N_MICHEL = 32


struct XRules(Copyable, Movable):
    var xi: Vec
    var wi: Vec
    var xo: Vec
    var wo: Vec
    var xp: Vec
    var wp: Vec
    var xb: Vec
    var wb: Vec
    var xm: Vec
    var wm: Vec
    var so: Vec
    var co: Vec
    var sp: Vec
    var cp: Vec

    def __init__(out self):
        self.xi = Vec()
        self.wi = Vec()
        self.xo = Vec()
        self.wo = Vec()
        self.xp = Vec()
        self.wp = Vec()
        self.xb = Vec()
        self.wb = Vec()
        self.xm = Vec()
        self.wm = Vec()
        self.so = Vec()
        self.co = Vec()
        self.sp = Vec()
        self.cp = Vec()
        gauss_legendre(N_DALITZ, self.xi, self.wi)
        gauss_legendre(N_CREST, self.xo, self.wo)
        gauss_legendre(N_PSG, self.xp, self.wp)
        gauss_legendre(N_BOX, self.xb, self.wb)
        gauss_legendre(N_MICHEL, self.xm, self.wm)
        _sin2_angles(self.xo, self.so, self.co)
        _sin2_angles(self.xp, self.sp, self.cp)

    def rest_node(
        self, n: Int, lo: Float64, hi: Float64
    ) -> Tuple[Float64, Float64]:
        return _sin2_node(self.so[n], self.co[n], self.wo[n], lo, hi)

    def ps_node(
        self, n: Int, lo: Float64, hi: Float64
    ) -> Tuple[Float64, Float64]:
        return _sin2_node(self.sp[n], self.cp[n], self.wp[n], lo, hi)


struct XNodes(Movable):
    var E: Vec
    var w: Vec
    var G: Vec
    var a: Vec

    def __init__(out self):
        self.E = Vec()
        self.w = Vec()
        self.G = Vec()
        self.a = Vec()

    def add(mut self, E: Float64, w: Float64, G: Float64, a: Float64):
        self.E.append(E)
        self.w.append(w)
        self.G.append(G)
        self.a.append(a)


def _three_body_line(
    md: XMode, M: Float64, i: Int, E: Float64, pol: Bool, gl: XRules
) -> Float64:
    var j = 1 if i == 0 else 0
    var k = 1 if i == 2 else 2
    var mi = x_mass(md.prod[i])
    var mj = x_mass(md.prod[j])
    var mk = x_mass(md.prod[k])
    var lo: Float64
    var hi: Float64
    lo, hi = _dalitz_line(M, mi, mj, mk, E)
    var s = 0.0
    var Es: Array[Float64, 3] = [0.0, 0.0, 0.0]
    for n in range(N_DALITZ):
        var Ej = 0.5 * (hi - lo) * gl.xi[n] + 0.5 * (hi + lo)
        Es[i] = E
        Es[j] = Ej
        Es[k] = M - E - Ej
        s += (
            _dalitz_density(md, M, Es[0], Es[1], pol)
            * 0.5
            * (hi - lo)
            * gl.wi[n]
        )
    return s


def michel_nodes(M: Float64, i: Int, gl: XRules) -> XNodes:
    """The products are massless. _emit_tau boosts them with p = E, which keeps
    energy and momentum. A muon below its mass then goes to the bin of its
    energy."""
    var r = XNodes()
    for n in range(N_MICHEL):
        var x = 0.5 * (gl.xm[n] + 1.0)
        var dx = 0.5 * gl.wm[n]
        var w: Float64
        var a: Float64
        if i == 1:
            w = 12.0 * x * x * (1.0 - x) * dx
            a = -1.0
        else:
            w = 2.0 * x * x * (3.0 - 2.0 * x) * dx
            a = (2.0 * x - 1.0) / (3.0 - 2.0 * x)
        var G = w if i == 0 else 0.0
        r.add(0.5 * x * M, w, G, a)
    return r^


def _nodes(md: XMode, M: Float64, i: Int, gl: XRules) -> XNodes:
    var r = XNodes()
    var n = len(md.prod)
    var mi = x_mass(md.prod[i])
    if md.kind == XK_TWO:
        var mo = x_mass(md.prod[1 - i])
        var E = _emax(M, mi, mo)
        var P0 = md.P0 if i == 0 else 0.0
        var a = md.a0 if i == 0 else -md.a0
        r.add(E, 1.0, P0, a)
        return r^
    if md.kind == XK_MICHEL:
        return michel_nodes(M, i, gl)
    var others = 0.0
    var rest = List[Float64]()
    for j in range(n):
        if j != i:
            others += x_mass(md.prod[j])
            rest.append(x_mass(md.prod[j]))
    var Emax = _emax(M, mi, others)
    var total = 0.0
    for k in range(N_CREST):
        var E: Float64
        var w: Float64
        E, w = gl.rest_node(k, mi, Emax)
        var g: Float64
        var G = 0.0
        if md.kind == XK_PS:
            var p = sqrt(max(E * E - mi * mi, 0.0))
            var mrec = sqrt(max(M * M + mi * mi - 2.0 * M * E, 0.0))
            g = p * _phase_space(mrec, pd(rest), len(rest), gl)
            # V-A with a massless neutrino makes the l+ right-handed in
            # chirality. Its helicity is then +1 with the probability
            # (1 + p / E) / 2. (The matrix elements of the three-body modes
            # give 0.4-0.6 % less on average.)
            if md.P0 != 0.0 and (md.prod[i] == X_EP or md.prod[i] == X_MUP):
                G = md.P0 * g * p / E
        else:
            g = _three_body_line(md, M, i, E, False, gl)
            if i == 1:
                G = _three_body_line(md, M, i, E, True, gl)
        total += g * w
        r.add(E, g * w, G * w, 0.0)
    for k in range(len(r.w)):
        r.w[k] /= total
        r.G[k] /= total
    return r^


struct XAcc(Movable):
    var K: Int
    var N: Vec
    var En: Vec

    def __init__(out self, K: Int):
        self.K = K
        self.N = zeros((N_CPROD + N_X) * K)
        self.En = zeros((N_CPROD + N_X) * K)

    def slot_nonzero(self, slot: Int) -> Bool:
        return (
            nonzero_range(pd(self.N).unsafe_offset(slot * self.K), self.K)[1]
            > 0
        )


@inline(.always)
def _x_to_cp(x: Int) -> Int:
    var cp: Array[Int, N_XFIN] = [
        CP_PIP,
        CP_PIM,
        CP_PI0,
        -1,
        -1,
        CP_KP,
        CP_KM,
        -1,
        CP_P,
        CP_N,
        CP_EP,
        CP_EM,
        CP_NUE,
        CP_NUEB,
        CP_NUM,
        CP_NUMB,
        CP_NUT,
        CP_NUTB,
        CP_GAM,
    ]
    return cp[x]


def _bin_any(
    M: Float64,
    m: Float64,
    E: Float64,
    wg: Float64,
    wG: Float64,
    xc: Vec,
    dlnE: Float64,
    mut acc: XAcc,
    slot: Int,
):
    var N = pd(acc.N).unsafe_offset(slot * acc.K)
    var En = pd(acc.En).unsafe_offset(slot * acc.K)
    var p = sqrt(max(E * E - m * m, 0.0))
    if p > 1e-12 * E:
        _bin_node(M, m, E, wg, wG, xc, dlnE, N, En)
        return
    var x = E / M
    var q = Int(floor(-c_log(x) / dlnE))
    if q >= 0 and q < acc.K:
        N[unsafe_offset=q] += wg
        En[unsafe_offset=q] += wg * x


def _emit(
    mut acc: XAcc,
    x: Int,
    M: Float64,
    E: Float64,
    w: Float64,
    G: Float64,
    xc: Vec,
    dlnE: Float64,
):
    var m = x_mass(x)
    if x == X_MUP or x == X_MUM:
        var l = CP_MUPL if x == X_MUP else CP_MUML
        _bin_any(M, m, E, 0.5 * w, -0.5 * G, xc, dlnE, acc, l)
        _bin_any(M, m, E, 0.5 * w, 0.5 * G, xc, dlnE, acc, l + 1)
    elif x == X_K0:
        _bin_any(M, m, E, 0.5 * w, 0.0, xc, dlnE, acc, CP_KS)
        _bin_any(M, m, E, 0.5 * w, 0.0, xc, dlnE, acc, CP_KL)
    elif x < N_XFIN:
        _bin_any(M, m, E, w, 0.0, xc, dlnE, acc, _x_to_cp(x))
    else:
        _bin_any(M, m, E, w, 0.0, xc, dlnE, acc, N_CPROD + x)


def _emit_tau(
    mut acc: XAcc,
    M: Float64,
    Etau: Float64,
    Ptau: Float64,
    wtau: Float64,
    tau_modes: List[XMode],
    xc: Vec,
    dlnE: Float64,
    gl: XRules,
):
    var mt = MASS_TAU
    var g = Etau / mt
    var b = sqrt(max(1.0 - 1.0 / (g * g), 0.0))
    for t in range(len(tau_modes)):
        ref md = tau_modes[t]
        for j in range(len(md.prod)):
            var nd = _nodes(md, mt, j, gl)
            var m = x_mass(md.prod[j])
            for k in range(len(nd.E)):
                var Ep = nd.E[k]
                var pp = Ep if md.kind == XK_MICHEL else sqrt(
                    max(Ep * Ep - m * m, 0.0)
                )
                var w0 = wtau * md.br * nd.w[k]
                var gfrac = nd.G[k] / nd.w[k] if nd.w[k] != 0.0 else 0.0
                for n in range(N_BOX):
                    var c = gl.xb[n]
                    var w = w0 * 0.5 * gl.wb[n] * (1.0 + nd.a[k] * Ptau * c)
                    var ED = g * (Ep + b * pp * c)
                    _emit(acc, md.prod[j], M, ED, w, gfrac * w, xc, dlnE)


def _conv(A: Vec, B: Vec, dlnE: Float64) -> Vec:
    """On the grid x_k = e^(-k dlnE), the number and the energy multiply
    exactly."""
    var n = len(A)
    var C = zeros(n)
    var a_lo: Int
    var a_hi: Int
    a_lo, a_hi = nonzero_range(pd(A), n)
    for j in range(a_lo, a_hi):
        var a = A[j] * dlnE
        if a == 0.0:
            continue
        for l in range(n - j):
            C[j + l] += a * B[l]
    return C^


def _is_zero(v: Vec) -> Bool:
    return nonzero_range(pd(v), len(v))[1] == 0


def _resolve(
    M: Float64,
    modes: List[XMode],
    tau_modes: List[XMode],
    F: List[List[Vec]],
    xc: Vec,
    dlnE: Float64,
    K: Int,
    gl: XRules,
    charm: Bool = False,
) -> List[Vec]:
    """Without charm, the modes must have no charm hadron."""
    var acc = XAcc(K)
    for d in range(len(modes)):
        ref md = modes[d]
        var nd = XNodes()
        for i in range(len(md.prod)):
            var x = md.prod[i]
            # A phase-space product equal to the product before it has the
            # same nodes, to the bit. Without either of the two, the other
            # masses form the same list in the same order. The nodes of the
            # other kinds depend on the place of the product.
            if i == 0 or md.kind != XK_PS or x != md.prod[i - 1]:
                nd = _nodes(md, M, i, gl)
            for k in range(len(nd.E)):
                var w = md.br * nd.w[k]
                if x == X_TAUP:
                    _emit_tau(
                        acc,
                        M,
                        nd.E[k],
                        nd.G[k] / nd.w[k],
                        w,
                        tau_modes,
                        xc,
                        dlnE,
                        gl,
                    )
                else:
                    _emit(acc, x, M, nd.E[k], w, md.br * nd.G[k], xc, dlnE)
    var T = List[Vec]()
    for p in range(N_CPROD):
        T.append(_bins_to_table(acc.N, acc.En, p * K, xc, dlnE))
    for x in range(N_XFIN + 1, X_CHARM):
        var slot = N_CPROD + x
        if not acc.slot_nonzero(slot):
            continue
        var TR = _bins_to_table(acc.N, acc.En, slot * K, xc, dlnE)
        for p in range(N_CPROD):
            if _is_zero(F[x][p]):
                continue
            var C = _conv(TR, F[x][p], dlnE)
            for k in range(K + 1):
                T[p][k] += C[k]
    if charm:
        for x in range(X_CHARM, N_X):
            T.append(_bins_to_table(acc.N, acc.En, (N_CPROD + x) * K, xc, dlnE))
    return T^
