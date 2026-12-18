from std.builtin.globals import global_constant
from std.math import floor, sqrt
from std.utils.numerics import nan
from am3_mojo.utils.buffers import FPtr, Vec, zeros
from am3_mojo.utils.constants import LN10, PI
from am3_mojo.utils.libm import (
    c_cbrt,
    c_cos,
    c_cosh,
    c_exp,
    c_expm1,
    c_log,
    c_log1p,
    c_pow,
    c_sin,
    c_sinh,
)

comptime GSL_DBL_EPSILON: Float64 = 2.2204460492503131e-16
comptime GSL_SQRT_DBL_MAX: Float64 = 1.3407807929942596e154
comptime GSL_SQRT_DBL_MIN: Float64 = 1.4916681462400413e-154
comptime GSL_LOG_DBL_MAX: Float64 = 7.0978271289338397e02
comptime GSL_LOG_DBL_MIN: Float64 = -7.0839641853226408e02

# ------------------------------------------------------------------------------
# GSL: Chebyshev series for the Temme gamma functions (specfunc/bessel_temme.c)
# ------------------------------------------------------------------------------
comptime _G1: Array[Float64, 14] = [
    -1.14516408366268311786898152867,
    0.00636085311347084238122955495,
    0.00186245193007206848934643657,
    0.000152833085873453507081227824,
    0.000017017464011802038795324732,
    -6.4597502923347254354668326451e-07,
    -5.1819848432519380894104312968e-08,
    4.5189092894858183051123180797e-10,
    3.2433227371020873043666259180e-11,
    6.8309434024947522875432400828e-13,
    2.8353502755172101513119628130e-14,
    -7.9883905769323592875638087541e-16,
    -3.3726677300771949833341213457e-17,
    -3.6586334809210520744054437104e-20,
]


@inline(.always)
def _g1_coef(j: Int) -> Float64:
    return global_constant[_G1]()[j]


comptime _G2: Array[Float64, 15] = [
    1.882645524949671835019616975350,
    -0.077490658396167518329547945212,
    -0.018256714847324929419579340950,
    0.0006338030209074895795923971731,
    0.0000762290543508729021194461175,
    -9.5501647561720443519853993526e-07,
    -8.8927268107886351912431512955e-08,
    -1.9521334772319613740511880132e-09,
    -9.4003052735885162111769579771e-11,
    4.6875133849532393179290879101e-12,
    2.2658535746925759582447545145e-13,
    -1.1725509698488015111878735251e-15,
    -7.0441338200245222530843155877e-17,
    -2.4377878310107693650659740228e-18,
    -7.5225243218253901727164675011e-20,
]


@inline(.always)
def _g2_coef(j: Int) -> Float64:
    return global_constant[_G2]()[j]


def _cheb_eval_g1(x: Float64) -> Float64:
    # cheb_series g1_cs = {g1_dat, 13, -1, 1, 7}
    var d = 0.0
    var dd = 0.0
    var y = (2.0 * x - (-1.0) - 1.0) / (1.0 - (-1.0))
    var y2 = 2.0 * y
    var j = 13
    while j >= 1:
        var temp = d
        d = y2 * d - dd + _g1_coef(j)
        dd = temp
        j -= 1
    d = y * d - dd + 0.5 * _g1_coef(0)
    return d


def _cheb_eval_g2(x: Float64) -> Float64:
    # cheb_series g2_cs = {g2_dat, 14, -1, 1, 8}
    var d = 0.0
    var dd = 0.0
    var y = (2.0 * x - (-1.0) - 1.0) / (1.0 - (-1.0))
    var y2 = 2.0 * y
    var j = 14
    while j >= 1:
        var temp = d
        d = y2 * d - dd + _g2_coef(j)
        dd = temp
        j -= 1
    d = y * d - dd + 0.5 * _g2_coef(0)
    return d


def _bessel_K_scaled_temme(nu: Float64, x: Float64) -> Tuple[Float64, Float64]:
    """The function follows gsl_sf_bessel_K_scaled_temme of GSL."""
    comptime max_iter = 15000
    var half_x = 0.5 * x
    var ln_half_x = c_log(half_x)
    var half_x_nu = c_exp(nu * ln_half_x)
    var pi_nu = PI * nu
    var sigma = -nu * ln_half_x
    var sinrat = 1.0 if abs(pi_nu) < GSL_DBL_EPSILON else pi_nu / c_sin(pi_nu)
    var sinhrat = 1.0 if abs(sigma) < GSL_DBL_EPSILON else c_sinh(sigma) / sigma
    var ex = c_exp(x)

    # gsl_sf_temme_gamma
    var anu = abs(nu)
    var xx = 4.0 * anu - 1.0
    var g1 = _cheb_eval_g1(xx)
    var g2 = _cheb_eval_g2(xx)
    var g_1mnu = 1.0 / (g2 + nu * g1)
    var g_1pnu = 1.0 / (g2 - nu * g1)

    var fk = sinrat * (c_cosh(sigma) * g1 - sinhrat * ln_half_x * g2)
    var pk = 0.5 / half_x_nu * g_1pnu
    var qk = 0.5 * half_x_nu * g_1mnu
    var hk = pk
    var ck = 1.0
    var sum0 = fk
    var sum1 = hk
    var k = 0
    while k < max_iter:
        k += 1
        var kf = Float64(k)
        fk = (kf * fk + pk + qk) / (kf * kf - nu * nu)
        ck *= half_x * half_x / kf
        pk /= kf - nu
        qk /= kf + nu
        hk = -kf * fk + pk
        var del0 = ck * fk
        var del1 = ck * hk
        sum0 += del0
        sum1 += del1
        if abs(del0) < 0.5 * abs(sum0) * GSL_DBL_EPSILON:
            break
    var K_nu = sum0 * ex
    var K_nup1 = sum1 * 2.0 / x * ex
    return (K_nu, K_nup1)


def _bessel_K_scaled_steed_temme_CF2(
    nu: Float64, x: Float64
) -> Tuple[Float64, Float64]:
    """The function follows gsl_sf_bessel_K_scaled_steed_temme_CF2 of GSL
    (x >= 2)."""
    comptime maxiter = 10000
    var bi = 2.0 * (1.0 + x)
    var di = 1.0 / bi
    var delhi = di
    var hi = di
    var qi = 0.0
    var qip1 = 1.0
    var ai = -(0.25 - nu * nu)
    var a1 = ai
    var ci = -ai
    var Qi = -ai
    var s = 1.0 + Qi * delhi
    var i = 2
    while i <= maxiter:
        var fi = Float64(i)
        ai -= 2.0 * Float64(i - 1)
        ci = -ai * ci / fi
        var tmp = (qi - bi * qip1) / ai
        qi = qip1
        qip1 = tmp
        Qi += ci * qip1
        bi += 2.0
        di = 1.0 / (bi + ai * di)
        delhi = (bi * di - 1.0) * delhi
        hi += delhi
        var dels = Qi * delhi
        s += dels
        if abs(dels / s) < GSL_DBL_EPSILON:
            break
        i += 1
    hi *= -a1
    var K_nu = sqrt(PI / (2.0 * x)) / s
    var K_nup1 = K_nu * (nu + x + 0.5 - hi) / x
    return (K_nu, K_nup1)


def _exp_mult(x: Float64, y: Float64) -> Float64:
    """The function follows gsl_sf_exp_mult_err_e of GSL, for the value only."""
    var ay = abs(y)
    if y == 0.0:
        return 0.0
    elif (x < 0.5 * GSL_LOG_DBL_MAX and x > 0.5 * GSL_LOG_DBL_MIN) and (
        ay < 0.8 * GSL_SQRT_DBL_MAX and ay > 1.2 * GSL_SQRT_DBL_MIN
    ):
        var ex = c_exp(x)
        return y * ex
    else:
        var ly = c_log(ay)
        var lnr = x + ly
        if lnr > GSL_LOG_DBL_MAX - 0.01:
            return Float64.max  # GSL signals an overflow error here
        elif lnr < GSL_LOG_DBL_MIN + 0.01:
            return 0.0  # GSL signals an underflow error here
        else:
            var sy = 1.0 if y >= 0.0 else -1.0
            var M = floor(x)
            var N = floor(ly)
            var a = x - M
            var b = ly - N
            var eMN = c_exp(M + N)
            var eab = c_exp(a + b)
            return sy * eMN * eab


def gsl_bessel_Knu(nu: Float64, x: Float64) -> Float64:
    """The function follows gsl_sf_bessel_Knu(nu, x) for x > 0, nu >= 0."""
    if x <= 0.0 or nu < 0.0:
        # GSL signals a domain error and returns NaN. AM3 never gets here.
        return Float64.max
    var N = Int(nu + 0.5)
    var mu = nu - Float64(N)
    var K_mu: Float64
    var K_mup1: Float64
    if x < 2.0:
        K_mu, K_mup1 = _bessel_K_scaled_temme(mu, x)
    else:
        K_mu, K_mup1 = _bessel_K_scaled_steed_temme_CF2(mu, x)
    var K_nu = K_mu
    var K_nup1 = K_mup1
    var e10 = 0
    for n in range(N):
        var K_num1 = K_nu
        K_nu = K_nup1
        if abs(K_nu) > GSL_SQRT_DBL_MAX:
            var p = floor(c_log(abs(K_nu)) / LN10)
            var factor = c_pow(10.0, p)
            K_num1 /= factor
            K_nu /= factor
            e10 += Int(p)
        K_nup1 = 2.0 * (mu + Float64(n) + 1.0) / x * K_nu + K_num1
    var val = K_nu
    # gsl_sf_result_smash_e
    if e10 != 0:
        var av = abs(val)
        if (
            GSL_SQRT_DBL_MIN < av
            and av < GSL_SQRT_DBL_MAX
            and 0.49 * GSL_LOG_DBL_MIN < Float64(e10)
            and Float64(e10) < 0.49 * GSL_LOG_DBL_MAX
        ):
            val = val * c_exp(Float64(e10) * LN10)
        else:
            val = _exp_mult(Float64(e10) * LN10, val)
    return _exp_mult(-x, val)


@inline(.always)
def beta(g: Float64, REG: Float64) -> Float64:
    if g < 10.0:
        return sqrt(1.0 - (1.0 / (g * g)) + REG)
    # AM3 took 1 - 1/(2 g^2) - 1/(8 g^4), which is 6e-8 too large at g = 10
    # (AM3 bug).
    return sqrt((g - 1.0) * (g + 1.0)) / g


@inline(.always)
def signf(a: Int) -> Int:
    if a % 2 == 0:
        return 1
    else:
        return -1


# The tables hold the values as libm gives them (macOS's, through Python's
# math). The quantum-synchrotron e+- kernel calls int_bk53m at every pitch
# angle of every entry. The tables save two of its three libm calls per node.
comptime _K53_SINH: Array[Float64, 100] = [
    0.0,
    0.12532577524111546,
    0.2526123168081683,
    0.38385106791361456,
    0.5210953054937474,
    0.6664922644566161,
    0.82231673193583,
    0.9910066371442947,
    1.1752011936438014,
    1.3777821907798407,
    1.6019190803008256,
    1.8511185635579153,
    2.1292794550948173,
    2.4407536809879433,
    2.7904143662776426,
    3.183732076742592,
    3.6268604078470186,
    4.1267322599302725,
    4.691168305898331,
    5.328999348432846,
    6.0502044810397875,
    6.866067214516422,
    7.789352011490732,
    8.834503990978932,
    10.017874927409903,
    11.35797907995166,
    12.87578285468067,
    14.595032831461637,
    16.542627287634996,
    18.74903703113232,
    21.248782127103386,
    24.08097197661256,
    27.289917197127753,
    30.92582287788986,
    35.04557405638943,
    39.71362570500945,
    45.003011151991785,
    50.99648471383193,
    57.78781641599227,
    65.48325905829986,
    74.20321057778875,
    84.08409771724449,
    95.2805104701154,
    107.9676206959403,
    122.34392274639096,
    138.63433897999897,
    157.09373875244884,
    178.0109259382923,
    201.71315737027922,
    228.57126288889538,
    259.0054471071029,
    293.49186366095654,
    332.57006480258445,
    376.8514428870651,
    427.0287958232654,
    483.887166143519,
    548.3161232732465,
    621.3236811609928,
    704.0520690151534,
    797.7956018861753,
    904.0209306858466,
    1024.389988462427,
    1160.7859919342582,
    1315.342905085089,
    1490.4788257895502,
    1688.9338178144023,
    1913.8127800906746,
    2168.634023961701,
    2457.3843184153825,
    2784.581264502899,
    3155.3439748138494,
    3575.473163813333,
    4051.54190208279,
    4590.99845434697,
    5202.282810224536,
    5894.958730867342,
    6679.863377405021,
    7569.276862185109,
    8577.11437549816,
    9719.143893678804,
    11013.232874703393,
    12479.627800924649,
    14141.27094248874,
    16024.159297311182,
    18157.751323355093,
    20575.42782668297,
    23315.01421603946,
    26419.372294823843,
    29937.07084924806,
    33923.14552427057,
    38439.95987583523,
    43558.181070883715,
    49357.8855003152,
    55929.81160260127,
    63376.77949892705,
    71815.29965055527,
    81377.39570642986,
    92212.670060118,
    104490.64443246392,
    118403.41209920197,
]
comptime _K53_COSH: Array[Float64, 100] = [
    1.0,
    1.0880687132943285,
    1.3677870496999516,
    1.8884238771610158,
    2.7416828266537956,
    4.077854733755691,
    6.132289479663686,
    9.266849913616342,
    14.033649443936696,
    21.272299872959398,
    32.257798459227395,
    48.92510265351926,
    74.20994852478785,
    112.56594375648933,
    170.7490146429824,
    259.00737756123914,
    392.88663343060944,
    595.9679298535285,
    904.0214837702167,
    1371.307055419051,
    2080.1311228722666,
    3155.3441332751745,
    4786.3313393147955,
    7260.370630261958,
    11013.232920103323,
    16705.937714913194,
    25341.18338757824,
    38439.95988884253,
    58309.452003098835,
    88449.42093897569,
    134168.64326230055,
    203519.9851387389,
    308718.81345687615,
    468294.5791168111,
    710354.5468278005,
    1077534.536382589,
    1634508.6862362083,
    2479380.9898202834,
    3760965.080484137,
    5704995.881914266,
    8653889.976683673,
    13127057.981927525,
    19912392.198788125,
    30205043.934767384,
    45817934.379413925,
    69501077.8772582,
    105425962.37754083,
    159920304.58663616,
    242582597.70489514,
    367972765.3180866,
    558176708.8691182,
    846696461.5020798,
    1284351149.9657426,
    1948228144.8205552,
    2955261031.5116453,
    4482825991.190947,
    6799984384.803373,
    10314874528.798088,
    15646600127.88022,
    23734277608.348946,
    36002449668.69294,
    54612000564.568275,
    82840768700.74501,
    125660896652.4968,
    190614611563.443,
    289142693625.3707,
    438599625659.38245,
    665310367059.7877,
    1009207164396.8595,
    1530863114565.6255,
    2322161354193.4824,
    3522479118872.6133,
    5343237290762.231,
    8105139528699.274,
    12294660185363.418,
    18649730647859.44,
    28289716673241.1,
    42912580592369.7,
    65093956025316.47,
    98740813359038.27,
    149779623457091.28,
    227200230986294.12,
    344639302521773.3,
    522782253904745.0,
    793006726156715.4,
    1202909362421432.5,
    1824689358202455.0,
    2767865441860962.5,
    4198566221592560.5,
    6368791650957506.0,
    9660799652201418.0,
    1.4654436042972766e16,
    2.2229267086461304e16,
    3.3719504029511028e16,
    5.114900763816497e16,
    7.758776582476851e16,
    1.1769263341851e17,
    1.7852757859103104e17,
    2.7080791203167933e17,
    4.107876541974345e17,
]


def int_bk53m(x: Float64) -> Float64:
    """The trapezoidal rule takes the integral of K_5/3 from x to infinity as
    int_0^inf exp(-x cosh u) cosh(5u/3) / cosh(u) du, for x > 1e-3. This form
    comes from K_nu(t) = int_0^inf exp(-t cosh u) cosh(nu u) du (DLMF 10.32.9,
    https://dlmf.nist.gov/10.32.E9). The integrand is even and analytic for
    |Im u| < pi/2, so the rule converges exponentially.
    The step is h = min(1/4, 0.4 / sqrt(x)), because the integrand's width is
    1/sqrt(x) at large x. With this step, the rule converges to 2e-15 for
    1e-3 <= x <= 1e3, in at most 46 nodes.
    AM3 summed 100 rectangles in ln t from x to 10, which is 1.9 to 3.1 % too
    much. Above x = 10, AM3 took (1.253314 + 0.139338 / x) e^-x / sqrt(x). This
    is 5.4 % too little right above x = 10, where AM3's value jumped. The 1/x
    term of the asymptotic series is sqrt(pi/2) 55/72 = 0.957 / x."""
    var h = min(0.25, 0.4 / sqrt(x))
    var tab = h == 0.25
    var s = 0.5  # The node u = 0 is at the end of the range.
    for k in range(1, 100):
        var sh: Float64
        var ch: Float64
        if tab:
            sh = global_constant[_K53_SINH]()[k]
            ch = global_constant[_K53_COSH]()[k]
        else:
            var u = Float64(k) * h
            sh = c_sinh(0.5 * u)
            ch = c_cosh(u * (5.0 / 3.0))
        var v = c_exp(-2.0 * x * sh * sh) * ch / (1.0 + 2.0 * sh * sh)
        s += v
        if v < 1e-17 * s:
            break
    return h * s * c_exp(-x)


def int_bk53s(x: Float64) -> Float64:
    """For x <= 1e-3, the code integrates the series of
    K_5/3 = (pi/sqrt3) (I_5/3 - I_-5/3) term by term. This gives the integral
    of K_5/3 from x to infinity within 3e-14. The constant term comes from
    2 K_2/3(x) - int_x^inf K_1/3 at small x, with int_0^inf K_1/3 = pi/sqrt3.
    AM3 had 2.14953, 1.814 and 0.142393 and no x^(4/3) term, which is 1.9e-7
    too little at x = 1e-3."""
    return int_bk53s_cbrt(x, c_cbrt(x))


def int_bk53s_cbrt(x: Float64, t: Float64) -> Float64:
    """This is int_bk53s with t = cbrt(x), which SynFunctions shares with
    K_2/3."""
    var c = c_pow(2.0, 2.0 / 3.0) * 1.3541179394264004169  # Gamma(2/3)
    var a = PI / sqrt(3.0)
    var x43 = x * t
    return c / (t * t) - a + 0.1875 * c * x43 - 27.0 / 160.0 * a / c * x43 * x43


def int_bessel_k53(x: Float64) -> Float64:
    if x > 0.001:
        return int_bk53m(x)
    return int_bk53s(x)


comptime _GAMMA_1_3 = 2.6789385347077476337
comptime _GAMMA_5_3 = 0.9027452929509336113


def bessel_k23s(z: Float64, t: Float64) -> Float64:
    """For z <= 1, the series of I_-+2/3 give K_2/3(z) as
    (pi/sqrt3) (I_-2/3 - I_2/3). The Temme series of gsl_bessel_Knu costs about
    seven times as much."""
    var w2 = 0.25 * z * z
    var tm = 1.0 / _GAMMA_1_3
    var tp = 1.0 / _GAMMA_5_3
    var sm = tm
    var sp = tp
    for k in range(1, 30):
        var kf = Float64(k)
        tm *= w2 / (kf * (kf - 2.0 / 3.0))
        tp *= w2 / (kf * (kf + 2.0 / 3.0))
        sm += tm
        sp += tp
        if tm < 1e-18 * sm:
            break
    var c = c_pow(2.0, 2.0 / 3.0)
    var t2 = t * t
    return PI / sqrt(3.0) * (c * sm / t2 - sp * t2 / c)


struct LogTable(Copyable, Movable):
    """The table holds a positive function f of z as g = ln(f e^z sqrt(z)) on a
    uniform grid in u = ln z. g varies slowly where f falls as e^-z / sqrt(z)
    at large z and as a power of z at small z. So steps of 0.01 hold the
    quintic Lagrange interpolation to about 2e-16. The rounding of g - z - u/2
    sets the error instead. This error is about z x 3e-16, so 1.6e-13 at
    z = 560."""

    var u0: Float64
    var du: Float64
    var g: Vec

    def __init__(out self):
        self.u0 = 0.0
        self.du = 1.0
        self.g = Vec()

    def __init__(out self, u0: Float64, du: Float64, var g: Vec):
        self.u0 = u0
        self.du = du
        self.g = g^

    def __call__(self, z: Float64) -> Float64:
        var u = c_log(z)
        var p = (u - self.u0) / self.du
        var i = Int(p)
        var s = p - Float64(i)
        var a = s + 2.0
        var b = s + 1.0
        var d = s - 1.0
        var e = s - 2.0
        var f = s - 3.0
        var gi = (
            -b * s * d * e * f / 120.0 * self.g[i]
            + a * s * d * e * f / 24.0 * self.g[i + 1]
            - a * b * d * e * f / 12.0 * self.g[i + 2]
            + a * b * s * e * f / 12.0 * self.g[i + 3]
            - a * b * s * d * f / 24.0 * self.g[i + 4]
            + a * b * s * d * e / 120.0 * self.g[i + 5]
        )
        return c_exp(gi - z - 0.5 * u)


def log_table[
    f: def(Float64) thin -> Float64
](z0: Float64, z1: Float64, du: Float64) -> LogTable:
    """The table has two nodes beyond each end, for the interpolation at the
    ends."""
    var u0 = c_log(z0)
    var n = Int((c_log(z1) - u0) / du) + 4
    var g = Vec()
    for k in range(-2, n):
        var u = u0 + Float64(k) * du
        var z = c_exp(u)
        g.append(c_log(f(z)) + z + 0.5 * u)
    return LogTable(u0, du, g^)


def _bessel_k23(z: Float64) -> Float64:
    return gsl_bessel_Knu(2.0 / 3.0, z)


def mean_k23(z: Float64) -> Float64:
    """The function gives the average of K_2/3(z / sin(theta)) over the
    directions, in the closed form of
    tests/literature_checks/magnetic_pairs/README.md."""
    var k13 = gsl_bessel_Knu(1.0 / 3.0, 0.5 * z)
    var k23 = gsl_bessel_Knu(2.0 / 3.0, 0.5 * z)
    var k43 = gsl_bessel_Knu(4.0 / 3.0, 0.5 * z)
    return 9.0 / 80.0 * z * z * (k43 * k43 - 5.0 * k23 * k23 + 4.0 * k13 * k13)


struct SynFunctions(Copyable, Movable):
    """The quantum-synchrotron kernel takes about 1.4 million values of
    int_bessel_k53 and of K_2/3 per field. Series below z = 1e-3 (K_2/3: below
    z = 1) and tables above give them within 3e-14 up to z = 100. Above
    z = 100, they give the integral within 3e-13, where the integral is below
    1e-40. They cost a fifth to a tenth of the direct functions. The tables
    depend on no field, so the code builds them once."""

    var k53: LogTable
    var k23: LogTable

    def __init__(out self):
        self.k53 = LogTable()
        self.k23 = LogTable()

    def built(self) -> Bool:
        return len(self.k53.g) > 0

    def build(mut self):
        # Above z = 700, the integral is below 1e-300, where the e^z of the
        # table overflows.
        self.k53 = log_table[int_bessel_k53](1e-3, 700.0, 0.01)
        self.k23 = log_table[_bessel_k23](1.0, 100.0, 0.01)

    def values(self, z: Float64) -> Tuple[Float64, Float64]:
        """The values are 0 above AM3's cuts of the kernel: z = 1e3 for the
        integral and 100 for K_2/3."""
        if z <= 1e-3:
            var t = c_cbrt(z)
            return (int_bk53s_cbrt(z, t), bessel_k23s(z, t))
        if z <= 1.0:
            return (self.k53(z), bessel_k23s(z, c_cbrt(z)))
        if z <= 100.0:
            return (self.k53(z), self.k23(z))
        if z <= 700.0:
            return (self.k53(z), 0.0)
        if z <= 1e3:
            return (int_bk53m(z), 0.0)
        return (0.0, 0.0)


# The series of Li_2 in u = -ln(1 - z) has the coefficients B_2k / (2k + 1)!,
# k = 1 .. 9, with the Bernoulli numbers B_2k.
comptime _LI2_SERIES: Array[Float64, 9] = [
    1.0 / 36.0,
    -1.0 / 3600.0,
    1.0 / 211680.0,
    -1.0 / 10886400.0,
    1.0 / 526901760.0,
    -691.0 / 16999766784000.0,
    1.0 / 1120863744000.0,
    -3617.0 / 181400588328960000.0,
    43867.0 / 97072790126247936000.0,
]


def _li2_series(z: Float64) -> Float64:
    """The series in u = -ln(1 - z) gives Li_2(z) for -1 <= z <= 1/2, where
    |u| <= ln 2. The terms after k = 9 add less than 1e-20 of the sum."""
    var u = -c_log1p(-z)
    var u2 = u * u
    var s = 0.0
    var k = 8
    while k >= 0:
        s = s * u2 + global_constant[_LI2_SERIES]()[k]
        k -= 1
    return u - 0.25 * u2 + u * u2 * s


def polylog(z: Float64) -> Float64:
    """The value is the dilogarithm Li_2(z) to rounding, for real z <= 1. The
    function returns NaN for z > 1, where Li_2 is complex, and for a NaN. The
    solver's checks of its rates then see such an argument, which a finite
    value hides.
    AM3's math.cc sums 49 terms of the power series for z > -1. It takes 99
    rectangles of the integral from -1 for -10 < z < -1, and -ln^2(-z)/2 - 1.6
    for the others. This is up to 1 % off at the arguments of the
    inverse-Compton photon loss and 2.2 % off at z = -10. It is -1.6 at
    z = -1, where Li_2 = -pi^2/12."""
    if z < -1.0:
        var l = c_log(-z)
        return -PI * PI / 6.0 - 0.5 * l * l - _li2_series(1.0 / z)
    if z <= 0.5:
        return _li2_series(z)
    if z < 1.0:
        return PI * PI / 6.0 - c_log(z) * c_log1p(-z) - _li2_series(1.0 - z)
    if z == 1.0:
        return PI * PI / 6.0
    return nan[DType.float64]()


@inline(.always)
def number_split(x: Float64, dlnE: Float64) -> Tuple[Int, Float64]:
    """The share r for point i + 1 and 1 - r for point i keep the number and
    the energy of a product. AM3's math.cc takes r = f + f (1 - f) dlnE / 2,
    the weight of an interpolation between two points. Up to terms of the
    order dlnE^3, this books the product f (1 - f) dlnE^2 too high in energy.
    That is at most dlnE^2 / 4, which is 0.25 % (AM3 bug)."""
    if x > 0.0 or x < 0.0:
        var i = Int(floor(x))
        var f = x - 1.0 * Float64(i)
        return (i, c_expm1(f * dlnE) / c_expm1(dlnE))
    return (0, 0.0)


@inline(.always)
def grid_share(
    k: Float64, kl: FPtr, ln_k0: Float64, dlnE: Float64, ng: Int
) -> Tuple[Int, Float64]:
    """number_split gives the same share from a grid position, but it rounds
    in another way, so the two shares are up to 6e-14 apart."""
    var l = Int(floor((c_log(k) - ln_k0) / dlnE))
    # The logarithm rounds: within about 1e-14 of a grid point, it can give
    # the bin beside, and the share then lies just outside [0, 1]. The linear
    # energies decide there.
    if l >= 0 and l < ng and k < kl[unsafe_offset=l]:
        l -= 1
    elif l >= -1 and l + 1 < ng and k >= kl[unsafe_offset=l + 1]:
        l += 1
    if l < 0 or l + 1 >= ng:
        return (-1, 0.0)
    return (
        l,
        (k - kl[unsafe_offset=l])
        / (kl[unsafe_offset=l + 1] - kl[unsafe_offset=l]),
    )


# These are the 8- and 16-point Gauss-Legendre rules on [-1, 1], correctly
# rounded (from 60 digits), with the nodes from +1 down. The Bethe-Heitler pair
# kernel takes the first halves (the nodes +x, with -x at the same weight).
# gauss_legendre returns them, because its iteration gets their weights only to
# 37 and 671 ulp.
comptime GL8_X: Array[Float64, 8] = [
    0.9602898564975363,
    0.7966664774136267,
    0.525532409916329,
    0.1834346424956498,
    -0.1834346424956498,
    -0.525532409916329,
    -0.7966664774136267,
    -0.9602898564975363,
]
comptime GL8_W: Array[Float64, 8] = [
    0.10122853629037626,
    0.22238103445337448,
    0.31370664587788727,
    0.362683783378362,
    0.362683783378362,
    0.31370664587788727,
    0.22238103445337448,
    0.10122853629037626,
]
comptime GL16_X: Array[Float64, 16] = [
    0.9894009349916499,
    0.9445750230732326,
    0.8656312023878318,
    0.755404408355003,
    0.6178762444026438,
    0.45801677765722737,
    0.2816035507792589,
    0.09501250983763744,
    -0.09501250983763744,
    -0.2816035507792589,
    -0.45801677765722737,
    -0.6178762444026438,
    -0.755404408355003,
    -0.8656312023878318,
    -0.9445750230732326,
    -0.9894009349916499,
]
comptime GL16_W: Array[Float64, 16] = [
    0.027152459411754096,
    0.062253523938647894,
    0.09515851168249279,
    0.12462897125553388,
    0.14959598881657674,
    0.16915651939500254,
    0.18260341504492358,
    0.1894506104550685,
    0.1894506104550685,
    0.18260341504492358,
    0.16915651939500254,
    0.14959598881657674,
    0.12462897125553388,
    0.09515851168249279,
    0.062253523938647894,
    0.027152459411754096,
]


def gauss_legendre(n: Int, mut x: Vec, mut w: Vec):
    x = zeros(n)
    w = zeros(n)
    if n == 8:
        for i in range(8):
            x[i] = global_constant[GL8_X]()[i]
            w[i] = global_constant[GL8_W]()[i]
        return
    if n == 16:
        for i in range(16):
            x[i] = global_constant[GL16_X]()[i]
            w[i] = global_constant[GL16_W]()[i]
        return
    for i in range(n):
        var z = c_cos(PI * (Float64(i) + 0.75) / (Float64(n) + 0.5))
        var dp = 0.0
        for _ in range(100):
            var p0 = 1.0
            var p1 = 0.0
            for k in range(1, n + 1):
                var p2 = p1
                p1 = p0
                p0 = (
                    (2.0 * Float64(k) - 1.0) * z * p1 - (Float64(k) - 1.0) * p2
                ) / Float64(k)
            dp = Float64(n) * (z * p0 - p1) / (z * z - 1.0)
            var z1 = z
            z = z1 - p0 / dp
            if abs(z - z1) < 1e-15:
                break
        x[i] = z
        w[i] = 2.0 / ((1.0 - z * z) * dp * dp)


@inline(.always)
def split_panels[
    F: def(Float64, Float64) -> Tuple[Float64, Float64]
](
    f: F,
    a: Float64,
    b: Float64,
    per_unit: Float64,
    xa: Float64,
    xb: Float64,
    gl_x: Vec,
    gl_w: Vec,
) -> Tuple[Float64, Float64, Float64]:
    """The top-bin integrals of the inverse-Compton, quantum-synchrotron and
    gamma-gamma pair kernels share this rule. Their number and energy budgets
    then rest on one quadrature. The integral over [a, b] runs in panels of at
    most 1 / per_unit, because the spectra pile up within a bin."""
    var m = 1 + Int(per_unit * (b - a))
    var r = 0.5 * (b - a) / Float64(m)
    var up = 0.0
    var dn = 0.0
    for p in range(m):
        var c = a + (2.0 * Float64(p) + 1.0) * r
        for n in range(len(gl_x)):
            var x: Float64
            var v: Float64
            x, v = f(c + r * gl_x[n], gl_w[n])
            up += v * (x - xa)
            dn += v * (xb - x)
    return (r, up, dn)
