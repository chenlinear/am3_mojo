"""The kaon, eta and charm production checks share this module. Its quotes of
Hümmer et al. (2010) and its helpers are in one place, because two copies can
drift apart unseen. (in_source does not re-check a quote without
knowledge/papers/.)"""

import re

import sympy as sp

from verify import Result, exact

# --- Hümmer et al. (2010), TeX source (\drb = Gamma^IT, \dsb = sigma^IT) ---

# sic: \cos_{p\gamma} for cos theta_pgamma (after eq. 3)
H_EPSR = r"$\epsilon_r=E_p \varepsilon/m_p (1 - \cos_{p \gamma})$"
H_EQ4 = (
    r"\drb (E_p) = \frac{1}{2} \frac{m_p^2}{E_p^2} "
    r"\int\limits_{\frac{\epsilon_{\mathrm{th}} m_p}{2 E_p}}^{\infty} "
    r"d \varepsilon \frac{n_\gamma(\varepsilon)}{\varepsilon^2} "
    r"\int\limits_{\epsilon_{\mathrm{th}}}^{2 E_p \varepsilon/m_p} "
    r"d \epsilon_r \, \epsilon_r  \, \dsb(\epsilon_r)"
)
H_EQ5 = r"s(\epsilon_r) = m_p^2 + 2 \, m_p \, \epsilon_r"
H_EQ8 = (
    r"x \equiv \frac{E_b}{E_p} \, , \quad  y\equiv "
    r"\frac{E_p \, \varepsilon}{m_p}"
)
H_EQ27 = (
    r"R^{\mathrm{IT}}(x,y)= \delta(x - \chi^{\mathrm{IT}}) \,  "
    r"M_b^{\mathrm{IT}} \, f^{\mathrm{IT}}(y)  \quad \text{with} \quad "
    r"f^{\mathrm{IT}}(y) \equiv \frac{1}{2y^2} "
    r"\int\limits_{\epsilon_{\mathrm{th}}}^{2y} d \epsilon_r \, "
    r"\epsilon_r \, \sigma^{\mathrm{IT}}(\epsilon_r)"
)
H_EQ28 = (
    r"Q_b^{\mathrm{IT}} = N_p \left( \frac{E_b}{\chi^{\mathrm{IT}}} \right) "
    r"\frac{m_p}{E_b} \int\limits_{\epsilon_{\mathrm{th}}/2}^\infty dy \, "
    r"n_\gamma \left( \frac{m_p \, y \, \chi^{\mathrm{IT}}}{E_b} \right) \,  "
    r"M_b^{\mathrm{IT}}  \, f^{\mathrm{IT}}(y)"
)
# Table 6: IT, eps_min, eps_max [GeV], sigma [mubarn], chi, K, then the pion
# multiplicities
H_T6 = [
    r"M$_{\text{1L}}$ & 0.5 & 0.9 & 60 & 0.1 & 0.27  & 0.32 & 0.34 & 0.04 "
    r"& 0.32 & 0.04 & 0.34 \\",
    r"M$_\text{1H}$ & 0.5 & 0.9 & 60 &  0.4 & -- & 0.17 & 0.29 & 0.05 & "
    r"0.17 & 0.05 & 0.29\\",
    r"M$_\text{2L}$ & 0.9& 1.5 & 85 & 0.15 & 0.34 & 0.42& 0.31& 0.07 & "
    r"0.42& 0.07& 0.31\\",
    r"M$_\text{2H}$ & 0.9& 1.5& 85 & 0.35&-- & 0.19& 0.35& 0.08& 0.19& "
    r"0.08& 0.35\\",
    r"M$_\text{3L}$& 1.5& 5.0& 120 & 0.15& 0.39 & 0.59& 0.57& 0.30&   "
    r"0.59& 0.30& 0.57\\",
    r"M$_\text{3H}$& 1.5&  5.0& 120 & 0.35&--& 0.16& 0.21& 0.13& 0.16& "
    r"0.13& 0.21 \\",
    r"M$_\text{4L}$& 5.0&   50& 120& 0.07& 0.49 & 1.38& 1.37& 1.11& 1.38& "
    r"1.11& 1.37\\",
    r"M$_\text{4H}$& 5.0& 50& 120 & 0.35& --& 0.16& 0.25& 0.23&0.16& "
    r"0.23& 0.25\\",
    r"M$_\text{5L}$& 50& 500& 120 & 0.02& 0.45 & 3.01& 2.86& 2.64&3.01& "
    r"2.64& 2.86\\",
    r"M$_\text{5H}$& 50& 500& 120 & 0.5&-- & 0.20& 0.21& 0.14&0.20& "
    r"0.14& 0.21\\",
    r"M$_\text{6L}$& 500& 5000& 120 & 0.007& 0.44 & 5.13& 4.68& 4.57&5.13& "
    r"4.57& 4.68\\",
    r"M$_\text{6H}$& 500& 5000& 120 & 0.5& --& 0.27& 0.29& 0.12&0.27& "
    r"0.12& 0.29\\",
    r"M$_\text{7L}$& 5000& $\infty$ & 120 & 0.002& 0.44 & 7.59& 6.80& "
    r"6.65&7.59& 6.65& 6.80\\",
    r"M$_\text{7H}$& 5000& $\infty$ & 120 & 0.6& --& 0.26& 0.27& 0.13 & "
    r"0.26& 0.13& 0.27\\",
]

CODE_MASS = {
    "p": "MASS_P",
    "n": "MASS_N",
    "pi+": "MASS_PI",
    "pi0": "MASS_PI0",
    "K+": "MASS_K",
    "K0": "MASS_K0",
    "Lambda": "MASS_LAMBDA",
    "Sigma+": "MASS_SIGMA_PLUS",
    "Sigma0": "MASS_SIGMA0",
    "Sigma-": "MASS_SIGMA_MINUS",
}


def piece(snippet, part):
    assert part in snippet, part
    return part


def eq27_regimes(integral, closed, y, e1, e2):
    d, D = sp.symbols("d D", positive=True)
    out = []
    for name, which, at in (
        ("2y < eps_min", None, {e1: 2 * y + d, e2: 2 * y + d + D}),
        ("eps_min <= 2y < eps_max", 0, {y: (e1 + d) / 2, e2: e1 + d + D}),
        ("2y >= eps_max", 1, {y: (e1 + d + D) / 2, e2: e1 + d}),
    ):

        def smaller(*args, which=which, at=at):
            if which is not None:
                assert sp.expand(
                    (args[1 - which] - args[which]).subs(at)
                ).is_positive
            return args[which or 0]

        form, value = closed(smaller).subs(at), integral.subs(at)
        if which is None:
            neg = sp.factor(form)
            out.append(
                Result(
                    f"{name}: eq. 27 gives 0, the closed form is "
                    "negative there (hence 'for 2y >= eps_min')",
                    value == 0 and neg.is_negative,
                    f"integral {value}, closed form {neg}",
                )
            )
        else:
            out.append(
                exact(
                    f"{name}: eq. 27 = the closed form with min = "
                    f"{['4y^2', 'eps_max^2'][which]}",
                    value - form,
                )
            )
    return out


def table6():
    """K is from the L row ("The inelasticities for the H-sample are included in
    the L-sample")."""
    rows = [[v.strip() for v in r.rstrip(" \\").split("&")] for r in H_T6]
    val = lambda v: sp.oo if v == r"$\infty$" else sp.Rational(v)
    out = {}
    for t in range(7):
        low, high = rows[2 * t], rows[2 * t + 1]
        labels = [re.search(r"\d[LH]", r[0]).group() for r in (low, high)]
        assert labels == [f"{t + 1}L", f"{t + 1}H"], labels
        shared = [[val(v) for v in r[1:4]] for r in (low, high)]
        assert shared[0] == shared[1], (low, high)
        out[t] = dict(
            lo=val(low[1]),
            hi=val(low[2]),
            sigma=val(low[3]),
            chi_L=val(low[4]),
            chi_H=val(high[4]),
            K=val(low[5]),
        )
    return out
