"""The final states that this module reads do not tell K0 from anti-K0 (the
X_K0 of the code)."""

import re
from pathlib import Path

import sympy as sp

from support.paths import MOJO_SRC, load_derivation

L = load_derivation("latex")
key = load_derivation("charm_decays").key
DECAY_DIR = Path(MOJO_SRC, "am3_mojo", "physics", "decay")
DEF_FILES = {
    "charm_decay_modes": "charm.mojo",
    "tau_decay_modes": "short_lived.mojo",
    "short_lived_modes": "short_lived.mojo",
}


def mojo_def(src, name):
    m = re.search(r"^(?:def|struct) " + re.escape(name) + r"\b", src, re.M)
    rest = src[m.end() :]
    n = re.search(r"^(?:def |struct |comptime |@|# ---|# ===)", rest, re.M)
    return src[m.start() : m.end() + (n.start() if n else len(rest))]


def decays_def(name):
    return mojo_def(L.text(DECAY_DIR / DEF_FILES[name]), name)


def flat(text):
    return re.sub(r"\s+", " ", text).strip()


def code_number(text):
    return sp.sympify(text.strip(), rational=True)


X_NAMES = {
    "X_PIP": "pi+",
    "X_PIM": "pi-",
    "X_PI0": "pi0",
    "X_MUP": "mu+",
    "X_MUM": "mu-",
    "X_KP": "K+",
    "X_KM": "K-",
    "X_K0": "K0",
    "X_P": "p",
    "X_N": "n",
    "X_EP": "e+",
    "X_EM": "e-",
    "X_NUE": "nu_e",
    "X_NUEB": "nu_e_bar",
    "X_NUM": "nu_mu",
    "X_NUMB": "nu_mu_bar",
    "X_NUT": "nu_tau",
    "X_NUTB": "nu_tau_bar",
    "X_GAM": "gamma",
    "X_TAUP": "tau+",
    "X_ETA": "eta",
    "X_ETAP": "etap",
    "X_OMEGA": "omega",
    "X_PHI": "phi",
    "X_RHOP": "rho+",
    "X_RHO0": "rho0",
    "X_RHOM": "rho-",
    "X_KSTP": "Kstar+",
    "X_KSTM": "Kstar-",
    "X_KST0": "Kstar0",
    "X_KST0B": "Kstar0bar",
    "X_F0": "f0_980",
    "X_A1P": "a1(1260)+",
    "X_LAM": "Lambda",
    "X_SIGP": "Sigma+",
    "X_SIG0": "Sigma0",
    "X_SIGM": "Sigma-",
    "X_XI0": "Xi0",
    "X_XIM": "Xi-",
}
BRANCH = {"CDP": "D+", "CD0": "D0", "CDSP": "Ds+", None: "Lambda_c+"}


def xnames(text):
    return [X_NAMES[x.strip()] for x in text.split(",") if x.strip()]


def x_mode(kind, args):
    if kind == "ps":
        br, fs = re.fullmatch(r"([^,]+), \[([^\]]*)\]", args).groups()
        return code_number(br), key(xnames(fs)), {}
    parts = [a.strip() for a in args.split(",")]
    return (
        code_number(parts[0]),
        key([X_NAMES[p] for p in parts[1:] if p.startswith("X_")]),
        dict(p.split("=") for p in parts[1:] if "=" in p),
    )


def branches(body, var, name):
    out, cur = {}, None
    for ln in body.splitlines()[1:]:
        m = re.match(r"    (?:if|elif) " + var + r" == (\w+):\s*$", ln)
        if m or re.match(r"    else:\s*$", ln):
            cur = name(m.group(1) if m else None)
        elif re.match(r"    \S", ln):
            cur = None
        elif cur is not None:
            out[cur] = out.get(cur, "") + " " + ln.split("#")[0]
    return {k: flat(v) for k, v in out.items()}


SL_CALLS = {
    "pp": r"_sl_pp\(sl, ([^,]+), ([^,]+), (X_\w+), (True|False), ([^)]+)\)",
    "pv": r"_sl_pv\(sl, ([^,]+), ([^,]+), (X_\w+), (True|False), "
    r"([^,]+), ([^)]+)\)",
    "ps": r"_sl_ps\(sl, ([^,]+), ([^,]+), \[([^\]]*)\]\)",
    "bl3": r"sl\.append\(x_bl3\(([^,]+), (X_\w+), (X_EP|X_MUP), "
    r"(X_NUE|X_NUM), (\d)\)\)",
}
LEP_CALL = (
    r"lep\.append\(x_two\(([^,]+), (X_MUP|X_TAUP), (X_NUM|X_NUT), "
    r"P0=([^)]+)\)\)"
)
HAD_CALL = r"had\.append\( ?x_ps\(([^,]+), \[([^\]]*)\]\) ?\)"
LEPTONS = {"e": ("e+", "nu_e"), "mu": ("mu+", "nu_mu")}


def code_charm_modes():
    """The branching ratio br of a mode is the value as the code writes it,
    before the scaling."""
    out = {}
    for s, text in branches(
        decays_def("charm_decay_modes"), "s", BRANCH.get
    ).items():
        sl, lep, had, parsed = [], [], [], 0
        for kind, pattern in SL_CALLS.items():
            for g in re.findall(pattern, text):
                parsed += 1
                if kind == "bl3":
                    lepton = "e" if g[2] == "X_EP" else "mu"
                    sl.append(
                        dict(
                            kind=kind,
                            lepton=lepton,
                            br=code_number(g[0]),
                            hadrons=[X_NAMES[g[1]]],
                            fs=key([X_NAMES[g[1]], *LEPTONS[lepton]]),
                            bl=int(g[4]),
                        )
                    )
                    continue
                hadrons = xnames(g[2]) if kind == "ps" else [X_NAMES[g[2]]]
                params = {"pp": ("alpha",), "pv": ("rV", "r2"), "ps": ()}[kind]
                extra = (
                    dict(
                        cs=g[3] == "True",
                        **{p: code_number(v) for p, v in zip(params, g[4:])},
                    )
                    if params
                    else {}
                )
                for lepton, br in (
                    ("e", code_number(g[0])),
                    ("mu", code_number(g[1])),
                ):
                    if kind != "ps" or br > 0:
                        sl.append(
                            dict(
                                kind=kind,
                                lepton=lepton,
                                br=br,
                                hadrons=hadrons,
                                fs=key(hadrons + list(LEPTONS[lepton])),
                                **extra,
                            )
                        )
        for g in re.findall(LEP_CALL, text):
            parsed += 1
            lep.append(
                dict(
                    br=code_number(g[0]),
                    fs=key([X_NAMES[g[1]], X_NAMES[g[2]]]),
                    P0=code_number(g[3]),
                )
            )
        for g in re.findall(HAD_CALL, text):
            parsed += 1
            had.append(dict(br=code_number(g[0]), fs=key(xnames(g[1]))))
        statements = len(re.findall(r"\b_sl_p[pvs]\(|\.append\(", text))
        if statements != parsed:
            raise ValueError(
                f"{s}: {statements} modes in charm_decay_modes, {parsed} parsed"
            )
        incl = re.findall(r"incl = ([\d.eE+-]+)", text)
        out[s] = dict(
            sl=sl,
            lep=lep,
            had=had,
            incl=code_number(incl[0]) if len(incl) == 1 else None,
        )
    return out


def code_tau_modes():
    out = []
    for kind, args in re.findall(
        r"t\.append\(x_(michel|two|ps)\((.*?)\)\)",
        flat(decays_def("tau_decay_modes")),
    ):
        br, fs, kw = x_mode(kind, args)
        out.append(dict(kind=kind, br=br, fs=fs, a0=kw.get("a0")))
    return out


def code_short_lived():
    out = {}
    for x, text in branches(
        decays_def("short_lived_modes"), "x", lambda v: X_NAMES[v]
    ).items():
        modes = [
            x_mode(*call)
            for call in re.findall(r"t\.append\(x_(two|ps)\((.*?)\)\)", text)
        ]
        out[x] = [dict(br=br, fs=fs) for br, fs, _ in modes]
    return out


KAON_PARAMETERS = ("P0", "g", "h", "k", "l1", "l2", "l0")


def code_kaon_decays():
    src = L.text(DECAY_DIR / "kaons.mojo")
    constants = {
        n: code_number(v)
        for n, v in re.findall(
            r"^comptime ((?:BR|AL)_\w+) = ([^\s#]+)", src, re.M
        )
    }
    index = {
        n: int(i)
        for n, i in re.findall(r"^comptime (_M_\w+) = (\d+)$", src, re.M)
    }
    body = "\n".join(
        ln.split("#")[0]
        for ln in mojo_def(src, "kaon_decay_modes").splitlines()
    )
    modes = []
    for call in re.findall(r"KDecayMode\(([^()]*)\)", body):
        args = [a.strip() for a in call.split(",") if a.strip()]
        given = dict(a.split("=") for a in args if "=" in a)
        kind, *masses = [a for a in args if "=" not in a]
        modes.append(
            dict(
                kind=kind,
                masses=tuple(masses),
                sym3=given.pop("sym3", "False") == "True",
                **{p: code_number(given.pop(p, "0")) for p in KAON_PARAMETERS},
            )
        )
        if given:
            raise ValueError(f"kaon_decay_modes: unknown parameters {given}")
    if sorted(index.values()) != list(range(len(modes))):
        raise ValueError(
            f"kaon_decay_modes: {len(modes)} modes, indices {index}"
        )
    return constants, {n: modes[i] for n, i in index.items()}
