from am3_mojo.utils.constants import (
    FRAG_B,
    FRAG_B0,
    FRAG_BS,
    FRAG_LB,
    MASS_B,
    MASS_B0,
    MASS_BS,
    MASS_D,
    MASS_D0,
    MASS_DS,
    MASS_K,
    MASS_K0,
    MASS_LB,
    MASS_LC,
    TAU_D,
    TAU_D0,
    TAU_DS,
    TAU_K,
    TAU_KL,
    TAU_KS,
    TAU_LC,
)

comptime P_protons = 0
comptime P_neutrons = 1
comptime P_pion_plus = 2
comptime P_pion_minus = 3
comptime P_pion_0 = 4
comptime P_pion_plus_pg = 5
comptime P_pion_minus_pg = 6
comptime P_pion_0_pg = 7
comptime P_pion_plus_pp = 8
comptime P_pion_minus_pp = 9
comptime P_pion_0_pp = 10
comptime P_muon_plus_left = 11
comptime P_muon_plus_right = 12
comptime P_muon_minus_left = 13
comptime P_muon_minus_right = 14
comptime P_muon_plus_left_pg = 15
comptime P_muon_plus_right_pg = 16
comptime P_muon_minus_left_pg = 17
comptime P_muon_minus_right_pg = 18
comptime P_muon_plus_left_pp = 19
comptime P_muon_plus_right_pp = 20
comptime P_muon_minus_left_pp = 21
comptime P_muon_minus_right_pp = 22
comptime P_HAD_END = 23

comptime P_neutrino_el = 23
comptime P_neutrino_el_anti = 24
comptime P_neutrino_mu = 25
comptime P_neutrino_mu_anti = 26
comptime P_neutrino_el_pg = 27
comptime P_neutrino_el_anti_pg = 28
comptime P_neutrino_mu_pg = 29
comptime P_neutrino_mu_anti_pg = 30
comptime P_neutrino_el_pp = 31
comptime P_neutrino_el_anti_pp = 32
comptime P_neutrino_mu_pp = 33
comptime P_neutrino_mu_anti_pp = 34
comptime P_NU_END = 35

comptime P_electrons = 35
comptime P_positrons = 36
comptime P_pairs = 37
comptime P_pairs_in = 38
comptime P_pairs_bh = 39
comptime P_pairs_pair = 40
comptime P_pairs_pg = 41
comptime P_pairs_pp = 42
comptime P_LEP_END = 43

comptime P_photons = 43
comptime P_photons_except_injected = 44
comptime P_photons_insy = 45
comptime P_photons_inic = 46
comptime P_photons_bhsy = 47
comptime P_photons_bhic = 48
comptime P_photons_pairsy = 49
comptime P_photons_pairic = 50
comptime P_photons_pgsy = 51
comptime P_photons_pgic = 52
comptime P_photons_ppsy = 53
comptime P_photons_ppic = 54
comptime P_photons_pi0 = 55
comptime P_photons_pi0_pg = 56
comptime P_photons_pi0_pp = 57
comptime P_photons_psy = 58
comptime P_photons_pic = 59
comptime P_photons_pisy = 60
comptime P_photons_piic = 61
comptime P_photons_musy = 62
comptime P_photons_muic = 63
comptime P_photons_inj = 64
comptime P_photons_on_had_grid = 65

# The arrays of the added processes follow AM3's arrays, so that AM3's arrays
# keep their indices.
comptime P_EXT_HAD_BEGIN = 66
comptime P_pion_plus_gg = 66
comptime P_pion_minus_gg = 67
comptime P_muon_plus_left_gg = 68
comptime P_kaon_plus = 72
comptime P_kaon_minus = 73
comptime P_kaon_0S = 74
comptime P_kaon_0L = 75
comptime P_kaon_plus_pg = 76
comptime P_kaon_plus_pp = 80
comptime P_pion_plus_Kpg = 84
comptime P_pion_minus_Kpg = 85
comptime P_pion_plus_Kpp = 86
comptime P_pion_minus_Kpp = 87
comptime P_muon_plus_left_Kpg = 88
comptime P_muon_plus_left_Kpp = 92
comptime P_pion_plus_Epg = 96
comptime P_pion_plus_Epp = 98
comptime P_pion_plus_Ypp = 100
comptime P_muon_plus_left_Epg = 102
comptime P_muon_plus_left_Epp = 106
comptime P_muon_plus_left_Ypp = 110
comptime P_charm = 114
comptime P_charm_pg = 122
comptime P_charm_pp = 130
comptime P_kaon_plus_Cpg = 138
comptime P_kaon_plus_Cpp = 142
comptime P_pion_plus_Cpg = 146
comptime P_pion_plus_Cpp = 148
comptime P_muon_plus_left_Cpg = 150
comptime P_muon_plus_left_Cpp = 154
comptime P_EXT_HAD_END = 158
comptime P_EXT_NU_BEGIN = 158
comptime P_neutrino_mu_pidec_pg = 158
comptime P_neutrino_mu_pidec_pp = 160
comptime P_neutrino_mu_pidec_gg = 162
comptime P_neutrino_el_gg = 164
comptime P_neutrino_el_anti_ndec = 168
comptime P_neutrino_el_Kpg = 169
comptime P_neutrino_el_Kpp = 173
comptime P_neutrino_el_Epg = 177
comptime P_neutrino_el_Epp = 181
comptime P_neutrino_el_Ypp = 185
# The tau neutrinos of the charm decay chain (P_neutrino_tau_*) are not part of
# the totals P_neutrino_el ... P_neutrino_mu_anti.
comptime P_neutrino_el_Cpg = 189
comptime P_neutrino_el_Cpp = 193
comptime P_neutrino_tau_Cpg = 197
comptime P_neutrino_tau_Cpp = 199
comptime P_EXT_NU_END = 201
comptime P_EXT_LEP_BEGIN = 201
# The steps evolve the e- and e+ parts of the pair components apart while e+e-
# annihilation acts, because its sink differs for e- and e+.
comptime P_pairs_in_ele = 201
comptime P_pairs_in_pos = 208
comptime N_PAIR_COMP = 7
comptime P_pairs_tpp = 215
comptime P_pairs_gas = 216
# The electrons from neutron decay are a component of the e+- with electrons
# only. So the steps evolve it with the sink of the electrons, and it has no
# e-/e+ parts.
comptime P_pairs_ndec = 217
# The step evolves the e- that gas Compton knocked out of the gas (the recoils)
# with the rates of the e-. So the recoils that cool below the grid go back to
# the gas instead of joining the cold e- (Calc_Lep). The recoils are not a
# component of their own: P_electrons and the gas component hold them too.
comptime P_recoil_ele = 218
comptime P_EXT_LEP_END = 219
comptime P_EXT_PHO_BEGIN = 219
comptime P_photons_slow_compton = 219
comptime P_photons_pair_ann = 220
comptime P_photons_tppsy = 221
comptime P_photons_tppic = 222
comptime P_photons_pi0_gg = 223
comptime P_photons_brems = 224
comptime P_photons_gas_ann = 225
comptime P_photons_gas_compton = 226
comptime P_photons_gassy = 227
comptime P_photons_gasic = 228
comptime P_photons_ndecsy = 229
comptime P_photons_ndecic = 230
comptime P_photons_ksy = 231
comptime P_photons_kic = 232
comptime P_photons_csy = 233
comptime P_photons_cic = 234
comptime P_EXT_PHO_END = 235

comptime P_COUNT = 235

# The at-once chain d has the arrays P_pion_plus_Epg + 2 d,
# P_muon_plus_left_Epg + 4 d and P_neutrino_el_Epg + 4 d.
comptime N_AT_ONCE = 3
comptime D_EPG = 0
comptime D_EPP = 1
comptime D_YPP = 2


@inline(.always)
def at_once_origin(d: Int) -> Int:
    return 0 if d == D_EPG else 1


comptime N_LEP_IN = 2 + N_PAIR_COMP

# The kaon species s has the arrays P_kaon_plus + s, P_kaon_plus_pg + s and
# P_kaon_plus_pp + s, and the solvers kaon_solver(s, pp) of
# simulation/solver_ids.mojo. The mass, lifetime and name of a species
# (kaon_mass, kaon_lifetime, kaon_name) are in this file because several
# processes and the manager need them.
comptime N_KAON = 4
comptime KP = 0
comptime KM = 1
comptime KS = 2
comptime KL = 3


@inline(.always)
def kaon_mass(s: Int) -> Float64:
    return MASS_K if s <= KM else MASS_K0


@inline(.always)
def kaon_lifetime(s: Int) -> Float64:
    if s <= KM:
        return TAU_K
    return TAU_KS if s == KS else TAU_KL


@inline(.always)
def kaon_name(s: Int) -> String:
    if s == KP:
        return "kaon_plus"
    elif s == KM:
        return "kaon_minus"
    return "kaon_0S" if s == KS else "kaon_0L"


# The charm species s are in PDG order, each particle before its antiparticle.
# The species s has the arrays P_charm + s, P_charm_pg + s and P_charm_pp + s,
# and the solvers charm_solver(s, pp) of simulation/solver_ids.mojo. The
# functions charm_mass, charm_lifetime, charm_charged and charm_name are in this
# file for the same reason as kaon_mass.
comptime N_CHARM = 8
comptime CDP = 0
comptime CDM = 1
comptime CD0 = 2
comptime CD0B = 3
comptime CDSP = 4
comptime CDSM = 5
comptime CLC = 6
comptime CLCB = 7


@inline(.always)
def charged_charm_species(k: Int) -> Int:
    """The charged charm hadrons k = 0, 1, 2 (D+, Ds+, Lambda_c+) are in the
    order of their synchrotron and inverse-Compton kernels."""
    return CDP if k == 0 else (CDSP if k == 1 else CLC)


@inline(.always)
def charm_mass(s: Int) -> Float64:
    if s <= CDM:
        return MASS_D
    if s <= CD0B:
        return MASS_D0
    return MASS_DS if s <= CDSM else MASS_LC


@inline(.always)
def charm_lifetime(s: Int) -> Float64:
    if s <= CDM:
        return TAU_D
    if s <= CD0B:
        return TAU_D0
    return TAU_DS if s <= CDSM else TAU_LC


@inline(.always)
def charm_charged(s: Int) -> Bool:
    return s != CD0 and s != CD0B


def charm_name(s: Int) -> String:
    if s == CDP:
        return "D_plus"
    elif s == CDM:
        return "D_minus"
    elif s == CD0:
        return "D0"
    elif s == CD0B:
        return "anti_D0"
    elif s == CDSP:
        return "Ds_plus"
    elif s == CDSM:
        return "Ds_minus"
    return "Lambda_c_plus" if s == CLC else "anti_Lambda_c_minus"


# Each bottom species stands for itself and its antiparticle, which pp
# collisions make at the same rate. The bottom species decay at once
# (physics/decay/bottom.mojo), so they have no arrays and no solvers.
comptime N_BOTTOM = 4
comptime BBP = 0
comptime BB0 = 1
comptime BBS = 2
comptime BLB = 3


@inline(.always)
def bottom_mass(h: Int) -> Float64:
    if h == BBP:
        return MASS_B
    if h == BB0:
        return MASS_B0
    return MASS_BS if h == BBS else MASS_LB


@inline(.always)
def bottom_fraction(h: Int) -> Float64:
    if h == BBP:
        return FRAG_B
    if h == BB0:
        return FRAG_B0
    return FRAG_BS if h == BBS else FRAG_LB
