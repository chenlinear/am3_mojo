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
    MIX_B0,
    MIX_BS,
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
#
# Some of these arrays are parts: another array holds their particles too, and
# the step evolves both with the same rates. So a part shows what one process
# adds to a component, and no sum over the components takes it. The parts are:
#   * P_neutrons_pp: the neutrons that pp collisions make (in P_neutrons)
#   * _Hgg: the products of gamma gamma -> hadrons (in _gg)
#   * _Lpp: the products of the pp collisions below the hole of AM3's pions
#     (in _pp)
#   * _Bpp: the products of the bottom hadrons of pp collisions (in _Cpp, and
#     their charm hadrons in P_charm_pp)
#   * P_pairs_mag, P_pairs_dbl and their photons (_magsy, _magic, _dblsy,
#     _dblic): the pairs of photons in the field and the double pairs (in
#     P_pairs_pair)
#   * P_pairs_dal and its photons (_dalsy, _dalic): the pairs of all pi0 Dalitz
#     decays (in the component of the origin of the pi0, and those of the
#     injected pi0 only in P_pairs)
comptime P_EXT_HAD_BEGIN = 66
comptime P_pion_plus_gg = 66
comptime P_pion_minus_gg = 67
comptime P_muon_plus_left_gg = 68
comptime P_neutrons_pp = 72
comptime P_kaon_plus = 73
comptime P_kaon_minus = 74
comptime P_kaon_0S = 75
comptime P_kaon_0L = 76
comptime P_kaon_plus_pg = 77
comptime P_kaon_plus_pp = 81
comptime P_pion_plus_Kpg = 85
comptime P_pion_minus_Kpg = 86
comptime P_pion_plus_Kpp = 87
comptime P_pion_minus_Kpp = 88
comptime P_muon_plus_left_Kpg = 89
comptime P_muon_plus_left_Kpp = 93
comptime P_pion_plus_Epg = 97
comptime P_pion_plus_Epp = 99
comptime P_pion_plus_Ypp = 101
comptime P_pion_plus_Hgg = 103
comptime P_pion_plus_Lpp = 105
comptime P_muon_plus_left_Epg = 107
comptime P_muon_plus_left_Epp = 111
comptime P_muon_plus_left_Ypp = 115
comptime P_muon_plus_left_Hgg = 119
comptime P_muon_plus_left_Lpp = 123
comptime P_charm = 127
comptime P_charm_pg = 135
comptime P_charm_pp = 143
comptime P_charm_Bpp = 151
comptime P_kaon_plus_Cpg = 159
comptime P_kaon_plus_Cpp = 163
comptime P_kaon_plus_Bpp = 167
comptime P_pion_plus_Cpg = 171
comptime P_pion_plus_Cpp = 173
comptime P_pion_plus_Bpp = 175
comptime P_muon_plus_left_Cpg = 177
comptime P_muon_plus_left_Cpp = 181
comptime P_muon_plus_left_Bpp = 185
comptime P_kaon_plus_in = 189
comptime P_charm_in = 193
comptime P_EXT_HAD_END = 201
comptime P_EXT_NU_BEGIN = 201
comptime P_neutrino_mu_pidec_pg = 201
comptime P_neutrino_mu_pidec_pp = 203
comptime P_neutrino_mu_pidec_gg = 205
comptime P_neutrino_el_gg = 207
comptime P_neutrino_el_anti_ndec = 211
comptime P_neutrino_el_Kpg = 212
comptime P_neutrino_el_Kpp = 216
comptime P_neutrino_el_Epg = 220
comptime P_neutrino_el_Epp = 224
comptime P_neutrino_el_Ypp = 228
comptime P_neutrino_el_Hgg = 232
comptime P_neutrino_el_Lpp = 236
# The tau neutrinos (P_neutrino_tau_*) are not part of the totals P_neutrino_el
# ... P_neutrino_mu_anti, and no array holds their total. Those of the charm
# decay chain have an array for each origin. P_neutrino_tau_in holds those that
# the user sets or injects, and those of the decays of P_charm_in.
comptime P_neutrino_el_Cpg = 240
comptime P_neutrino_el_Cpp = 244
comptime P_neutrino_el_Bpp = 248
comptime P_neutrino_tau_Cpg = 252
comptime P_neutrino_tau_Cpp = 254
comptime P_neutrino_tau_Bpp = 256
comptime P_neutrino_tau_in = 258
comptime P_EXT_NU_END = 260
comptime P_EXT_LEP_BEGIN = 260
# The steps evolve the e- and e+ parts of the pair components apart while e+e-
# annihilation acts, because its sink differs for e- and e+.
comptime P_pairs_in_ele = 260
comptime P_pairs_in_pos = 270
comptime N_PAIR_COMP = 10
comptime P_pairs_tpp = 280
comptime P_pairs_mag = 281
comptime P_pairs_dbl = 282
comptime P_pairs_gas = 283
comptime P_pairs_dal = 284
# The electrons from neutron decay are a component of the e+- with electrons
# only. So the steps evolve it with the sink of the electrons, and it has no
# e-/e+ parts.
comptime P_pairs_ndec = 285
# The step evolves the e- that gas Compton knocked out of the gas (the recoils)
# with the rates of the e-. So the recoils that cool below the grid go back to
# the gas instead of joining the cold e- (Calc_Lep). The recoils are not a
# component of their own: P_electrons and the gas component hold them too.
comptime P_recoil_ele = 286
comptime P_EXT_LEP_END = 287
comptime P_EXT_PHO_BEGIN = 287
comptime P_photons_slow_compton = 287
comptime P_photons_pair_ann = 288
comptime P_photons_tppsy = 289
comptime P_photons_tppic = 290
comptime P_photons_magsy = 291
comptime P_photons_magic = 292
comptime P_photons_dblsy = 293
comptime P_photons_dblic = 294
comptime P_photons_pi0_gg = 295
comptime P_photons_pi0_Hgg = 296
comptime P_photons_brems = 297
comptime P_photons_gas_ann = 298
comptime P_photons_gas_compton = 299
comptime P_photons_gassy = 300
comptime P_photons_gasic = 301
comptime P_photons_pi0_Lpp = 302
comptime P_photons_dalsy = 303
comptime P_photons_dalic = 304
comptime P_photons_ndecsy = 305
comptime P_photons_ndecic = 306
comptime P_photons_ksy = 307
comptime P_photons_kic = 308
comptime P_photons_csy = 309
comptime P_photons_cic = 310
comptime P_EXT_PHO_END = 311

comptime P_COUNT = 311

# The chain d has the arrays P_pion_plus_Epg + 2 d, P_muon_plus_left_Epg + 4 d
# and P_neutrino_el_Epg + 4 d. The first N_AT_ONCE chains start with hadrons
# that decay at once, and no other array holds their particles. So the sums of
# an origin add them. The other chains are parts (see above).
comptime N_CHAINS = 5
comptime N_AT_ONCE = 3
comptime D_EPG = 0
comptime D_EPP = 1
comptime D_YPP = 2
comptime D_HGG = 3
comptime D_LPP = 4


@inline(.always)
def at_once_origin(d: Int) -> Int:
    return 0 if d == D_EPG else 1


# The origin o of the charm chains: photo-hadronic, pp, and the part of pp that
# comes from bottom hadrons. Its arrays are P_charm_pg + N_CHARM o,
# P_kaon_plus_Cpg + N_KAON o, P_pion_plus_Cpg + 2 o, P_muon_plus_left_Cpg + 4 o,
# P_neutrino_el_Cpg + 4 o and P_neutrino_tau_Cpg + 2 o. The part has the rates
# of the pp origin, so it takes the solvers of that origin.
comptime N_CHARM_ORIGINS = 3
comptime O_BPP = 2

comptime N_LEP_IN = 2 + N_PAIR_COMP

# The pair component k has the halves P_pairs_in_ele + k (e-) and
# P_pairs_in_pos + k (e+). These k are parts (see above).
comptime PAIR_MAG = 6
comptime PAIR_DBL = 7
comptime PAIR_DAL = 9


def is_pair_part(id: Int) -> Bool:
    var k = id - P_pairs_in_ele
    if k >= 0 and k < 2 * N_PAIR_COMP:
        k %= N_PAIR_COMP
        return k == PAIR_MAG or k == PAIR_DBL or k == PAIR_DAL
    return id == P_pairs_mag or id == P_pairs_dbl or id == P_pairs_dal


# The kaon species s has the arrays P_kaon_plus + s, P_kaon_plus_pg + s and
# P_kaon_plus_pp + s, and the solvers kaon_solver(s, pp) of
# simulation/solver_ids.mojo. The kaons that the user sets or injects have no
# origin, so they have an array of their own, P_kaon_plus_in + s. It also holds
# the kaons of the decays of P_charm_in. The total P_kaon_plus + s is the sum
# over all these arrays and those of the charm decays. The mass, lifetime and
# name of a species (kaon_mass, kaon_lifetime, kaon_name) are in this file
# because several processes and the manager need them.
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
# and the solvers charm_solver(s, pp) of simulation/solver_ids.mojo. The charm
# hadrons that the user sets or injects are in P_charm_in + s, and the total
# P_charm + s holds them too. P_charm_Bpp + s is the part of P_charm_pp + s that
# comes from bottom hadrons. The functions charm_mass, charm_lifetime,
# charm_charged and charm_name are in this file for the same reason as
# kaon_mass.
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


@inline(.always)
def bottom_mixing(h: Int) -> Float64:
    """This share of the B0 and B0_s turns into the antiparticle before the
    decay. In pp collisions, the mixing has no effect, because they make as
    many antiparticles as particles."""
    if h == BB0:
        return MIX_B0
    return MIX_BS if h == BBS else 0.0


# The user can also inject the hadrons that decay at once
# (Injection.inj_at_once). The hyperons are in the order of
# model/decay_particles.mojo (X_LAM ... X_XIM) and the bottom hadrons in that
# of the ids above. The antiparticle of each follows it. The eta, its own
# antiparticle, is the last.
comptime N_HYPERON = 6
comptime IN_HYPERONS = 0
comptime IN_BOTTOM = IN_HYPERONS + 2 * N_HYPERON
comptime IN_ETA = IN_BOTTOM + 2 * N_BOTTOM
comptime N_IN_AT_ONCE = IN_ETA + 1


@inline(.always)
def in_bottom(h: Int) -> Int:
    return IN_BOTTOM + 2 * h
