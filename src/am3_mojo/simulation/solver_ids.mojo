"""There is one SolverAlgorithm per species / SED component, as in
SimulationManager.h."""

comptime SA_proton = 0
comptime SA_neutron = 1
comptime SA_Pip = 2
comptime SA_Pim = 3
comptime SA_Pip_pg = 4
comptime SA_Pim_pg = 5
comptime SA_Pip_pp = 6
comptime SA_Pim_pp = 7
comptime SA_MpL = 8
comptime SA_MpR = 9
comptime SA_MmL = 10
comptime SA_MmR = 11
comptime SA_MpL_pg = 12
comptime SA_MpR_pg = 13
comptime SA_MmL_pg = 14
comptime SA_MmR_pg = 15
comptime SA_MpL_pp = 16
comptime SA_MpR_pp = 17
comptime SA_MmL_pp = 18
comptime SA_MmR_pp = 19
comptime SA_nue = 20
comptime SA_nueA = 21
comptime SA_num = 22
comptime SA_numA = 23
comptime SA_nue_pg = 24
comptime SA_nueA_pg = 25
comptime SA_num_pg = 26
comptime SA_numA_pg = 27
comptime SA_nue_pp = 28
comptime SA_nueA_pp = 29
comptime SA_num_pp = 30
comptime SA_numA_pp = 31
comptime SA_e = 32
comptime SA_p = 33
comptime SA_ep = 34
comptime SA_epin = 35
comptime SA_eppair = 36
comptime SA_epbh = 37
comptime SA_eppg = 38
comptime SA_eppp = 39
comptime SA_g = 40
comptime SA_g1 = 41
comptime SA_ginsy = 42
comptime SA_ginic = 43
comptime SA_gpairsy = 44
comptime SA_gpairic = 45
comptime SA_gbhsy = 46
comptime SA_gbhic = 47
comptime SA_gpgsy = 48
comptime SA_gpgic = 49
comptime SA_gppsy = 50
comptime SA_gppic = 51
comptime SA_gpsy = 52
comptime SA_gpic = 53
comptime SA_gpisy = 54
comptime SA_gpiic = 55
comptime SA_gmusy = 56
comptime SA_gmuic = 57
comptime SA_gpi0_pg = 58
comptime SA_gpi0_pp = 59
comptime SA_ginj = 60
# The solvers of the added processes form one block per kind of particle, in
# the order of the arrays of particles.mojo. Initialize_Solver_Algorithms
# appends them in this order.
comptime SA_Pip_gg = 61
comptime SA_MpL_gg = 63
comptime SA_Kpg = 67
comptime SA_Kpp = 71
comptime SA_Pip_Kpg = 75
comptime SA_Pip_Kpp = 77
comptime SA_MpL_Kpg = 79
comptime SA_MpL_Kpp = 83
comptime SA_Pip_Epg = 87
comptime SA_MpL_Epg = 97
comptime SA_Cpg = 117
comptime SA_Cpp = 125
comptime SA_K_Cpg = 133
comptime SA_K_Cpp = 137
comptime SA_Pip_Cpg = 141
comptime SA_Pip_Cpp = 143
comptime SA_MpL_Cpg = 145
comptime SA_MpL_Cpp = 149
comptime SA_num_pidec_pg = 153
comptime SA_num_pidec_pp = 155
comptime SA_num_pidec_gg = 157
comptime SA_nue_gg = 159
comptime SA_nueA_ndec = 163
comptime SA_nue_Kpg = 164
comptime SA_nue_Kpp = 168
comptime SA_nue_Epg = 172
comptime SA_nue_Cpg = 192
comptime SA_nue_Cpp = 196
comptime SA_nutau_Cpg = 200
comptime SA_nutau_Cpp = 202
comptime SA_eptpp = 204
comptime SA_epmag = 205
comptime SA_epdbl = 206
comptime SA_epgas = 207
comptime SA_epdal = 208
comptime SA_endec = 209
comptime SA_erecoil = 210
comptime SA_gslow_compton = 211
comptime SA_gpair_ann = 212
comptime SA_gtppsy = 213
comptime SA_gtppic = 214
comptime SA_gmagsy = 215
comptime SA_gmagic = 216
comptime SA_gdblsy = 217
comptime SA_gdblic = 218
comptime SA_gpi0_gg = 219
comptime SA_gpi0_Hgg = 220
comptime SA_gbrems = 221
comptime SA_ggas_ann = 222
comptime SA_ggas_compton = 223
comptime SA_ggassy = 224
comptime SA_ggasic = 225
comptime SA_gpi0_Lpp = 226
comptime SA_gdalsy = 227
comptime SA_gdalic = 228
comptime SA_gndecsy = 229
comptime SA_gndecic = 230
comptime SA_gksy = 231
comptime SA_gkic = 232
comptime SA_gcsy = 233
comptime SA_gcic = 234
comptime N_SOLVERS = 235


@inline(.always)
def kaon_solver(s: Int, pp: Bool = False) -> Int:
    return (SA_Kpp if pp else SA_Kpg) + s


@inline(.always)
def charm_solver(s: Int, pp: Bool = False) -> Int:
    return (SA_Cpp if pp else SA_Cpg) + s
