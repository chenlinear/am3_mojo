from std.math import floor, fma
from am3_mojo.model.particles import (
    P_COUNT,
    P_EXT_HAD_BEGIN,
    P_EXT_HAD_END,
    P_EXT_LEP_BEGIN,
    P_EXT_LEP_END,
    P_EXT_NU_BEGIN,
    P_EXT_NU_END,
    P_HAD_END,
    P_LEP_END,
    P_NU_END,
)
from am3_mojo.utils.buffers import FPtr, Vec, WD, resize_zero, zeros
from am3_mojo.utils.constants import MASS_E, MEC2_EV
from am3_mojo.utils.libm import c_exp, c_log


@fieldwise_init
struct GridMap(Copyable, Movable):
    """The struct maps a spectrum of n bins to another grid. Bin i of that grid
    lies between the bins i + below and i + below + 1 of the spectrum. It lies
    the same fraction of a bin above the lower one for every i, so all bins
    take the same two weights.

    The C++ functions Grid_Had2Lep and Grid_Lep2Had take the spectrum by
    value. So they copy its 620 values for each of the 620 bins that they fill,
    in each step."""

    var below: Int
    var w: Float64

    def fill(self, q: FPtr, x: FPtr, n: Int, f: Float64 = 1.0):
        """A bin whose neighbors lie outside the bins 1 to n - 1 of the spectrum
        gets nothing, as in AM3."""
        self._apply[False](q, x, n, f)

    def add(self, q: FPtr, x: FPtr, n: Int, f: Float64 = 1.0):
        self._apply[True](q, x, n, f)

    @inline(.never)
    def _apply[add: Bool](self, q: FPtr, x: FPtr, n: Int, f: Float64):
        var first = max(1 - self.below, 0)
        var last = min(n - 1 - self.below, n)
        comptime if not add:
            if f == 0.0:
                last = first
            for i in range(first):
                q[unsafe_offset=i] = 0.0
            for i in range(last, n):
                q[unsafe_offset=i] = 0.0
        if f == 0.0:
            return
        var lower = x.unsafe_offset(self.below)
        var upper = x.unsafe_offset(self.below + 1)
        var fl = f * (1.0 - self.w)
        var fu = f * self.w

        @inline(.always)
        def bins[W: Int](i: Int) {imm}:
            var v = lower.unsafe_offset(i).unsafe_load[width=W]()
            comptime if add:
                v = fma(
                    SIMD[DType.float64, W](fl),
                    v,
                    q.unsafe_offset(i).unsafe_load[width=W](),
                )
            else:
                v *= fl
            q.unsafe_offset(i).unsafe_store(
                fma(
                    SIMD[DType.float64, W](fu),
                    upper.unsafe_offset(i).unsafe_load[width=W](),
                    v,
                )
            )

        var i = first
        while i + WD <= last:
            bins[WD](i)
            i += WD
        while i < last:
            bins[1](i)
            i += 1


struct AM3Arrays(Copyable, Movable):
    var dlnE: Float64
    var nbins_lep: Int
    var egrid_lep: Vec
    var nbins_pho: Int
    var ind_min_energy_pho: Int
    var egrid_pho: Vec
    var nbins_had: Int
    var egrid_had: Vec
    var nbins_nu: Int
    var ind_min_energy_nu: Int
    var egrid_nu: Vec
    var nbins_lep_hadgrid: Int
    var ind_min_energy_lep_hadgrid: Int
    var egrid_had_leptons: Vec
    var nbins_pho_hadgrid: Int
    var ind_min_energy_pho_hadgrid: Int
    var egrid_had_photons: Vec

    var n: List[Vec]
    var had2lep: GridMap
    var lep2had: GridMap

    def __init__(out self):
        self.dlnE = 0.1
        self.nbins_pho = 620
        self.ind_min_energy_pho = 280
        self.nbins_lep = self.nbins_pho - self.ind_min_energy_pho
        self.nbins_had = self.nbins_lep - 26
        self.ind_min_energy_nu = 150
        self.nbins_nu = self.nbins_had + self.ind_min_energy_nu
        self.nbins_lep_hadgrid = self.nbins_lep
        self.nbins_pho_hadgrid = self.nbins_pho
        self.ind_min_energy_lep_hadgrid = 76
        self.ind_min_energy_pho_hadgrid = (
            self.ind_min_energy_lep_hadgrid + self.ind_min_energy_pho
        )
        self.egrid_lep = Vec()
        self.egrid_pho = Vec()
        self.egrid_had = Vec()
        self.egrid_nu = Vec()
        self.egrid_had_leptons = Vec()
        self.egrid_had_photons = Vec()
        self.had2lep = GridMap(0, 0.0)
        self.lep2had = GridMap(0, 0.0)
        self.n = List[Vec](capacity=P_COUNT)
        for _ in range(P_COUNT):
            self.n.append(Vec())
        self.update_energy_grids()
        self.clear_all_particle_arrays()

    def _build_grid_maps(mut self):
        """The grid of the photons and e+- of hadronic origin lies a fraction of
        a bin off the grid of the others."""
        var shift = (
            Float64(self.ind_min_energy_lep_hadgrid)
            + c_log(MASS_E / 1.0) / self.dlnE
        )
        self.had2lep = self._grid_map(shift)
        self.lep2had = self._grid_map(-shift)

    def _grid_map(self, shift: Float64) -> GridMap:
        var below = floor(shift)
        var f = shift - below
        return GridMap(Int(below), f + 0.5 * f * (1.0 - f) * self.dlnE)

    def clear_all_particle_arrays(mut self):
        for id in range(P_COUNT):
            resize_zero(self.n[id], self.nbins_of_particle(id))

    @inline(.always)
    def grid_energy(self, i: Int) -> Float64:
        """The estimates, the getters and the full gamma-gamma kernel reach
        points above the top of the lepton and hadron grids. The expression
        is that of egrid_lep and egrid_had, so it gives their values bitwise."""
        return c_exp(Float64(i) * self.dlnE)

    def grid_shape(self) -> List[Int]:
        """With dlnE fixed, these numbers give every grid point."""
        return [
            self.nbins_lep,
            self.nbins_pho,
            self.ind_min_energy_pho,
            self.nbins_had,
            self.nbins_nu,
            self.ind_min_energy_nu,
            self.nbins_lep_hadgrid,
            self.ind_min_energy_lep_hadgrid,
            self.nbins_pho_hadgrid,
            self.ind_min_energy_pho_hadgrid,
        ]

    def nbins_of_particle(self, id: Int) -> Int:
        if id < P_HAD_END or (id >= P_EXT_HAD_BEGIN and id < P_EXT_HAD_END):
            return self.nbins_had
        if id >= P_EXT_NU_BEGIN and id < P_EXT_NU_END:
            return self.nbins_nu
        if id >= P_EXT_LEP_BEGIN and id < P_EXT_LEP_END:
            return self.nbins_lep
        elif id < P_NU_END:
            return self.nbins_nu
        elif id < P_LEP_END:
            return self.nbins_lep
        return self.nbins_pho

    def update_energy_grid_parameters(
        mut self, Egamma_min_eV: Float64, Enu_min_eV: Float64, E_max_eV: Float64
    ):
        # AM3 truncates only. For some values of E_max, the lepton or hadron
        # grid then ended two bins below it. For some values of Egamma_min or
        # Enu_min, the photon or neutrino grid started one bin above its
        # minimum: AM3 bug.
        self.nbins_lep = self.eV_to_lep_grid_index(E_max_eV)
        if self.nbins_lep % 2 != 0:
            self.nbins_lep += 1
        self.nbins_had = self.eV_to_had_grid_index(E_max_eV)
        if self.nbins_had % 2 != 0:
            self.nbins_had += 1
        self.ind_min_energy_pho = Self._grid_index(
            c_log(MEC2_EV / Egamma_min_eV) / self.dlnE
        )
        self.nbins_pho = self.nbins_lep + self.ind_min_energy_pho
        if self.nbins_pho % 2 != 0:
            self.nbins_pho += 1
        self.ind_min_energy_nu = Self._grid_index(
            c_log(1e9 / Enu_min_eV) / self.dlnE
        )
        self.nbins_nu = self.nbins_had + self.ind_min_energy_nu
        if self.nbins_nu % 2 != 0:
            self.nbins_nu += 1
        self.nbins_lep_hadgrid = self.nbins_lep
        self.ind_min_energy_lep_hadgrid = 1 + Int(
            c_log(1e9 / MEC2_EV) / self.dlnE
        )
        self.nbins_pho_hadgrid = self.nbins_pho
        # As in the constructor, the code shifts the photon grid like the lepton
        # grid, because the maps between the grids (had2lep, lep2had) assume
        # this shift. AM3 took 1 + int(ln(1e9 / Egamma_min) / dlnE), one more
        # for 79 % of the values of Egamma_min, every power of ten among them.
        # So AM3 labeled its photons on the hadron grid with e^-dlnE times their
        # energy: AM3 bug.
        self.ind_min_energy_pho_hadgrid = (
            self.ind_min_energy_lep_hadgrid + self.ind_min_energy_pho
        )

    def update_energy_grids(mut self):
        self.egrid_lep = zeros(self.nbins_lep)
        for i in range(self.nbins_lep):
            self.egrid_lep[i] = c_exp(Float64(i) * self.dlnE)
        self.egrid_pho = zeros(self.nbins_pho)
        for i in range(self.nbins_pho):
            self.egrid_pho[i] = c_exp(
                Float64(i - self.ind_min_energy_pho) * self.dlnE
            )
        self.egrid_had = zeros(self.nbins_had)
        for i in range(self.nbins_had):
            self.egrid_had[i] = c_exp(Float64(i) * self.dlnE)
        self.egrid_nu = zeros(self.nbins_nu)
        for i in range(self.nbins_nu):
            self.egrid_nu[i] = c_exp(
                Float64(i - self.ind_min_energy_nu) * self.dlnE
            )
        self.egrid_had_leptons = zeros(self.nbins_lep_hadgrid)
        for i in range(self.nbins_lep_hadgrid):
            self.egrid_had_leptons[i] = c_exp(
                Float64(i - self.ind_min_energy_lep_hadgrid) * self.dlnE
            )
        self.egrid_had_photons = zeros(self.nbins_pho_hadgrid)
        for i in range(self.nbins_pho_hadgrid):
            self.egrid_had_photons[i] = c_exp(
                Float64(i - self.ind_min_energy_pho_hadgrid) * self.dlnE
            )
        self._build_grid_maps()

    # --------------------------------------------------------------------------
    # the grid index of an energy, and the grid shifts between hadronic /
    # leptonic origin
    # --------------------------------------------------------------------------
    @staticmethod
    def _grid_index(x: Float64) -> Int:
        """AM3 truncates only. The logarithm of a grid point's energy, divided
        by the spacing, comes out slightly below its index for 1.5 to 4 % of
        the points. For these points, truncation then gave the point below:
        AM3 bug."""
        var r = floor(x + 0.5)
        if abs(x - r) < 1e-9:
            return Int(r)
        return Int(x)

    def eV_to_had_grid_index(self, E_eV: Float64) -> Int:
        return Self._grid_index(c_log(E_eV / 1e9) / self.dlnE)

    def eV_to_lep_grid_index(self, E_eV: Float64) -> Int:
        return Self._grid_index(c_log(E_eV / MEC2_EV) / self.dlnE)

    def eV_to_neutrino_grid_index(self, E_eV: Float64) -> Int:
        return Self._grid_index(
            c_log(E_eV / 1e9) / self.dlnE + Float64(self.ind_min_energy_nu)
        )

    def eV_to_photon_grid_index(self, E_eV: Float64) -> Int:
        return Self._grid_index(
            c_log(E_eV / MEC2_EV) / self.dlnE + Float64(self.ind_min_energy_pho)
        )
