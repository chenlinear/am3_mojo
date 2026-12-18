from am3_mojo.utils.constants import C_LIGHT, DEFAULT_GAS_TEMPERATURE, PI
from am3_mojo.utils.libm import c_pow
from am3_mojo.utils.text import (
    PROTONS_COLUMN,
    VALUE_COLUMN,
    format_number,
    print_row,
    row,
)


struct RunParams(Copyable, Movable):
    var mag_field: Float64
    var escape_timescale: Float64
    var escape_fraction_pairs: Float64
    var escape_fraction_photons: Float64
    var escape_fraction_protons: Float64
    var escape_fraction_neutrons: Float64
    var escape_fraction_pions: Float64
    var escape_fraction_muons: Float64
    var escape_fraction_neutrinos: Float64
    var expansion_timescale: Float64
    var electron_accel_factor_for_emax_estimate: Float64
    var proton_accel_factor_for_emax_estimate: Float64
    var estimated_electron_emax: Float64
    var estimated_proton_emax: Float64
    var pp_target_proton_density: Float64
    var target_electron_density: Float64
    var target_gas_temperature: Float64
    var powerlaw_injection_electrons_volume: Float64
    var powerlaw_injection_electrons_luminosity: Float64
    var powerlaw_injection_electrons_emin: Float64
    var powerlaw_injection_electrons_ebreak: Float64
    var powerlaw_injection_electrons_emax: Float64
    var powerlaw_injection_electrons_index: Float64
    var powerlaw_injection_electrons_index_above_break: Float64
    var powerlaw_injection_electrons_cutoff_steepness: Float64
    var powerlaw_injection_protons_volume: Float64
    var powerlaw_injection_protons_luminosity: Float64
    var powerlaw_injection_protons_emin: Float64
    var powerlaw_injection_protons_ebreak: Float64
    var powerlaw_injection_protons_emax: Float64
    var powerlaw_injection_protons_index: Float64
    var powerlaw_injection_protons_index_above_break: Float64
    var powerlaw_injection_protons_cutoff_steepness: Float64
    var dt: Float64
    var REG: Float64

    def __init__(out self):
        self.mag_field = 0.01
        self.escape_timescale = 1e6
        self.escape_fraction_pairs = 1.0
        self.escape_fraction_photons = 1.0
        self.escape_fraction_protons = 1.0
        self.escape_fraction_neutrons = 1.0
        self.escape_fraction_pions = 1.0
        self.escape_fraction_muons = 1.0
        self.escape_fraction_neutrinos = 1.0
        self.expansion_timescale = self.escape_timescale
        self.electron_accel_factor_for_emax_estimate = 1.0
        self.proton_accel_factor_for_emax_estimate = 1.0
        self.estimated_electron_emax = 1e10
        self.estimated_proton_emax = 1e15
        self.pp_target_proton_density = 0.0
        self.target_electron_density = 0.0
        self.target_gas_temperature = DEFAULT_GAS_TEMPERATURE
        var vol = 4.0 / 3.0 * PI * c_pow(self.escape_timescale * C_LIGHT, 3.0)
        self.powerlaw_injection_electrons_volume = vol
        self.powerlaw_injection_electrons_luminosity = 0.0
        self.powerlaw_injection_electrons_emin = 1e7
        self.powerlaw_injection_electrons_ebreak = 1e7
        self.powerlaw_injection_electrons_emax = 1e13
        self.powerlaw_injection_electrons_index = 2.0
        self.powerlaw_injection_electrons_index_above_break = 2.0
        self.powerlaw_injection_electrons_cutoff_steepness = 1.0
        self.powerlaw_injection_protons_volume = vol
        self.powerlaw_injection_protons_luminosity = 0.0
        self.powerlaw_injection_protons_emin = 1e10
        self.powerlaw_injection_protons_ebreak = 1e10
        self.powerlaw_injection_protons_emax = 1e15
        self.powerlaw_injection_protons_index = 2.0
        self.powerlaw_injection_protons_index_above_break = 2.0
        self.powerlaw_injection_protons_cutoff_steepness = 1.0
        self.dt = 1e-3 * self.escape_timescale
        self.REG = 1.0e-50

    def print_params(self):
        """No blank line follows, because init_kernels prints one between its
        blocks."""

        def value(label: String, value: String):
            print_row(label, [value], indent=2)

        def pair(label: String, electrons: Float64, protons: Float64):
            print(
                row(
                    label,
                    [format_number(electrons), format_number(protons)],
                    [VALUE_COLUMN, PROTONS_COLUMN],
                )
            )

        print("Parameters (comoving frame)")
        value("magnetic field [G]", format_number(self.mag_field))
        value("escape timescale [s]", format_number(self.escape_timescale))
        var names: List[String] = [
            "protons",
            "neutrons",
            "pions",
            "muons",
            "neutrinos",
            "e+-",
            "photons",
        ]
        var fractions: List[Float64] = [
            self.escape_fraction_protons,
            self.escape_fraction_neutrons,
            self.escape_fraction_pions,
            self.escape_fraction_muons,
            self.escape_fraction_neutrinos,
            self.escape_fraction_pairs,
            self.escape_fraction_photons,
        ]
        var items = List[String]()
        for i in range(len(names)):
            var item = names[i] + " " + format_number(fractions[i])
            if i + 1 < len(names):
                item += ","
            items.append(item)
        print_row("escape fractions", items, indent=2)
        value(
            "expansion timescale [s]", format_number(self.expansion_timescale)
        )
        value(
            "adiabatic timescale [s]",
            format_number(3.0 * self.expansion_timescale),
        )
        value("time step [s]", format_number(self.dt))
        value(
            "pp target density [cm^-3]",
            format_number(self.pp_target_proton_density),
        )
        value(
            "gas electron density [cm^-3]",
            format_number(self.target_electron_density),
        )
        value(
            "gas temperature [K]",
            format_number(self.target_gas_temperature),
        )
        print_row(
            "eta_Bohm (Emax estimate)",
            [
                "electrons "
                + format_number(self.electron_accel_factor_for_emax_estimate)
                + ",",
                "protons "
                + format_number(self.proton_accel_factor_for_emax_estimate),
            ],
            indent=2,
        )
        print()
        print(
            row(
                "Power-law injection",
                ["electrons", "protons"],
                [VALUE_COLUMN, PROTONS_COLUMN],
                indent=2,
            )
        )
        pair(
            "power density [erg/s/cm^3]",
            self.powerlaw_injection_electrons_luminosity
            / self.powerlaw_injection_electrons_volume,
            self.powerlaw_injection_protons_luminosity
            / self.powerlaw_injection_protons_volume,
        )
        pair(
            "Emin [eV]",
            self.powerlaw_injection_electrons_emin,
            self.powerlaw_injection_protons_emin,
        )
        pair(
            "Ebreak [eV]",
            self.powerlaw_injection_electrons_ebreak,
            self.powerlaw_injection_protons_ebreak,
        )
        pair(
            "Emax [eV]",
            self.powerlaw_injection_electrons_emax,
            self.powerlaw_injection_protons_emax,
        )
        pair(
            "index",
            self.powerlaw_injection_electrons_index,
            self.powerlaw_injection_protons_index,
        )
        pair(
            "index above break",
            self.powerlaw_injection_electrons_index_above_break,
            self.powerlaw_injection_protons_index_above_break,
        )
        pair(
            "cutoff steepness",
            self.powerlaw_injection_electrons_cutoff_steepness,
            self.powerlaw_injection_protons_cutoff_steepness,
        )
