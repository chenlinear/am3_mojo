| Stage | C++ AM3 (serial) | am3_mojo, 4 threads | Speed-up |
|---|---|---|---|
| calc. coeff. photon | 6.238 ms | 0.026 ms | 243.8x |
| &nbsp;&nbsp;&nbsp;↳ pair compton em. | 5.043 ms | 0.015 ms | 343.6x |
| &nbsp;&nbsp;&nbsp;↳ pair syn. em. | 0.792 ms | 0.005 ms | 158.9x |
| &nbsp;&nbsp;&nbsp;↳ pair syn. abs. | 0.124 ms | 0.002 ms | 53.9x |
| &nbsp;&nbsp;&nbsp;↳ proton compton em. | 0.095 ms | 0.003 ms | 35.4x |
| &nbsp;&nbsp;&nbsp;↳ pi0 decay | 0.054 ms | 0.003 ms | 18.9x |
| &nbsp;&nbsp;&nbsp;↳ pair compton abs. | 0.046 ms | 0.002 ms | 23.6x |
| &nbsp;&nbsp;&nbsp;↳ photo-pion loss | 0.042 ms | 0.001 ms | 38.2x |
| &nbsp;&nbsp;&nbsp;↳ proton syn. em. | 0.041 ms | 0.001 ms | 35.0x |
| calc. coeff. pairs | 2.845 ms | 0.011 ms | 268.0x |
| evolve pairs | 1.154 ms | 0.017 ms | 67.1x |
| calc. coeff. proton/neutron | 0.546 ms | 0.008 ms | 64.2x |
| calc. coeff. neutrino | 0.322 ms | 0.003 ms | 98.1x |
| evolve proton | 0.162 ms | 0.007 ms | 22.1x |
| calc. coeff. muon | 0.088 ms | 0.001 ms | 69.5x |
| evolve photon | 0.077 ms | 0.007 ms | 11.3x |
| calc. coeff. pion | 0.051 ms | 0.004 ms | 12.0x |
| photons -> had. grid | 0.040 ms | 0.000 ms | 237.2x |
| evolve neutrino | 0.031 ms | 0.003 ms | 9.7x |
| (stages below 0.02 ms in both codes omitted) | | | |
| **a step** | **11.578 ms** | **0.085 ms** | **136.5x** |

On several threads, the stages of a step overlap. The profiler times each stage alone, so they add up to more than a step.
