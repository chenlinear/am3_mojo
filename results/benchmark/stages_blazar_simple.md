| Stage | C++ AM3 (serial) | am3_mojo, 4 threads | Speed-up |
|---|---|---|---|
| calc. coeff. photon | 6.231 ms | 0.026 ms | 238.5x |
| &nbsp;&nbsp;&nbsp;↳ pair compton em. | 5.033 ms | 0.015 ms | 338.0x |
| &nbsp;&nbsp;&nbsp;↳ pair syn. em. | 0.795 ms | 0.005 ms | 152.9x |
| &nbsp;&nbsp;&nbsp;↳ pair syn. abs. | 0.124 ms | 0.002 ms | 53.4x |
| &nbsp;&nbsp;&nbsp;↳ proton compton em. | 0.096 ms | 0.003 ms | 34.2x |
| &nbsp;&nbsp;&nbsp;↳ pi0 decay | 0.054 ms | 0.003 ms | 16.9x |
| &nbsp;&nbsp;&nbsp;↳ pair compton abs. | 0.046 ms | 0.002 ms | 23.5x |
| &nbsp;&nbsp;&nbsp;↳ photo-pion loss | 0.041 ms | 0.001 ms | 39.2x |
| &nbsp;&nbsp;&nbsp;↳ proton syn. em. | 0.041 ms | 0.001 ms | 34.7x |
| calc. coeff. pairs | 2.857 ms | 0.011 ms | 268.6x |
| evolve pairs | 1.154 ms | 0.017 ms | 66.8x |
| calc. coeff. proton/neutron | 0.547 ms | 0.009 ms | 62.9x |
| calc. coeff. neutrino | 0.323 ms | 0.003 ms | 95.7x |
| evolve proton | 0.163 ms | 0.007 ms | 21.9x |
| calc. coeff. muon | 0.090 ms | 0.001 ms | 69.6x |
| evolve photon | 0.077 ms | 0.008 ms | 9.5x |
| calc. coeff. pion | 0.051 ms | 0.004 ms | 11.9x |
| photons -> had. grid | 0.040 ms | 0.000 ms | 160.8x |
| evolve neutrino | 0.031 ms | 0.003 ms | 9.5x |
| (stages below 0.02 ms in both codes omitted) | | | |
| **a step** | **11.647 ms** | **0.087 ms** | **134.0x** |

On several threads, the stages of a step overlap. The profiler times each stage alone, so they add up to more than a step.
