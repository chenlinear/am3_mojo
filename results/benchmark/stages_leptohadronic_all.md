| Stage | C++ AM3 (serial) | am3_mojo, 4 threads | Speed-up |
|---|---|---|---|
| calc. coeff. photon | 6.598 ms | 0.036 ms | 182.2x |
| &nbsp;&nbsp;&nbsp;↳ pair compton em. | 4.991 ms | 0.017 ms | 289.8x |
| &nbsp;&nbsp;&nbsp;↳ pair syn. em. | 0.791 ms | 0.010 ms | 76.3x |
| &nbsp;&nbsp;&nbsp;↳ muon compton em. | 0.134 ms | 0.003 ms | 46.7x |
| &nbsp;&nbsp;&nbsp;↳ pair syn. abs. | 0.124 ms | 0.004 ms | 34.1x |
| &nbsp;&nbsp;&nbsp;↳ proton compton em. | 0.095 ms | 0.003 ms | 32.9x |
| &nbsp;&nbsp;&nbsp;↳ pion compton em. | 0.091 ms | 0.003 ms | 32.3x |
| &nbsp;&nbsp;&nbsp;↳ pi0 decay | 0.090 ms | 0.003 ms | 30.4x |
| &nbsp;&nbsp;&nbsp;↳ pair annihil. | 0.081 ms | 0.001 ms | 59.8x |
| &nbsp;&nbsp;&nbsp;↳ pair compton abs. | 0.046 ms | 0.002 ms | 23.2x |
| &nbsp;&nbsp;&nbsp;↳ photo-pion loss | 0.042 ms | 0.001 ms | 35.2x |
| &nbsp;&nbsp;&nbsp;↳ proton syn. em. | 0.040 ms | 0.001 ms | 29.4x |
| &nbsp;&nbsp;&nbsp;↳ pion syn. em. | 0.037 ms | 0.002 ms | 23.2x |
| &nbsp;&nbsp;&nbsp;↳ muon syn. em. | 0.036 ms | 0.002 ms | 20.0x |
| calc. coeff. pairs | 2.873 ms | 0.012 ms | 234.3x |
| evolve muon | 2.368 ms | 0.009 ms | 255.0x |
| evolve pairs | 1.460 ms | 0.016 ms | 91.3x |
| evolve pion | 1.246 ms | 0.010 ms | 123.7x |
| calc. coeff. proton/neutron | 0.550 ms | 0.009 ms | 59.8x |
| calc. coeff. neutrino | 0.442 ms | 0.005 ms | 84.7x |
| calc. coeff. pion | 0.300 ms | 0.005 ms | 58.5x |
| evolve proton | 0.165 ms | 0.011 ms | 15.6x |
| calc. coeff. muon | 0.118 ms | 0.002 ms | 58.0x |
| evolve photon | 0.109 ms | 0.006 ms | 17.9x |
| evolve neutrino | 0.047 ms | 0.004 ms | 12.9x |
| photons -> had. grid | 0.040 ms | 0.000 ms | 281.4x |
| (stages below 0.02 ms in both codes omitted) | | | |
| **a step** | **16.382 ms** | **0.113 ms** | **145.1x** |

On several threads, the stages of a step overlap. The profiler times each stage alone, so they add up to more than a step.
