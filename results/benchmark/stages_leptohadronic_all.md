| Stage | C++ AM3 (serial) | am3_mojo, 4 threads | Speed-up |
|---|---|---|---|
| calc. coeff. photon | 6.659 ms | 0.038 ms | 177.0x |
| &nbsp;&nbsp;&nbsp;↳ pair compton em. | 5.040 ms | 0.018 ms | 288.0x |
| &nbsp;&nbsp;&nbsp;↳ pair syn. em. | 0.794 ms | 0.011 ms | 70.0x |
| &nbsp;&nbsp;&nbsp;↳ muon compton em. | 0.136 ms | 0.003 ms | 47.2x |
| &nbsp;&nbsp;&nbsp;↳ pair syn. abs. | 0.125 ms | 0.004 ms | 33.4x |
| &nbsp;&nbsp;&nbsp;↳ proton compton em. | 0.097 ms | 0.003 ms | 33.4x |
| &nbsp;&nbsp;&nbsp;↳ pion compton em. | 0.093 ms | 0.003 ms | 32.3x |
| &nbsp;&nbsp;&nbsp;↳ pi0 decay | 0.091 ms | 0.003 ms | 28.4x |
| &nbsp;&nbsp;&nbsp;↳ pair annihil. | 0.082 ms | 0.001 ms | 59.5x |
| &nbsp;&nbsp;&nbsp;↳ pair compton abs. | 0.046 ms | 0.002 ms | 22.6x |
| &nbsp;&nbsp;&nbsp;↳ photo-pion loss | 0.042 ms | 0.001 ms | 35.5x |
| &nbsp;&nbsp;&nbsp;↳ proton syn. em. | 0.040 ms | 0.001 ms | 28.7x |
| &nbsp;&nbsp;&nbsp;↳ pion syn. em. | 0.037 ms | 0.002 ms | 21.2x |
| &nbsp;&nbsp;&nbsp;↳ muon syn. em. | 0.036 ms | 0.002 ms | 20.9x |
| calc. coeff. pairs | 2.904 ms | 0.012 ms | 240.1x |
| evolve muon | 2.378 ms | 0.009 ms | 254.6x |
| evolve pairs | 1.467 ms | 0.016 ms | 90.4x |
| evolve pion | 1.253 ms | 0.010 ms | 123.1x |
| calc. coeff. proton/neutron | 0.552 ms | 0.009 ms | 60.7x |
| calc. coeff. neutrino | 0.437 ms | 0.005 ms | 82.7x |
| calc. coeff. pion | 0.224 ms | 0.005 ms | 43.4x |
| evolve proton | 0.167 ms | 0.011 ms | 15.6x |
| calc. coeff. muon | 0.121 ms | 0.002 ms | 61.3x |
| evolve photon | 0.108 ms | 0.008 ms | 14.2x |
| evolve neutrino | 0.047 ms | 0.004 ms | 12.7x |
| photons -> had. grid | 0.039 ms | 0.000 ms | 226.8x |
| (stages below 0.02 ms in both codes omitted) | | | |
| **a step** | **16.538 ms** | **0.121 ms** | **136.6x** |

On several threads, the stages of a step overlap. The profiler times each stage alone, so they add up to more than a step.
