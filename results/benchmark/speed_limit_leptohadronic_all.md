| Stage | Time, 1 thread | Limit | Time / limit | Time, 4 threads | Limit | Time / limit |
|---|---|---|---|---|---|---|
| calc. coeff. photon | 0.078 ms | 0.038 ms | 2.1x | 0.036 ms | 0.010 ms | 3.6x |
| &nbsp;&nbsp;&nbsp;↳ pair compton em. | 0.045 ms | 0.024 ms | 1.9x | | | |
| &nbsp;&nbsp;&nbsp;↳ pair syn. em. | 0.010 ms | 0.005 ms | 2.0x | | | |
| evolve pairs | 0.020 ms | 0.008 ms | 2.3x | 0.016 ms | 0.002 ms | 7.5x |
| calc. coeff. pairs | 0.026 ms | 0.019 ms | 1.4x | 0.012 ms | 0.005 ms | 2.5x |
| evolve proton | 0.020 ms | 0.009 ms | 2.4x | 0.011 ms | 0.002 ms | 4.8x |
| evolve pion | 0.012 ms | 0.005 ms | 2.4x | 0.010 ms | 0.001 ms | 7.8x |
| evolve muon | 0.014 ms | 0.008 ms | 1.7x | 0.009 ms | 0.002 ms | 4.4x |
| calc. coeff. proton/neutron | 0.009 ms | 0.004 ms | 2.2x | 0.009 ms | 0.001 ms | 8.2x |
| evolve photon | 0.008 ms | 0.002 ms | 3.7x | 0.006 ms | 0.001 ms | 10.6x |
| calc. coeff. neutrino | 0.005 ms | 0.002 ms | 2.5x | 0.005 ms | 0.000 ms | 11.2x |
| calc. coeff. pion | 0.013 ms | 0.005 ms | 2.8x | 0.005 ms | 0.001 ms | 4.3x |
| (stages below 0.005 ms omitted) | | | | | | |
| **a step** | **0.231 ms** | **0.104 ms** | **2.2x** | **0.113 ms** | **0.027 ms** | **4.3x** |

On several threads, the stages of a step overlap. The profiler times each stage alone, so they add up to more than a step.
