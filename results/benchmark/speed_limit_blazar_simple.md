| Stage | Time, 1 thread | Limit | Time / limit | Time, 4 threads | Limit | Time / limit |
|---|---|---|---|---|---|---|
| calc. coeff. photon | 0.053 ms | 0.025 ms | 2.1x | 0.026 ms | 0.007 ms | 4.0x |
| &nbsp;&nbsp;&nbsp;↳ pair compton em. | 0.036 ms | 0.019 ms | 1.9x | | | |
| &nbsp;&nbsp;&nbsp;↳ pair syn. em. | 0.005 ms | 0.002 ms | 2.3x | | | |
| evolve pairs | 0.020 ms | 0.010 ms | 2.0x | 0.017 ms | 0.003 ms | 6.7x |
| calc. coeff. pairs | 0.023 ms | 0.017 ms | 1.4x | 0.011 ms | 0.004 ms | 2.4x |
| calc. coeff. proton/neutron | 0.008 ms | 0.004 ms | 2.0x | 0.009 ms | 0.001 ms | 8.0x |
| evolve photon | 0.009 ms | 0.001 ms | 6.8x | 0.008 ms | 0.000 ms | 23.1x |
| evolve proton | 0.011 ms | 0.004 ms | 2.6x | 0.007 ms | 0.001 ms | 6.9x |
| (stages below 0.005 ms omitted) | | | | | | |
| **a step** | **0.156 ms** | **0.067 ms** | **2.3x** | **0.087 ms** | **0.017 ms** | **5.1x** |

On several threads, the stages of a step overlap. The profiler times each stage alone, so they add up to more than a step.
