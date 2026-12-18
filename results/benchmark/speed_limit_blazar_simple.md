| Stage | Time, 1 thread | Limit | Time / limit | Time, 4 threads | Limit | Time / limit |
|---|---|---|---|---|---|---|
| calc. coeff. photon | 0.052 ms | 0.025 ms | 2.1x | 0.025 ms | 0.006 ms | 3.9x |
| &nbsp;&nbsp;&nbsp;↳ pair compton em. | 0.035 ms | 0.019 ms | 1.9x | | | |
| evolve pairs | 0.020 ms | 0.010 ms | 2.0x | 0.017 ms | 0.003 ms | 6.8x |
| calc. coeff. pairs | 0.023 ms | 0.017 ms | 1.4x | 0.011 ms | 0.004 ms | 2.4x |
| calc. coeff. proton/neutron | 0.008 ms | 0.004 ms | 2.0x | 0.008 ms | 0.001 ms | 7.9x |
| evolve proton | 0.011 ms | 0.004 ms | 2.6x | 0.007 ms | 0.001 ms | 6.8x |
| evolve photon | 0.008 ms | 0.001 ms | 6.1x | 0.007 ms | 0.000 ms | 19.4x |
| (stages below 0.005 ms omitted) | | | | | | |
| **a step** | **0.153 ms** | **0.066 ms** | **2.3x** | **0.085 ms** | **0.017 ms** | **5.0x** |

On several threads, the stages of a step overlap. The profiler times each stage alone, so they add up to more than a step.
