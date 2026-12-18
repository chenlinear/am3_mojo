| Stage | Time, 1 thread | Limit | Time / limit | Time, 4 threads | Limit | Time / limit |
|---|---|---|---|---|---|---|
| calc. coeff. photon | 0.042 ms | 0.018 ms | 2.3x | 0.020 ms | 0.005 ms | 4.2x |
| &nbsp;&nbsp;&nbsp;↳ pair compton em. | 0.027 ms | 0.013 ms | 2.0x | | | |
| calc. coeff. pairs | 0.034 ms | 0.019 ms | 1.8x | 0.018 ms | 0.005 ms | 3.7x |
| evolve pairs | 0.014 ms | 0.011 ms | 1.3x | 0.010 ms | 0.003 ms | 3.7x |
| evolve photon | 0.006 ms | 0.001 ms | 4.4x | 0.004 ms | 0.000 ms | 13.9x |
| evolve proton | 0.009 ms | 0.004 ms | 2.5x | 0.004 ms | 0.001 ms | 4.6x |
| (stages below 0.005 ms omitted) | | | | | | |
| **a step** | **0.133 ms** | **0.059 ms** | **2.3x** | **0.061 ms** | **0.015 ms** | **4.0x** |

On several threads, the stages of a step overlap. The profiler times each stage alone, so they add up to more than a step.
