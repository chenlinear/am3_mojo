| Stage | Time, 1 thread | Limit | Time / limit | Time, 4 threads | Limit | Time / limit |
|---|---|---|---|---|---|---|
| calc. coeff. photon | 0.025 ms | 0.012 ms | 2.2x | 0.011 ms | 0.003 ms | 3.8x |
| &nbsp;&nbsp;&nbsp;↳ pair compton em. | 0.020 ms | 0.010 ms | 2.0x | | | |
| evolve pairs | 0.010 ms | 0.006 ms | 1.8x | 0.010 ms | 0.001 ms | 6.9x |
| (stages below 0.005 ms omitted) | | | | | | |
| **a step** | **0.043 ms** | **0.018 ms** | **2.4x** | **0.029 ms** | **0.005 ms** | **6.2x** |

On several threads, the stages of a step overlap. The profiler times each stage alone, so they add up to more than a step.
