| Scenario | C++ AM3 (serial) | am3_mojo, 1 thread | am3_mojo, 4 threads | am3_mojo + added processes, 1 thread | am3_mojo + added processes, 4 threads | Speed-up over C++ (1 thread / 4 threads) |
|---|---|---|---|---|---|---|
| blazar_simple | 11.475 ms (16.18 s, 2.88 GB) | 0.156 ms (0.06 s, 0.07 GB) | 0.087 ms (0.02 s, 0.07 GB) | 0.779 ms (0.55 s, 0.13 GB) | 0.295 ms (0.18 s, 0.13 GB) | 73.4x / 132.2x |
| leptohadronic_all | 16.411 ms (16.90 s, 2.88 GB) | 0.234 ms (0.07 s, 0.07 GB) | 0.116 ms (0.03 s, 0.07 GB) | 1.120 ms (0.63 s, 0.14 GB) | 0.450 ms (0.22 s, 0.15 GB) | 70.0x / 141.3x |
| ssc_external | 2.971 ms (0.16 s, 2.07 GB) | 0.044 ms (0.03 s, 0.06 GB) | 0.029 ms (0.01 s, 0.06 GB) | 0.174 ms (0.33 s, 0.10 GB) | 0.086 ms (0.10 s, 0.10 GB) | 68.2x / 101.9x |
| exotic | 18.100 ms (2.39 s, 1.01 GB) | 0.136 ms (0.28 s, 0.07 GB) | 0.062 ms (0.08 s, 0.07 GB) | 0.586 ms (0.61 s, 0.10 GB) | 0.230 ms (0.19 s, 0.11 GB) | 132.9x / 292.8x |

ms per evolution step (set-up: init_kernels, set_mag_field before the steps and the first step; peak memory of one simulation); minimum of 3 runs in one fresh process per implementation and scenario.
