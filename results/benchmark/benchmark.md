| Scenario | C++ AM3 (serial) | am3_mojo, 1 thread | am3_mojo, 4 threads | am3_mojo + added processes, 1 thread | am3_mojo + added processes, 4 threads | Speed-up over C++ (1 thread / 4 threads) |
|---|---|---|---|---|---|---|
| blazar_simple | 11.573 ms (16.29 s, 2.88 GB) | 0.154 ms (0.06 s, 0.06 GB) | 0.084 ms (0.02 s, 0.07 GB) | 0.744 ms (0.54 s, 0.12 GB) | 0.285 ms (0.18 s, 0.13 GB) | 75.2x / 137.8x |
| leptohadronic_all | 16.287 ms (16.89 s, 2.88 GB) | 0.231 ms (0.07 s, 0.07 GB) | 0.114 ms (0.03 s, 0.07 GB) | 1.004 ms (0.62 s, 0.14 GB) | 0.399 ms (0.22 s, 0.14 GB) | 70.5x / 143.2x |
| ssc_external | 2.952 ms (0.15 s, 2.07 GB) | 0.043 ms (0.03 s, 0.06 GB) | 0.029 ms (0.01 s, 0.06 GB) | 0.174 ms (0.33 s, 0.10 GB) | 0.085 ms (0.10 s, 0.11 GB) | 68.5x / 102.0x |
| exotic | 17.750 ms (2.39 s, 1.01 GB) | 0.133 ms (0.28 s, 0.07 GB) | 0.060 ms (0.08 s, 0.07 GB) | 0.534 ms (0.60 s, 0.10 GB) | 0.206 ms (0.19 s, 0.11 GB) | 133.7x / 293.7x |

ms per evolution step (set-up: init_kernels, set_mag_field before the steps and the first step; peak memory of one simulation); minimum of 3 runs in one fresh process per implementation and scenario.
