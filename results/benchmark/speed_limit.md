Machine: Apple M5 (arm64, 10 logical CPUs), macOS 27.2.1.

| Peak rate of one core (billion per second) | Alone | With 4 cores busy |
|---|---|---|
| multiply-add, few values read | 30.50 | 30.06 |
| multiply-add, one value read | 24.10 | 23.24 |
| multiply-add, two values read | 12.71 | 12.44 |
| call of the C maths library | 0.64 | 0.62 |

**Evolution step**

| Scenario | am3_mojo, 1 thread: time | Limit | Time / limit | am3_mojo, 4 threads: time | Limit | Time / limit | am3_mojo + added processes, 1 thread: time | Limit | Time / limit | am3_mojo + added processes, 4 threads: time | Limit | Time / limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blazar_simple | 0.153 ms | 0.066 ms | 2.3x | 0.085 ms | 0.017 ms | 5.0x | 0.746 ms | 0.352 ms | 2.1x | 0.287 ms | 0.090 ms | 3.2x |
| leptohadronic_all | 0.231 ms | 0.104 ms | 2.2x | 0.113 ms | 0.027 ms | 4.3x | 1.005 ms | 0.461 ms | 2.2x | 0.402 ms | 0.118 ms | 3.4x |
| ssc_external | 0.043 ms | 0.018 ms | 2.4x | 0.029 ms | 0.005 ms | 6.3x | 0.174 ms | 0.089 ms | 2.0x | 0.086 ms | 0.023 ms | 3.8x |
| exotic | 0.133 ms | 0.059 ms | 2.3x | 0.061 ms | 0.015 ms | 4.0x | 0.533 ms | 0.224 ms | 2.4x | 0.206 ms | 0.057 ms | 3.6x |

**Kernel set-up (`init_kernels`, `set_mag_field` and the first step)**

| Scenario | am3_mojo, 1 thread: time | Limit | Time / limit | am3_mojo, 4 threads: time | Limit | Time / limit | am3_mojo + added processes, 1 thread: time | Limit | Time / limit | am3_mojo + added processes, 4 threads: time | Limit | Time / limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blazar_simple | 62.45 ms | 27.11 ms | 2.3x | 22.14 ms | 7.00 ms | 3.2x | 541.38 ms | 113.44 ms | 4.8x | 180.85 ms | 29.12 ms | 6.2x |
| leptohadronic_all | 73.37 ms | 30.48 ms | 2.4x | 29.13 ms | 7.87 ms | 3.7x | 623.61 ms | 133.21 ms | 4.7x | 220.32 ms | 34.22 ms | 6.4x |
| ssc_external | 29.39 ms | 13.56 ms | 2.2x | 10.07 ms | 3.50 ms | 2.9x | 333.20 ms | 71.59 ms | 4.7x | 97.42 ms | 18.35 ms | 5.3x |
| exotic | 282.05 ms | 53.00 ms | 5.3x | 78.16 ms | 13.68 ms | 5.7x | 607.88 ms | 105.68 ms | 5.8x | 192.92 ms | 27.16 ms | 7.1x |

**Peak memory**

| Scenario | am3_mojo, 1 thread: peak | Limit | Peak / limit | am3_mojo, 4 threads: peak | Limit | Peak / limit | am3_mojo + added processes, 1 thread: peak | Limit | Peak / limit | am3_mojo + added processes, 4 threads: peak | Limit | Peak / limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blazar_simple | 61.03 MB | 15.42 MB | 4.0x | 62.57 MB | 16.37 MB | 3.8x | 108.77 MB | 46.26 MB | 2.4x | 113.90 MB | 48.01 MB | 2.4x |
| leptohadronic_all | 65.45 MB | 19.66 MB | 3.3x | 66.99 MB | 20.82 MB | 3.2x | 125.65 MB | 64.62 MB | 1.9x | 131.12 MB | 66.16 MB | 2.0x |
| ssc_external | 57.84 MB | 9.48 MB | 6.1x | 57.70 MB | 9.48 MB | 6.1x | 89.21 MB | 24.21 MB | 3.7x | 90.95 MB | 26.13 MB | 3.5x |
| exotic | 64.08 MB | 12.74 MB | 5.0x | 64.95 MB | 13.13 MB | 4.9x | 88.11 MB | 29.56 MB | 3.0x | 90.18 MB | 31.83 MB | 2.8x |

Limit of a time: the counted arithmetic at the peak rates of the cores in use. Limit of the memory: what a simulation holds when its run ends. A process with the module and no simulation takes 42.0–42.4 MB. Ratios: 1 is the best.
