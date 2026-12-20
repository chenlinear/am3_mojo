Machine: Apple M5 (arm64, 10 logical CPUs), macOS 27.2.1.

| Peak rate of one core (billion per second) | Alone | With 4 cores busy |
|---|---|---|
| multiply-add, few values read | 30.46 | 29.53 |
| multiply-add, one value read | 24.07 | 23.09 |
| multiply-add, two values read | 12.65 | 12.31 |
| call of the C maths library | 0.64 | 0.61 |

**Evolution step**

| Scenario | am3_mojo, 1 thread: time | Limit | Time / limit | am3_mojo, 4 threads: time | Limit | Time / limit | am3_mojo + added processes, 1 thread: time | Limit | Time / limit | am3_mojo + added processes, 4 threads: time | Limit | Time / limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blazar_simple | 0.156 ms | 0.067 ms | 2.3x | 0.087 ms | 0.017 ms | 5.1x | 0.778 ms | 0.363 ms | 2.1x | 0.298 ms | 0.094 ms | 3.2x |
| leptohadronic_all | 0.234 ms | 0.104 ms | 2.3x | 0.116 ms | 0.027 ms | 4.3x | 1.108 ms | 0.505 ms | 2.2x | 0.446 ms | 0.131 ms | 3.4x |
| ssc_external | 0.043 ms | 0.018 ms | 2.4x | 0.029 ms | 0.005 ms | 6.2x | 0.174 ms | 0.089 ms | 2.0x | 0.086 ms | 0.023 ms | 3.7x |
| exotic | 0.135 ms | 0.059 ms | 2.3x | 0.062 ms | 0.015 ms | 4.1x | 0.584 ms | 0.245 ms | 2.4x | 0.228 ms | 0.063 ms | 3.6x |

**Kernel set-up (`init_kernels`, `set_mag_field` and the first step)**

| Scenario | am3_mojo, 1 thread: time | Limit | Time / limit | am3_mojo, 4 threads: time | Limit | Time / limit | am3_mojo + added processes, 1 thread: time | Limit | Time / limit | am3_mojo + added processes, 4 threads: time | Limit | Time / limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blazar_simple | 62.58 ms | 27.08 ms | 2.3x | 22.21 ms | 7.13 ms | 3.1x | 545.38 ms | 113.36 ms | 4.8x | 181.80 ms | 29.67 ms | 6.1x |
| leptohadronic_all | 73.67 ms | 30.45 ms | 2.4x | 29.21 ms | 8.02 ms | 3.6x | 623.51 ms | 133.14 ms | 4.7x | 221.03 ms | 34.88 ms | 6.3x |
| ssc_external | 29.41 ms | 13.55 ms | 2.2x | 10.13 ms | 3.57 ms | 2.8x | 333.77 ms | 71.57 ms | 4.7x | 98.26 ms | 18.69 ms | 5.3x |
| exotic | 282.44 ms | 52.92 ms | 5.3x | 78.24 ms | 13.94 ms | 5.6x | 608.86 ms | 105.60 ms | 5.8x | 193.26 ms | 27.68 ms | 7.0x |

**Peak memory**

| Scenario | am3_mojo, 1 thread: peak | Limit | Peak / limit | am3_mojo, 4 threads: peak | Limit | Peak / limit | am3_mojo + added processes, 1 thread: peak | Limit | Peak / limit | am3_mojo + added processes, 4 threads: peak | Limit | Peak / limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| blazar_simple | 62.83 MB | 16.67 MB | 3.8x | 64.00 MB | 17.91 MB | 3.6x | 110.87 MB | 48.40 MB | 2.3x | 115.79 MB | 50.27 MB | 2.3x |
| leptohadronic_all | 67.35 MB | 21.14 MB | 3.2x | 68.75 MB | 22.21 MB | 3.1x | 127.86 MB | 66.92 MB | 1.9x | 133.20 MB | 68.17 MB | 2.0x |
| ssc_external | 59.36 MB | 10.36 MB | 5.7x | 59.34 MB | 10.31 MB | 5.8x | 90.47 MB | 25.04 MB | 3.6x | 92.13 MB | 27.03 MB | 3.4x |
| exotic | 65.03 MB | 13.22 MB | 4.9x | 66.19 MB | 13.74 MB | 4.8x | 89.83 MB | 30.88 MB | 2.9x | 91.67 MB | 32.86 MB | 2.8x |

Limit of a time: the counted arithmetic at the peak rates of the cores in use. Limit of the memory: what a simulation holds when its run ends. A process with the module and no simulation takes 42.2–42.4 MB. Ratios: 1 is the best.
