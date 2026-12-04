# WealthPilot AI — Empirical Benchmark Results

## Environment
- Python: 3.14.6
- Platform: Windows-11-10.0.26300-SP0
- Logical CPUs: 16

## Results

| Case | Accounts | Months | Workers | Runtime (s) | Throughput (acct-mo/s) | p50 (ms) | p95 (ms) | p99 (ms) | Peak Mem (MB) | Rejection Rate | Breaches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| baseline_seq_50x24_seed42 | 50 | 24 | 1 | 3.769 | 318.38 | 2.73 | 4.81 | 5.35 | 122.56 | 0.00% | 0 |
| concurrent_4w_50x24_seed42 | 50 | 24 | 4 | 4.344 | 276.25 | 11.13 | 23.05 | 25.04 | 126.27 | 0.00% | 0 |
| seed_stress_50x24_seed101 | 50 | 24 | 1 | 3.580 | 335.23 | 2.58 | 4.64 | 5.13 | 124.05 | 0.00% | 0 |
| seed_stress_50x24_seed2026 | 50 | 24 | 1 | 4.050 | 296.31 | 2.94 | 4.95 | 5.39 | 124.16 | 0.00% | 0 |
| scale_10x24_seq | 10 | 24 | 1 | 0.743 | 322.94 | 2.65 | 4.69 | 5.01 | 124.28 | 0.00% | 0 |
| scale_25x24_seq | 25 | 24 | 1 | 1.857 | 323.15 | 2.67 | 4.74 | 5.20 | 124.30 | 0.00% | 0 |
| scale_100x24_seq | 100 | 24 | 1 | 7.403 | 324.17 | 2.69 | 4.75 | 5.16 | 138.89 | 0.00% | 0 |
