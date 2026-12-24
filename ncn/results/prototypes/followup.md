# Exploratory follow-up

These blocks informed the switch. All three seed offsets are averaged per block.
All 168 adjusted and release prediction hashes matched at cap 32. Intervals are descriptive 95%.

## 640 labels

| Method | Accuracy 32 | Accuracy 128 | Live at 128 |
|---|---:|---:|---:|
| bank | 65.698 | 67.833 | 91.14 |
| current | 65.830 | 67.596 | 81.94 |
| frozen | 66.096 | 67.796 | 84.44 |
| labels | 66.148 | 67.870 | 83.27 |
| adjust | 66.343 | 67.395 | 80.46 |
| release | 66.343 | 67.534 | 73.06 |
| ramp | 66.052 | 67.639 | 84.99 |

| Change | At 32 | At 128 |
|---|---:|---:|
| release minus bank | +0.645 [+0.139, +1.182] | -0.299 [-0.713, +0.090] |
| release minus adjust | +0.000 [+0.000, +0.000] | +0.139 [-0.198, +0.460] |
| release minus current | +0.512 [+0.006, +0.991] | -0.062 [-0.500, +0.374] |
| release minus frozen | +0.247 [-0.309, +0.784] | -0.262 [-0.630, +0.096] |
| release minus labels | +0.194 [-0.238, +0.608] | -0.336 [-0.719, +0.037] |
| ramp minus bank | +0.355 [-0.130, +0.824] | -0.194 [-0.488, +0.090] |
| ramp minus adjust | -0.290 [-0.781, +0.238] | +0.244 [-0.191, +0.642] |
| ramp minus current | +0.222 [-0.145, +0.608] | +0.043 [-0.352, +0.401] |
| ramp minus frozen | -0.043 [-0.324, +0.241] | -0.157 [-0.522, +0.219] |
| ramp minus labels | -0.096 [-0.414, +0.238] | -0.231 [-0.664, +0.194] |

## 80 labels

| Method | Accuracy 32 | Accuracy 128 | Live at 128 |
|---|---:|---:|---:|
| bank | 55.549 | 57.809 | 90.73 |
| current | 57.278 | 57.543 | 85.50 |
| frozen | 57.130 | 57.673 | 89.67 |
| labels | 57.130 | 57.673 | 89.67 |
| adjust | 57.451 | 57.127 | 71.95 |
| release | 57.451 | 57.608 | 71.54 |
| ramp | 57.062 | 58.312 | 88.59 |

| Change | At 32 | At 128 |
|---|---:|---:|
| release minus bank | +1.901 [+0.960, +2.812] | -0.201 [-0.864, +0.426] |
| release minus adjust | +0.000 [+0.000, +0.000] | +0.481 [+0.111, +0.836] |
| release minus current | +0.173 [-0.438, +0.762] | +0.065 [-0.586, +0.707] |
| release minus frozen | +0.321 [-0.432, +1.102] | -0.065 [-0.667, +0.559] |
| release minus labels | +0.321 [-0.432, +1.102] | -0.065 [-0.667, +0.559] |
| ramp minus bank | +1.512 [+0.914, +2.142] | +0.503 [+0.046, +0.935] |
| ramp minus adjust | -0.389 [-1.096, +0.330] | +1.185 [+0.333, +1.914] |
| ramp minus current | -0.216 [-0.654, +0.265] | +0.769 [+0.383, +1.160] |
| ramp minus frozen | -0.068 [-0.562, +0.395] | +0.639 [+0.222, +1.108] |
| ramp minus labels | -0.068 [-0.562, +0.395] | +0.639 [+0.222, +1.108] |
