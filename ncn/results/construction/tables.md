# Construction study measurements

Equal dataset weights. Accuracies are percentages. Intervals are paired 95% block bootstrap intervals.

## Fresh images with stopping and pruning

| Rule | 16 | 32 | 64 | 128 | Score error at 128 | Live | Training % | Median fit ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 70.98 | 71.75 | 71.87 | 71.87 | 0.4947 | 60.50 | 93.95 | 41.2 |
| rotated | 71.10 | 72.38 | 73.30 | 73.58 | 0.4717 | 77.61 | 96.10 | 74.1 |
| mispaired | 66.58 | 70.52 | 72.62 | 74.26 | 0.4798 | 92.79 | 95.80 | 113.1 |
| frozen | 70.62 | 72.66 | 73.83 | 74.11 | 0.4630 | 83.06 | 96.34 | 94.2 |
| late_mispaired | 71.10 | 72.38 | 73.61 | 73.99 | 0.4718 | 78.28 | 95.81 | 91.1 |
| shuffled | 66.57 | 70.19 | 72.57 | 73.51 | 0.4859 | 91.50 | 95.55 | 69.9 |
| covariance | 65.68 | 69.48 | 72.09 | 73.20 | 0.5019 | 94.85 | 96.01 | 71.8 |
| switch | 70.98 | 71.75 | 72.96 | 73.53 | 0.4740 | 78.81 | 95.43 | 68.6 |

### Rotation minus control in percentage points

| Control | Cap 32 | Cap 128 | 128 wins / ties / losses |
|---|---:|---:|---:|
| original | +0.622 [+0.288, +0.969] | +1.712 [+1.375, +2.066] | 50 / 1 / 9 |
| mispaired | +1.854 [+1.486, +2.215] | -0.677 [-1.080, -0.288] | 25 / 5 / 30 |
| frozen | -0.285 [-0.747, +0.208] | -0.535 [-0.931, -0.146] | 19 / 7 / 34 |
| late_mispaired | +0.000 [+0.000, +0.000] | -0.413 [-0.826, +0.017] | 29 / 1 / 30 |
| shuffled | +2.188 [+1.795, +2.573] | +0.066 [-0.382, +0.524] | 34 / 2 / 24 |
| covariance | +2.896 [+2.438, +3.354] | +0.378 [-0.038, +0.792] | 36 / 2 / 22 |
| switch | +0.622 [+0.288, +0.969] | +0.045 [-0.417, +0.503] | 33 / 1 / 26 |

## Equal width on fresh images

| Rule | Accuracy | Late correlation | Close matches % | Participation |
|---|---:|---:|---:|---:|
| original | 72.56 | 0.8776 | 33.13 | 4.82 |
| rotated | 74.20 | 0.7700 | 3.13 | 7.95 |

Reduction in nearest correlation +0.108 [+0.104, +0.112]

Accuracy change in points +1.646 [+1.257, +2.045]

## Fresh accuracy at cap 32

| Dataset | Labels | original | rotated | mispaired | frozen | late_mispaired | shuffled | covariance | switch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qmnist | 80 | 72.67 | 72.77 | 70.23 | 72.98 | 72.77 | 69.46 | 67.21 | 72.67 |
| qmnist | 640 | 85.25 | 86.06 | 83.35 | 86.31 | 86.06 | 83.40 | 83.65 | 85.25 |
| fashion | 80 | 65.12 | 66.54 | 65.08 | 66.25 | 66.54 | 63.96 | 63.62 | 65.12 |
| fashion | 640 | 73.50 | 74.17 | 73.62 | 74.29 | 74.17 | 74.12 | 73.62 | 73.50 |
| kmnist | 80 | 59.42 | 60.00 | 58.94 | 60.67 | 60.00 | 57.79 | 55.88 | 59.42 |
| kmnist | 640 | 74.56 | 74.71 | 71.90 | 75.46 | 74.71 | 72.40 | 72.90 | 74.56 |
| **Mean** | Both | 71.75 | 72.38 | 70.52 | 72.66 | 72.38 | 70.19 | 69.48 | 71.75 |

Rotated minus original +0.622 [+0.288, +0.969]

## Fresh accuracy at cap 128

| Dataset | Labels | original | rotated | mispaired | frozen | late_mispaired | shuffled | covariance | switch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qmnist | 80 | 72.10 | 73.04 | 74.79 | 73.83 | 73.73 | 72.77 | 71.56 | 73.85 |
| qmnist | 640 | 85.81 | 88.48 | 88.21 | 88.88 | 88.33 | 87.79 | 88.44 | 87.27 |
| fashion | 80 | 66.21 | 66.46 | 66.08 | 65.88 | 66.62 | 65.88 | 65.21 | 66.38 |
| fashion | 640 | 73.67 | 75.00 | 75.25 | 75.58 | 76.12 | 74.83 | 75.25 | 74.58 |
| kmnist | 80 | 58.02 | 59.85 | 62.08 | 60.94 | 61.15 | 60.94 | 59.56 | 60.77 |
| kmnist | 640 | 75.40 | 78.65 | 79.12 | 79.58 | 78.00 | 78.88 | 79.19 | 78.35 |
| **Mean** | Both | 71.87 | 73.58 | 74.26 | 74.11 | 73.99 | 73.51 | 73.20 | 73.53 |

Rotated minus original +1.712 [+1.375, +2.066]

## Replay accuracy at cap 32

| Dataset | Labels | original | rotated |
|---|---:|---:|---:|
| mnist | 80 | 73.00 | 73.51 |
| mnist | 640 | 85.44 | 86.26 |
| fashion | 80 | 68.47 | 68.13 |
| fashion | 640 | 75.82 | 76.21 |
| kmnist | 80 | 60.79 | 60.95 |
| kmnist | 640 | 74.41 | 75.31 |
| **Mean** | Both | 72.99 | 73.40 |

Rotated minus original +0.409 [+0.227, +0.587]

## Replay accuracy at cap 128

| Dataset | Labels | original | rotated |
|---|---:|---:|---:|
| mnist | 80 | 73.23 | 74.02 |
| mnist | 640 | 86.34 | 88.71 |
| fashion | 80 | 69.15 | 68.80 |
| fashion | 640 | 76.18 | 77.25 |
| kmnist | 80 | 59.77 | 61.24 |
| kmnist | 640 | 75.39 | 78.59 |
| **Mean** | Both | 73.34 | 74.77 |

Rotated minus original +1.425 [+1.234, +1.616]

## Decisions

- distinct = pass
- accuracy = pass
- assignment = fail
- feedback = fail
