# Initial versus current error measurements

Accuracy is in percent. Deltas are in percentage points. Datasets receive equal weight.
The interval level is 95% except for the two primary validation comparisons marked 97.5%.

## Development with normal growth

| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 72.375 | 73.299 | 73.580 | 0.4717 | 77.61 | 7.98 | 73.0 |
| anchor | 72.191 | 74.042 | 74.486 | 0.4622 | 83.35 | 10.52 | 91.0 |
| probe | 72.649 | 73.389 | 73.906 | 0.4683 | 79.22 | 7.79 | 84.8 |
| frozen | 72.660 | 73.830 | 74.115 | 0.4630 | 83.06 | 10.51 | 91.5 |
| within | 72.368 | 73.500 | 74.108 | 0.4615 | 82.57 | 9.81 | 93.1 |
| norm | 72.059 | 73.198 | 73.646 | 0.4746 | 79.88 | 8.46 | 93.1 |
| labels | 72.531 | 73.569 | 74.038 | 0.4633 | 82.06 | 10.40 | 92.6 |
| covariance | 69.479 | 72.090 | 73.201 | 0.5019 | 94.85 | 10.82 | 69.6 |
| initial_angle | 72.615 | 73.681 | 74.229 | 0.4675 | 82.31 | 9.90 | 86.1 |
| initial_axis | 72.354 | 73.476 | 74.080 | 0.4600 | 75.99 | 8.34 | 93.2 |
| stronger | 72.066 | 73.247 | 73.899 | 0.4681 | 82.07 | 9.15 | 79.6 |
| compensate | 72.517 | 73.719 | 74.295 | 0.4644 | 83.22 | 9.51 | 86.2 |
| gated | 72.587 | 73.497 | 74.149 | 0.4680 | 82.75 | 9.53 | 89.3 |

### Paired effects at 128

| Comparison | Accuracy change [interval] |
|---|---:|
| Freeze anchor | +0.557 [+0.233, +0.880] |
| Freeze probe | -0.023 [-0.250, +0.200] |
| Interaction | -0.698 [-1.208, -0.208] |
| frozen minus current | +0.535 [+0.146, +0.931] |
| anchor minus current | +0.906 [+0.483, +1.319] |
| anchor minus frozen | +0.372 [+0.028, +0.719] |
| probe minus current | +0.326 [-0.000, +0.653] |

## Development with fixed width

| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 72.378 | 73.378 | 74.205 | 0.4633 | 128.00 | 7.95 | 184.5 |
| anchor | 72.194 | 74.066 | 74.681 | 0.4555 | 128.00 | 10.45 | 182.8 |
| probe | 72.670 | 73.354 | 74.472 | 0.4599 | 128.00 | 7.67 | 184.5 |
| frozen | 72.618 | 73.861 | 74.753 | 0.4553 | 128.00 | 10.70 | 187.5 |

### Paired effects at 128

| Comparison | Accuracy change [interval] |
|---|---:|
| Freeze anchor | +0.378 [+0.076, +0.670] |
| Freeze probe | +0.170 [-0.078, +0.427] |
| Interaction | -0.194 [-0.670, +0.274] |
| frozen minus current | +0.549 [+0.139, +0.969] |
| anchor minus current | +0.476 [+0.062, +0.882] |
| anchor minus frozen | -0.073 [-0.479, +0.312] |
| probe minus current | +0.267 [-0.017, +0.559] |

## Validation with normal growth

| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 74.482 | 75.042 | 75.341 | 0.4523 | 76.86 | 8.20 | 82.6 |
| anchor | 73.987 | 75.130 | 75.596 | 0.4491 | 80.82 | 10.26 | 98.7 |
| probe | 73.969 | 74.833 | 75.055 | 0.4520 | 75.75 | 7.99 | 89.5 |
| frozen | 73.979 | 75.214 | 75.352 | 0.4472 | 82.50 | 10.44 | 102.9 |
| mispaired | 73.766 | 75.083 | 75.539 | 0.4503 | 80.93 | 9.81 | 102.2 |
| original | 74.047 | 74.083 | 74.013 | 0.4738 | 56.61 | 5.29 | 35.3 |

### Paired effects at 128

| Comparison | Accuracy change [interval] |
|---|---:|
| Freeze anchor | +0.276 [-0.112, +0.656] |
| Freeze probe | -0.266 [-0.677, +0.120] |
| Interaction | +0.042 [-0.586, +0.633] |
| frozen minus current | +0.010 [-0.497, +0.490] |
| anchor minus current (97.5%) | +0.255 [-0.185, +0.745] |
| anchor minus frozen (97.5%) | +0.245 [-0.326, +0.862] |
| probe minus current | -0.286 [-0.781, +0.188] |
| anchor minus mispaired | +0.057 [-0.438, +0.628] |

### Accuracy by setting at 128

| Dataset | Labels | current | anchor | probe | frozen | mispaired | original |
|---|---:|---:|---:|---:|---:|---:|---:|
| qmnist | 80 | 74.417 | 73.812 | 73.854 | 74.521 | 74.333 | 73.979 |
| qmnist | 640 | 88.646 | 88.958 | 88.000 | 88.542 | 88.562 | 85.792 |
| fashion | 80 | 68.500 | 69.083 | 68.500 | 66.250 | 69.000 | 68.333 |
| fashion | 640 | 77.833 | 77.250 | 77.583 | 77.000 | 76.833 | 75.750 |
| kmnist | 80 | 48.083 | 50.167 | 48.250 | 50.583 | 49.833 | 48.333 |
| kmnist | 640 | 66.583 | 67.750 | 66.000 | 66.250 | 66.417 | 63.417 |
| usps | 80 | 85.500 | 85.167 | 85.333 | 86.250 | 85.833 | 85.000 |
| usps | 640 | 93.167 | 92.583 | 92.917 | 93.417 | 93.500 | 91.500 |

## Validation with fixed width

| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 74.513 | 75.023 | 75.289 | 0.4435 | 128.00 | 8.14 | 152.9 |
| anchor | 73.956 | 74.979 | 75.786 | 0.4401 | 128.00 | 10.38 | 153.2 |
| probe | 73.958 | 74.742 | 75.581 | 0.4441 | 128.00 | 7.96 | 153.7 |
| frozen | 73.982 | 75.289 | 75.768 | 0.4408 | 128.00 | 10.51 | 153.4 |

### Paired effects at 128

| Comparison | Accuracy change [interval] |
|---|---:|
| Freeze anchor | +0.342 [-0.047, +0.721] |
| Freeze probe | +0.137 [-0.236, +0.487] |
| Interaction | -0.310 [-0.951, +0.401] |
| frozen minus current | +0.479 [-0.005, +0.953] |
| anchor minus current | +0.497 [+0.057, +0.945] |
| anchor minus frozen | +0.018 [-0.435, +0.484] |
| probe minus current | +0.292 [-0.227, +0.828] |

### Accuracy by setting at 128

| Dataset | Labels | current | anchor | probe | frozen |
|---|---:|---:|---:|---:|---:|
| qmnist | 80 | 74.458 | 74.708 | 74.333 | 75.146 |
| qmnist | 640 | 89.438 | 89.417 | 89.229 | 89.167 |
| fashion | 80 | 67.500 | 66.667 | 68.333 | 66.917 |
| fashion | 640 | 78.083 | 78.250 | 78.167 | 77.750 |
| kmnist | 80 | 46.917 | 50.583 | 49.250 | 50.000 |
| kmnist | 640 | 66.500 | 67.667 | 65.833 | 67.583 |
| usps | 80 | 85.500 | 85.833 | 85.750 | 85.417 |
| usps | 640 | 93.917 | 93.167 | 93.750 | 94.167 |

## Class requests in fixed-width development runs

Means over the births in each interval. Gain includes all twelve proposal slots.

| Method | Births | Matching mass | Matching energy | Effective examples | Initial cosine | Rotation sine | Residual RMS | Gain x 1000 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| current | 1-32 | 0.6201 | 0.8557 | 25.0017 | 0.8807 | 0.6896 | 0.1800 | 14.9668 |
| current | 33-64 | 0.5040 | 0.7526 | 23.9953 | 0.8233 | 0.7602 | 0.1254 | 1.8401 |
| current | 65-128 | 0.4813 | 0.7291 | 24.1584 | 0.8137 | 0.7700 | 0.0995 | 0.7109 |
| anchor | 1-32 | 0.8517 | 0.8672 | 24.6564 | 1.0000 | 0.7996 | 0.1832 | 14.6772 |
| anchor | 33-64 | 0.8517 | 0.7667 | 23.4073 | 1.0000 | 0.8918 | 0.1305 | 2.0335 |
| anchor | 65-128 | 0.8517 | 0.7313 | 23.8956 | 1.0000 | 0.8934 | 0.1015 | 0.8203 |
| probe | 1-32 | 0.6207 | 0.9532 | 32.7585 | 0.8847 | 0.6926 | 0.1801 | 14.8854 |
| probe | 33-64 | 0.5085 | 0.9532 | 32.7585 | 0.8329 | 0.7638 | 0.1270 | 1.7883 |
| probe | 65-128 | 0.4847 | 0.9532 | 32.7585 | 0.8162 | 0.7706 | 0.1021 | 0.6974 |
| frozen | 1-32 | 0.8517 | 0.9532 | 32.7585 | 1.0000 | 0.8009 | 0.1841 | 14.5100 |
| frozen | 33-64 | 0.8517 | 0.9532 | 32.7585 | 1.0000 | 0.8949 | 0.1341 | 1.9916 |
| frozen | 65-128 | 0.8517 | 0.9532 | 32.7585 | 1.0000 | 0.8957 | 0.1058 | 0.8382 |

## Validation decisions

- current = fail
- frozen = fail
- replace both = fail
