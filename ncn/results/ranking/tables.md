# Ranking study measurements

Accuracy is in percent and changes are in percentage points. All datasets receive equal weight.
Each paired interval is descriptive 95%. The separate one-sided bounds govern the primary decisions.

Earlier baseline predictions matched in 360/360 checks. At 80 labels, centered labels and frozen predictions matched in 315/315 new and 90/90 earlier cases.

## Primary comparisons at 640 labels and 128 allowed rounds

| Proposal minus baseline | Difference [95% interval] | Lower bound | Worst dataset | Within 0.50 |
|---|---:|---:|---:|---|
| labels minus current | -0.050 [-0.344, +0.239] | -0.408 | -0.356 | pass |
| labels minus frozen | -0.080 [-0.354, +0.209] | -0.407 | -0.244 | pass |
| bank minus current | -0.091 [-0.407, +0.222] | -0.474 | -0.600 | pass |
| bank minus frozen | -0.120 [-0.389, +0.144] | -0.447 | -0.244 | pass |
| images minus current | -0.059 [-0.419, +0.319] | -0.493 | -0.867 | pass |
| images minus frozen | -0.089 [-0.391, +0.215] | -0.454 | -0.344 | pass |

Bounds use the 0.05/6 quantile. A pass against both baselines is required. A worst dataset below -1.00 is a separate caution. Deficit marks a descriptive interval wholly below -0.50.

### Exploratory check of bootstrap precision

After observing a bound close to -0.50, we repeated the calculation with 1,000,000 draws and seed 70419. The prespecified 20,000-draw decisions above are unchanged by definition.

| Proposal minus baseline | Recomputed lower bound |
|---|---:|
| labels minus current | -0.4093 |
| labels minus frozen | -0.4037 |
| bank minus current | -0.4741 |
| bank minus frozen | -0.4444 |
| images minus current | -0.4944 |
| images minus frozen | -0.4500 |

## New tasks with 640 labels

| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms | 50 ms | Rounds in 50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 68.317 | 69.346 | 69.559 | 0.4725 | 76.406 | 9.084 | 130.489 | 68.796 | 40.961 |
| frozen | 68.167 | 69.376 | 69.589 | 0.4730 | 80.056 | 11.181 | 148.993 | 68.611 | 40.883 |
| labels | 67.907 | 69.100 | 69.509 | 0.4715 | 76.717 | 10.888 | 141.326 | 68.413 | 40.811 |
| bank | 67.383 | 69.031 | 69.469 | 0.4784 | 88.611 | 11.788 | 158.498 | 68.183 | 42.844 |
| images | 66.535 | 68.513 | 69.500 | 0.4804 | 91.544 | 11.148 | 136.731 | 67.948 | 52.767 |

| Dataset at 128 | current | frozen | labels | bank | images |
|---|---:|---:|---:|---:|---:|
| optdigits | 93.333 | 93.911 | 93.667 | 93.667 | 94.267 |
| pendigits | 88.778 | 88.189 | 88.422 | 88.178 | 87.911 |
| cifar10 | 26.567 | 26.667 | 26.439 | 26.561 | 26.322 |

| Change | At 128 | At 50 ms |
|---|---:|---:|
| labels minus current | -0.050 [-0.344, +0.239] | -0.383 [-0.626, -0.128] |
| labels minus frozen | -0.080 [-0.354, +0.209] | -0.198 [-0.511, +0.126] |
| bank minus current | -0.091 [-0.407, +0.222] | -0.613 [-0.861, -0.363] |
| bank minus frozen | -0.120 [-0.389, +0.144] | -0.428 [-0.739, -0.106] |
| images minus current | -0.059 [-0.419, +0.319] | -0.848 [-1.220, -0.478] |
| images minus frozen | -0.089 [-0.391, +0.215] | -0.663 [-1.028, -0.285] |
| bank minus labels | -0.041 [-0.346, +0.244] | -0.230 [-0.489, +0.022] |
| bank minus images | -0.031 [-0.398, +0.315] | +0.235 [-0.137, +0.606] |

## New tasks with 80 labels

| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms | 50 ms | Rounds in 50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 60.087 | 60.044 | 59.996 | 0.6992 | 80.083 | 9.813 | 68.755 | 60.096 | 70.317 |
| frozen | 60.063 | 60.085 | 59.983 | 0.6831 | 83.339 | 11.445 | 75.743 | 59.887 | 72.983 |
| labels | 60.063 | 60.085 | 59.983 | 0.6831 | 83.339 | 11.445 | 75.951 | 59.948 | 72.828 |
| bank | 58.170 | 59.765 | 59.848 | 0.6824 | 85.817 | 11.685 | 69.924 | 60.011 | 81.294 |
| images | 57.131 | 58.246 | 59.324 | 0.7570 | 95.944 | 11.084 | 59.880 | 58.991 | 101.994 |

| Dataset at 128 | current | frozen | labels | bank | images |
|---|---:|---:|---:|---:|---:|
| optdigits | 87.044 | 87.022 | 87.022 | 87.267 | 87.533 |
| pendigits | 73.533 | 73.622 | 73.622 | 72.678 | 72.067 |
| cifar10 | 19.411 | 19.306 | 19.306 | 19.600 | 18.372 |

| Change | At 128 | At 50 ms |
|---|---:|---:|
| labels minus current | -0.013 [-0.343, +0.343] | -0.148 [-0.583, +0.278] |
| labels minus frozen | +0.000 [+0.000, +0.000] | +0.061 [-0.031, +0.161] |
| bank minus current | -0.148 [-0.441, +0.144] | -0.085 [-0.444, +0.278] |
| bank minus frozen | -0.135 [-0.430, +0.139] | +0.124 [-0.209, +0.461] |
| images minus current | -0.672 [-1.122, -0.191] | -1.106 [-1.522, -0.683] |
| images minus frozen | -0.659 [-1.141, -0.154] | -0.896 [-1.356, -0.457] |
| bank minus labels | -0.135 [-0.430, +0.139] | +0.063 [-0.307, +0.435] |
| bank minus images | +0.524 [-0.037, +1.037] | +1.020 [+0.556, +1.467] |

## Earlier validation blocks with 640 labels

| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms | 50 ms | Rounds in 50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 79.188 | 80.755 | 81.557 | 0.3678 | 76.083 | 8.068 | 134.948 | 79.474 | 41.083 |
| frozen | 79.141 | 80.708 | 81.302 | 0.3623 | 81.375 | 10.599 | 152.506 | 79.708 | 41.188 |
| labels | 78.714 | 80.786 | 81.693 | 0.3618 | 78.979 | 10.310 | 143.412 | 79.495 | 41.229 |
| bank | 78.312 | 80.464 | 81.365 | 0.3631 | 82.771 | 10.988 | 146.630 | 79.245 | 43.312 |
| images | 77.521 | 79.984 | 81.333 | 0.3727 | 89.333 | 10.414 | 126.250 | 79.130 | 53.188 |

| Dataset at 128 | current | frozen | labels | bank | images |
|---|---:|---:|---:|---:|---:|
| qmnist | 88.646 | 88.542 | 88.854 | 88.792 | 88.333 |
| fashion | 77.833 | 77.000 | 77.750 | 77.250 | 76.333 |
| kmnist | 66.583 | 66.250 | 66.583 | 66.083 | 67.333 |
| usps | 93.167 | 93.417 | 93.583 | 93.333 | 93.333 |

| Change | At 128 | At 50 ms |
|---|---:|---:|
| labels minus current | +0.135 [-0.359, +0.651] | +0.021 [-0.594, +0.651] |
| labels minus frozen | +0.391 [-0.219, +1.005] | -0.214 [-0.792, +0.354] |
| bank minus current | -0.193 [-1.198, +0.703] | -0.229 [-0.906, +0.458] |
| bank minus frozen | +0.063 [-0.776, +0.818] | -0.464 [-1.021, +0.099] |
| images minus current | -0.224 [-0.812, +0.333] | -0.344 [-1.016, +0.302] |
| images minus frozen | +0.031 [-0.661, +0.734] | -0.578 [-1.260, +0.099] |
| bank minus labels | -0.328 [-1.479, +0.729] | -0.250 [-0.885, +0.344] |
| bank minus images | +0.031 [-1.234, +1.094] | +0.115 [-0.828, +1.057] |

## Earlier validation blocks with 80 labels

| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms | 50 ms | Rounds in 50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 69.776 | 69.328 | 69.125 | 0.5368 | 77.646 | 8.341 | 66.840 | 69.385 | 74.229 |
| frozen | 68.818 | 69.719 | 69.401 | 0.5321 | 83.625 | 10.286 | 82.020 | 69.604 | 74.500 |
| labels | 68.818 | 69.719 | 69.401 | 0.5321 | 83.625 | 10.286 | 82.133 | 69.651 | 74.688 |
| bank | 66.802 | 68.797 | 69.750 | 0.5288 | 84.938 | 10.724 | 72.923 | 69.630 | 84.208 |
| images | 64.557 | 66.344 | 68.120 | 0.5883 | 94.500 | 10.797 | 62.225 | 67.828 | 102.625 |

| Dataset at 128 | current | frozen | labels | bank | images |
|---|---:|---:|---:|---:|---:|
| qmnist | 74.417 | 74.521 | 74.521 | 74.750 | 72.729 |
| fashion | 68.500 | 66.250 | 66.250 | 68.333 | 66.583 |
| kmnist | 48.083 | 50.583 | 50.583 | 50.000 | 49.250 |
| usps | 85.500 | 86.250 | 86.250 | 85.917 | 83.917 |

| Change | At 128 | At 50 ms |
|---|---:|---:|
| labels minus current | +0.276 [-0.693, +1.234] | +0.266 [-0.641, +1.151] |
| labels minus frozen | +0.000 [+0.000, +0.000] | +0.047 [-0.036, +0.141] |
| bank minus current | +0.625 [-0.411, +1.693] | +0.245 [-0.865, +1.286] |
| bank minus frozen | +0.349 [-0.729, +1.453] | +0.026 [-1.245, +1.135] |
| images minus current | -1.005 [-1.896, -0.083] | -1.557 [-2.391, -0.661] |
| images minus frozen | -1.281 [-2.307, -0.271] | -1.776 [-2.776, -0.724] |
| bank minus labels | +0.349 [-0.729, +1.453] | -0.021 [-1.292, +1.089] |
| bank minus images | +1.630 [+0.802, +2.474] | +1.802 [+0.719, +2.943] |

## New tasks at 640 labels by seed offset

| Method | 0 | 10000 | 20000 |
|---|---:|---:|---:|
| current | 69.394 | 69.361 | 69.922 |
| frozen | 69.900 | 69.494 | 69.372 |
| labels | 69.700 | 69.150 | 69.678 |
| bank | 69.656 | 69.378 | 69.372 |
| images | 69.456 | 69.456 | 69.589 |

## Fixed width at 640 labels on new tasks, first seed

| Method | 32 | 64 | 128 | Error at 128 | Participation at 128 |
|---|---:|---:|---:|---:|---:|
| current | 68.222 | 69.494 | 70.272 | 0.4667 | 9.507 |
| frozen | 68.106 | 69.578 | 70.328 | 0.4660 | 11.807 |
| labels | 67.861 | 69.667 | 70.206 | 0.4624 | 11.704 |
| bank | 67.300 | 68.944 | 70.378 | 0.4691 | 12.012 |
| images | 66.628 | 68.494 | 70.039 | 0.4745 | 11.208 |
| bank_initial | 65.178 | 66.311 | 67.650 | 0.4973 | 5.332 |
| bank_random | 66.289 | 67.883 | 69.194 | 0.4787 | 10.289 |
| images_random | 65.594 | 67.372 | 68.972 | 0.4850 | 9.462 |

| Change | Width 32 | Width 128 |
|---|---:|---:|
| labels minus current | -0.361 [-0.717, +0.011] | -0.067 [-0.517, +0.389] |
| labels minus frozen | -0.244 [-0.644, +0.156] | -0.122 [-0.639, +0.389] |
| bank minus current | -0.922 [-1.494, -0.383] | +0.106 [-0.444, +0.622] |
| bank minus frozen | -0.806 [-1.406, -0.250] | +0.050 [-0.383, +0.483] |
| images minus current | -1.594 [-2.167, -0.994] | -0.233 [-0.761, +0.272] |
| images minus frozen | -1.478 [-2.061, -0.906] | -0.289 [-0.733, +0.167] |
| bank minus bank_initial | +2.122 [+1.433, +2.828] | +2.728 [+1.972, +3.517] |
| bank minus bank_random | +1.011 [+0.556, +1.456] | +1.183 [+0.739, +1.628] |
| images minus images_random | +1.033 [+0.500, +1.572] | +1.067 [+0.506, +1.639] |
