# Redundancy measurements

Accuracies are percentages. Correlation and cosine average births 33-128. The final participation ratio and squared score error use all 128 features.

## Original blocks

| Method | 16 | 32 | 64 | 96 | 128 | Train 128 | Error 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ncn | 72.24 | 72.99 | 73.52 | 73.67 | 73.84 | 95.67 | 0.4756 |
| shuffled | 67.30 | 70.98 | 73.31 | 74.35 | 75.09 | 96.44 | 0.4687 |

| Method | All proposals r | Chosen train r | Held-out r | >=.95 (%) | Cosine | Mean gain x 1000 | Participation |
|---|---:|---:|---:|---:|---:|---:|---:|
| ncn | 0.949 | 0.874 | 0.878 | 33.733 | 0.787 | 0.857 | 4.733 |
| shuffled | 0.769 | 0.693 | 0.707 | 1.675 | 0.518 | 1.709 | 9.222 |

| Difference | Late held-out r [95%] | Accuracy at 128 in pp [95%] |
|---|---:|---:|
| ncn minus shuffled | +0.172 [+0.168, +0.175] | -1.249 [-1.478, -1.025] |

### Accuracy at 128 (%)

| Dataset | Labels | ncn | shuffled |
|---|---:|---:|---:|
| mnist | 80 | 72.969 | 74.801 |
| mnist | 640 | 87.391 | 88.414 |
| fashion | 80 | 68.953 | 67.762 |
| fashion | 640 | 77.469 | 78.188 |
| kmnist | 80 | 59.535 | 62.609 |
| kmnist | 640 | 76.715 | 78.750 |

### Late correlation

| Dataset | Labels | ncn | shuffled |
|---|---:|---:|---:|
| mnist | 80 | 0.807 | 0.628 |
| mnist | 640 | 0.864 | 0.659 |
| fashion | 80 | 0.936 | 0.810 |
| fashion | 640 | 0.950 | 0.831 |
| kmnist | 80 | 0.815 | 0.632 |
| kmnist | 640 | 0.899 | 0.681 |

## Fresh blocks

| Method | 16 | 32 | 64 | 96 | 128 | Train 128 | Error 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ncn | 67.02 | 67.89 | 68.47 | 68.67 | 68.89 | 95.53 | 0.5309 |
| shuffled | 62.45 | 66.07 | 68.63 | 69.65 | 70.18 | 96.18 | 0.5183 |
| diverse | 67.02 | 67.89 | 68.37 | 68.69 | 68.86 | 95.50 | 0.5325 |
| placebo | 67.02 | 67.89 | 68.12 | 68.21 | 68.21 | 94.17 | 0.5418 |
| switch | 67.02 | 67.89 | 69.28 | 70.02 | 70.29 | 96.41 | 0.5101 |
| contrasts | 67.02 | 67.89 | 68.75 | 69.17 | 69.32 | 96.33 | 0.5293 |
| covariance | 67.02 | 67.89 | 69.23 | 69.90 | 70.19 | 96.80 | 0.5175 |

| Method | All proposals r | Chosen train r | Held-out r | >=.95 (%) | Cosine | Mean gain x 1000 | Participation |
|---|---:|---:|---:|---:|---:|---:|---:|
| ncn | 0.949 | 0.874 | 0.877 | 32.870 | 0.788 | 0.861 | 4.801 |
| shuffled | 0.768 | 0.692 | 0.706 | 1.201 | 0.515 | 1.712 | 9.193 |
| diverse | 0.950 | 0.851 | 0.857 | 23.307 | 0.758 | 0.857 | 5.004 |
| placebo | 0.960 | 0.937 | 0.939 | 66.001 | 0.894 | 0.582 | 4.066 |
| switch | 0.778 | 0.700 | 0.712 | 1.765 | 0.531 | 1.046 | 8.438 |
| contrasts | 0.879 | 0.807 | 0.814 | 11.994 | 0.696 | 1.073 | 5.913 |
| covariance | 0.725 | 0.666 | 0.670 | 0.796 | 0.503 | 1.126 | 9.669 |

| Difference | Late held-out r [95%] | Accuracy at 128 in pp [95%] |
|---|---:|---:|
| ncn minus shuffled | +0.171 [+0.166, +0.177] | -1.289 [-1.669, -0.905] |
| diverse minus ncn | -0.020 [-0.022, -0.018] | -0.031 [-0.218, +0.131] |
| placebo minus ncn | +0.062 [+0.059, +0.066] | -0.687 [-0.928, -0.455] |
| switch minus ncn | -0.165 [-0.170, -0.160] | +1.393 [+1.063, +1.725] |
| contrasts minus ncn | -0.063 [-0.067, -0.059] | +0.430 [+0.187, +0.679] |
| covariance minus ncn | -0.207 [-0.212, -0.201] | +1.300 [+1.001, +1.615] |
| diverse minus placebo | -0.082 [-0.086, -0.079] | +0.656 [+0.422, +0.897] |
| switch minus shuffled | +0.007 [+0.003, +0.010] | +0.104 [-0.264, +0.457] |
| switch minus covariance | +0.042 [+0.038, +0.045] | +0.093 [-0.156, +0.341] |

### Accuracy at 128 (%)

| Dataset | Labels | ncn | shuffled | diverse | placebo | switch | contrasts | covariance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist | 80 | 72.951 | 75.000 | 72.801 | 72.535 | 75.035 | 72.951 | 74.433 |
| mnist | 640 | 87.535 | 88.935 | 87.604 | 86.539 | 89.051 | 88.148 | 89.630 |
| fashion | 80 | 68.588 | 68.021 | 68.576 | 67.928 | 68.380 | 68.403 | 67.778 |
| fashion | 640 | 76.447 | 77.245 | 76.377 | 75.914 | 77.176 | 77.072 | 77.338 |
| kmnist | 80 | 45.833 | 48.565 | 45.764 | 45.185 | 48.102 | 46.458 | 47.697 |
| kmnist | 640 | 62.002 | 63.322 | 62.049 | 61.134 | 63.970 | 62.905 | 64.282 |

### Late correlation

| Dataset | Labels | ncn | shuffled | diverse | placebo | switch | contrasts | covariance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist | 80 | 0.806 | 0.634 | 0.766 | 0.884 | 0.637 | 0.720 | 0.615 |
| mnist | 640 | 0.877 | 0.659 | 0.858 | 0.960 | 0.669 | 0.823 | 0.620 |
| fashion | 80 | 0.936 | 0.806 | 0.927 | 0.975 | 0.813 | 0.893 | 0.798 |
| fashion | 640 | 0.951 | 0.832 | 0.943 | 0.982 | 0.829 | 0.923 | 0.783 |
| kmnist | 80 | 0.794 | 0.620 | 0.764 | 0.868 | 0.635 | 0.699 | 0.603 |
| kmnist | 640 | 0.899 | 0.682 | 0.884 | 0.967 | 0.689 | 0.826 | 0.602 |

## Readout sensitivity on fresh blocks

Accuracy at 128 features with only the final ridge penalty changed.

| Method | 0.003 | 0.03 | 0.3 |
|---|---:|---:|---:|
| ncn | 68.66 | 68.89 | 68.12 |
| shuffled | 69.46 | 70.18 | 69.48 |
| diverse | 68.54 | 68.86 | 67.94 |
| placebo | 67.90 | 68.21 | 67.24 |
| switch | 69.75 | 70.29 | 69.29 |
| contrasts | 69.14 | 69.32 | 68.49 |
| covariance | 69.57 | 70.19 | 69.67 |

## Protocol decisions

- repeated = yes
- reversal = yes
- contributor = no
