Headline = test accuracy at the best-validation checkpoint (early stopping on validation).

| Method | hyperparameters | n | **test acc % at best-val checkpoint** | best val acc % | checkpoint time (s) | final test acc % | final val acc % | train acc % | train loss | test loss | train FE | examples processed | decisions | keep rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Backprop (SGD) | `{"lr": 0.1, "B": 512, "decay": true, "wd": 0.001}` | 5 | **98.28 ± 0.05** | 98.35 ± 0.05 | 16 | 98.36 ± 0.07 | 98.25 ± 0.05 | 99.95 ± 0.00 | 0.0158 ± 3.4e-05 | 0.0545 ± 0.00074 | 5.68e+07 | 1.89e+07 | 0 | - |
| Trial-and-keep (baseline) | `{"sigma": 4.0, "k": 64, "B": 8192, "decay": false, "wd": 0.0}` | 5 | **91.99 ± 0.21** | 91.29 ± 0.16 | 30 | 91.99 ± 0.21 | 91.29 ± 0.16 | 91.86 ± 0.20 | 0.288 ± 0.0057 | 0.279 ± 0.0057 | 3.13e+08 | 1.57e+08 | 1.91e+04 | 0.375 |
| Cached sequential TK | `{"sigma": 0.5, "B": 16384, "decay": false, "wd": 0.0}` | 5 | **95.84 ± 0.24** | 95.58 ± 0.38 | 30 | 95.89 ± 0.25 | 95.57 ± 0.38 | 96.73 ± 0.31 | 0.114 ± 0.013 | 0.141 ± 0.0096 | 9.99e+06 | 4.87e+06 | 7.9e+04 | 0.360 |
| PCTK (proposed) | `{"sigma": 0.1, "B": 16384, "decay": false, "wd": 0.0}` | 5 | **97.41 ± 0.13** | 97.43 ± 0.07 | 25 | 97.45 ± 0.09 | 97.35 ± 0.13 | 99.95 ± 0.01 | 0.00938 ± 0.00038 | 0.0886 ± 0.0039 | 1.17e+08 | 5.72e+07 | 9.28e+05 | 0.453 |

Median cost to first reach a TEST-accuracy target (in parentheses: seeds that reached it, if not all).

| Method | time to 90% | time to 95% | time to 97% | time to 98% | FE to 90% | FE to 95% | FE to 97% | FE to 98% | examples to 90% | examples to 95% | examples to 97% | examples to 98% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Backprop (SGD) | 0.1 s | 0.1 s | 0.198 s | 0.946 s | 1.95e+05 | 1.95e+05 | 3.9e+05 | 1.68e+06 | 6.5e+04 | 6.5e+04 | 1.3e+05 | 5.59e+05 |
| Trial-and-keep (baseline) | 19 s | never | never | never | 2.02e+08 | never | never | never | 1.01e+08 | never | never | never |
| Cached sequential TK | 5.07 s | 19.1 s | never | never | 1.78e+06 | 6.36e+06 | never | never | 8.68e+05 | 3.1e+06 | never | never |
| PCTK (proposed) | 1.99 s | 5 s | 12 s | never | 8.04e+06 | 2.03e+07 | 4.73e+07 | never | 3.92e+06 | 9.86e+06 | 2.31e+07 | never |

Welch t-tests on test accuracy at the best-validation checkpoint (two-sided):

- BP vs TK: diff = +6.29 pts, t = 63.72, p = 9.1e-08
- BP vs TKSeq: diff = +2.44 pts, t = 22.22, p = 1.2e-05
- BP vs PCTK: diff = +0.88 pts, t = 14.27, p = 2.1e-05
- TK vs TKSeq: diff = -3.85 pts, t = -26.74, p = 4.9e-09
- TK vs PCTK: diff = -5.42 pts, t = -48.51, p = 1.4e-09
- TKSeq vs PCTK: diff = -1.56 pts, t = -12.86, p = 1.2e-05

Welch t-tests on final test accuracy (two-sided):

- BP vs TK: diff = +6.37 pts, t = 64.05, p = 2.5e-08
- BP vs TKSeq: diff = +2.47 pts, t = 21.10, p = 9.1e-06
- BP vs PCTK: diff = +0.91 pts, t = 17.27, p = 3.2e-07
- TK vs TKSeq: diff = -3.90 pts, t = -26.47, p = 7e-09
- TK vs PCTK: diff = -5.46 pts, t = -52.74, p = 1e-08
- TKSeq vs PCTK: diff = -1.56 pts, t = -12.94, p = 4.2e-05
