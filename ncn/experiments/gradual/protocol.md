# Independent test of gradual rotation

Recorded before fitting on these tasks. Starting revision 3ca58b0. No external preregistration. The [exploratory comparison](../../results/prototypes/followup.md) found a 0.503 percentage point advantage over the old bank with 80 labels at 128 allowed rounds. The gain was 1.512 points at 32 rounds. With 640 labels the late difference was negative. Keep this evidence separate from the new observations.

## Intervention

Keep the exact earlier ramp, without scatter correction or subgroup weighting. Rotation sine is 0.90 × min(1, (round − 1) / 20), reaching 0.90 at round 21. Compare to the same implementation with sine 0.90 from round 2 on. Both start unrotated. Use the same twelve proposals per round, class sums, contrasts and Gaussian draws. After round 20 the candidate sequences coincide given the same inputs and seed. The networks can still differ through accepted features, rankings, pruning and stopping. Current errors rank proposals in every condition. No tuning or picking the best cap on the evaluation images.

Use the same ordinary NCN sketch policy and node cost. Record accuracy at 16, 32, 64, 128 and 256 allowed rounds. Continue stopped paths by carrying the last model forward. Never restart. Track surviving features and accepted births. At exactly the same widths separately force the gradual and immediate schedules to add neurons without stopping or pruning, first seed only. This separates an advantage in the growing model from one that needs different widths. Report class separation and participation at widths 32, 128 and 256.

## Independent tasks

Use notMNIST (letters A–J), EuroSAT RGB (land cover) and SVHN (cropped house numbers). These tasks were absent from the previous NCN studies. Check archive integrity and unique processed pixel arrays. Resize to 28 × 28 grayscale for NCN. Use the supplied training and evaluation pools for notMNIST and SVHN. For EuroSAT, sample disjoint groups from the archive. Do not claim geographic, font or address independence or official full-dataset benchmark scores.

Use 15 balanced blocks per task, each with 640 training and 500 held-out images. The initial allocation of 560 was reduced before fitting any model because the smallest notMNIST class had 817 distinct test images after exclusions, short of the required 840. Use the first eight per class as a nested 80-example training set. Shuffle each class independently from a NumPy generator seeded with 73500 + dataset index in the order above. Training rows come first. Pair model seeds 735000 + 100 × dataset index + block, with offsets 0, 10000 and 20000.

Run gradual, matching immediate rotation, adjusted prototypes, current and frozen constructions on all three seeds and both budgets. On the first seed also compare the original fixed bank implementation, live-overlap labels, image-only proposals, original flat NCN, stable anchors and delayed anchoring. Compare predictions with the historical bank to check numerical equivalence. Use deterministic algorithms and one PyTorch thread per worker. No timing claims.

## Decisions

The primary replication question is whether gradual rotation reliably improves accuracy against the immediate schedule at **80 labels and 128 allowed rounds**. Require a pooled gain of at least 0.50 percentage points, a positive lower endpoint of the paired two-sided 95% interval, and positive means on all three tasks. Report the fraction of blocks won, tied and lost after averaging seeds and the three seed-offset estimates. Failure to meet the rule need not establish harm.

Distinguish *keeping* a useful late lead from *increasing* the lead as the model grows. Report the within-block change in the advantage from 32 to 128, and from 128 to 256. Show the full growth curves, the 640-label results and fixed widths. Treat all comparisons apart from the primary test as descriptive. A larger relative gain with growth requires a positive change, not just rising absolute accuracy.

Average paired seed results within each block. Give datasets equal weight. Use 20,000 paired whole-block bootstrap draws within each dataset with seed 9151, retaining all methods, checkpoints and budgets together. Intervals apply to the observed tasks. Leave the public default unchanged.
