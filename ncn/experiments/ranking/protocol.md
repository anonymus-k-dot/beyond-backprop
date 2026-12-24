# Can current-error ranking carry NCN?

Local plan written before running the comparison. No external preregistration. The [earlier feedback study](../../results/feedback/README.md) already tested centered labels and image covariance on development blocks. Avoid selecting among new variants on the new evaluation images.

## Comparisons

Keep the 12 candidates, image preprocessing inside NCN, random projection, crossing, activation scaling, ridge gain, pruning and cost threshold unchanged. All five normal growth rules use current errors to choose a winner. Fit on one CPU thread. No tuning on evaluation images.

| Rule | Proposal inputs | Dependence on earlier selections |
|---|---|---|
| current | Current residuals for anchor and probe | Live overlap and current scores |
| frozen | Zero-neuron residuals for both | Live overlap |
| labels | Replace residuals with one-hot labels minus class proportions | Live overlap |
| bank | Same label requests, first batch unrotated, then fixed rotation sine 0.90 | None |
| images | Normalized Xᵀg for independent standard Gaussian g | None |

The 0.90 constant rounds the mean late frozen rotation sine from the earlier diagnostic study. Draw fresh Gaussian contrasts each round for all class-based proposals. Keep seeds paired across methods. The two fixed banks are generated on demand but their entire sequence is defined before learning. For labels, previous winners still affect proposal overlap indirectly. Test both forms separately. Error-free construction can still use labels. Only images also removes labels from proposals.

Use normal stopping and pruning at 32, 64 and 128 rounds. Record mean live count, participation, squared score error, fit time and accuracy. Compare accuracy under a common 50 ms fitting allowance on the same machine using the last completed round through cap 128, with the initial readout as fallback. Include proposal setup and prefix capture, exclude image loading and evaluation. Time is secondary and machine dependent. Randomize fit order within settings.

## Samples

- Primary panel uses new tasks. Take five Optical Digits blocks, ten Pen Digits blocks and twenty CIFAR-10 blocks. Use the official training and test partitions separately. Each block has 640 training and 300 evaluation images. Shuffle each class with NumPy seed 52200 plus dataset index, training first then evaluation. Exclude duplicate processed images. Interleave classes and nest the 80-label subset inside 640. Check for exact duplicate pixels across blocks. Convert Optical Digits intensity counts and CIFAR luminance to bilinearly resized 28 × 28 byte images. Draw Pen Digits as a polyline joining the eight supplied coordinates, antialiased via 4× supersampling.
- Reuse the earlier four-dataset validation blocks as a separate retrospective panel. Replay the original two baselines and check their prediction hashes. Do not pool these data with the primary panel.
- New model seeds are 522000 + 100 × dataset index + block, with offsets 0, 10000, 20000. Use the earlier seed without offsets for retrospective runs. Average within a block before resampling. Both budgets share a block. The primary budget is **640** because at 80 the zero-neuron readout contains only the class prior, making labels and frozen algebraically identical. Check that identity empirically.
- Separately force exactly 128 neurons without stopping or pruning on the new blocks at 640 labels, first seed only. Compare all five rules. On identical bank batches also replace current ranking with ranking by the initial residual or uniform random selection. Compare image-only proposals with random selection too. Always refit the true readout. Fixed width prevents a weak selector from ending a run early. Check 32 as well as 128.

## Decision

At 640 labels and 128 allowed rounds, call a proposal rule sufficient here if its accuracy loss is bounded by 0.50 percentage points against **both** frozen and current. Half a point is a practical tolerance chosen for this study. Require each one-sided lower bootstrap bound above −0.50, with 5% divided across the six candidate-versus-baseline comparisons. Additionally flag a dataset mean loss larger than one point against either baseline as a reason against general use. A failure to clear a bound is inconclusive unless the data also show a deficit. Report the estimates regardless of the decision.

Use equal weight per dataset and paired draws of whole blocks within datasets, 20,000 replicates with seed 9151. All other intervals are descriptive two-sided 95%. Test ranking usefulness separately through the fixed-bank ranking controls. Distinguish dependence on the labels, the current residual and previous selections. No claim beyond these tasks, training budgets and proposal families. Keep the original public default unchanged.
