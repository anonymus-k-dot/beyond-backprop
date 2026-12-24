# Validation of adjusted class prototypes

Recorded after the [screen](screen.md) and before fitting validation blocks. The first-seed screen selected adjust. Its 32-round accuracy was 68.856%, up 1.567 points over the fixed bank. The slightly higher local_adjust failed the late-loss limit. Freeze the choice at four times the mean within-class scatter diagonal and a linear rotation sine increase from 0 to 0.90 over 20 increments. No further tuning. No external registration.

## Sample

Evaluate on separate images. Use 12 additional CIFAR-10 blocks with 640 new training and 300 new evaluation images each. Exclude the earlier ranking sample after grayscale conversion and resizing. Use ten QMNIST and six USPS training blocks from the earlier feedback validation sample, each with 640 images. For QMNIST exclude MNIST, construction, feedback and delayed-anchor images before drawing 180 new evaluation images per block. For USPS draw 200 per block from the official test set after excluding exact matches to resized training pixels. Interleave classes. Check uniqueness. The training groups for the two digit tasks are reused. No claims of writer independence.

Use NumPy seeds 62600 through 62602. Use paired model seeds 626000 + 100 × dataset index + block with offsets 0, 10000, 20000. Primary budget 640 labels. Also use the nested first 80. Keep 12 proposals, shared preprocessing, current-error selection, readout, ordinary pruning and stopping. Fit with one PyTorch CPU thread in randomized order. Log held-out accuracy at 32 and 128 allowed rounds, live width, fitting time, response participation and class separation. Also measure the last prefix within 50 ms, including setup with the initial readout as fallback. The wall-clock endpoint is descriptive.

## Comparisons

Compare adjusted prototypes with the previous fixed label bank, live-overlap labels, image-only proposals, current and frozen construction on all seeds and budgets. At 640 labels and the first seed also include flat NCN, anchored, delayed, and isolated ramp and adjustment controls. Force width 32 and 128 without pruning on that seed for adjusted, bank, labels, current and frozen. As an evaluation-only diagnostic compute the mean fraction of held-out activation variance explained by class, equally weighting live neurons and assigning zero to constants. It need not measure complementary information.

At cap 32 with 640 labels, require a gain of at least 0.50 percentage points over the old fixed bank and a positive lower bound to claim improvement. Require a lower bound above −0.50 against continuously updated construction for early competitiveness, and above −0.50 against the old bank at cap 128 for retention. Use one-sided 5% / 3 lower bounds. Report all outcomes even if the criteria fail and keep the public default unchanged. Other intervals are descriptive 95%.

Average seeds inside blocks, then blocks inside datasets and weight the three datasets equally. Bootstrap 20,000 paired draws of whole blocks within datasets with seed 9151. Keep the nested budgets together. Discuss task-specific reversals. Verify previous splits and timing separately from the new proposal tests.
