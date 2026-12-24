# Validation plan for the stable anchor

Written after the diagnostic runs and five exploratory angle variants, before fitting on the validation blocks. No external preregistration. The diagnostic blocks and the validation blocks must be reported separately.

## Choice

Select initial anchors and current probes. It had the highest mean accuracy at 128 allowed births on the reused construction blocks. There was a small loss to fully frozen at 32 allowed births and at exactly 128 features. The angle variants were exploratory. Do not tune or switch rules on validation.

## Sampling

Use the fixed generator in blocks.py. Draw 12 additional QMNIST blocks, each 640 training and 400 held-out. Exclude all previous QMNIST blocks and exact MNIST duplicates. Use six new USPS blocks of 640 + 200 drawn from torchvision's training set after bilinear resizing from 16 × 16 to 28 × 28 and rounding to bytes. For Fashion-MNIST and KMNIST use six blocks each with 640 training examples from Phase 1 blocks 4–9 and 200 new official test images. Exclude all training images and previous redundancy test images by pixel content from evaluation. Training pools in these two datasets are reused. The earlier construction study used other images. No claim of historically pristine data, writer independence or official benchmark performance.

Check no pixel duplicates across all 27,600 images. Interleave the ten classes in training. Use nested budgets 80 and 640 and the same initialization and contrast draws for all methods in each setting. QMNIST, Fashion-MNIST, KMNIST and USPS use NumPy class shuffle seeds 84130 through 84133 and model seed 874000 + 100 × dataset index + block. The two reused training sets keep their original order.

## Evaluation

Use normal stopping and pruning for the primary endpoint at 128 allowed births. Also report 32 and 64. Compare all four combinations of initial or current anchor and probe inputs. Include the unrotated NCN and a control that permutes only the live probe errors while retaining the initial anchor. All conditions use the same 12 proposals per round and true current residuals for ranking. Repeat the four combinations at a fixed width of 128 without stopping or pruning. Log wall time per trajectory excluding evaluation, one PyTorch CPU thread. Runtime is descriptive. Same round or width budgets do not guarantee equal wall time.

Give each dataset equal weight. Within datasets average paired blocks and both nested budgets. Use 20,000 paired, dataset-stratified bootstrap resamples of whole blocks with seed 9151, keeping both budgets and methods together. Intervals describe sampling within these tasks.

Primary comparisons are stable anchor minus fully current and stable anchor minus fully frozen at 128 allowed births. Use two-sided 97.5% intervals for each (Bonferroni allocation of 5% across both). Require at least +0.25 points and a positive lower endpoint to claim improvement against a baseline. Require both wins, no dataset mean loss over 0.5 points against either baseline at 128, and no pooled 32-round loss over 0.5 points against either to recommend replacing both. Other intervals are descriptive 95%. Check separately whether improvements persist at matched width and whether pairing the current probes correctly matters. Keep the existing default regardless.
