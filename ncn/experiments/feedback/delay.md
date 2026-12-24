# Follow-up test of delayed anchoring

Written after the three-seed exploration on the validation blocks, before running the following fits. Keep the initial validation decisions intact. No external registration.

Use 18 additional QMNIST blocks of 640 + 400 and six KMNIST blocks of 640 + 200. For QMNIST exclude all MNIST and both earlier QMNIST draws by pixel content. For KMNIST use Phase 1 training pools 10–15 and hold out previously unused images from the official training set. Exclude every image in the KMNIST test set, reference, Phase 1, redundancy and construction studies from the new evaluation pool. Check pixel uniqueness within and across follow-up blocks and disjointness from the validation sample. No Fashion-MNIST or USPS. Remaining balanced data limit the scope of this check.

Use NumPy seeds 91300 and 91301, nested training budgets 80 and 640, and model seed 913000 + 100 × dataset index + block with offsets 0, 10000 and 20000. Use normal growth only. Compare fully current, fully frozen, current through round 32 followed by initial anchors with current probes (delayed), and the same switch with initial probes too (both_late). Verify identical predictions through 32 rounds for the three methods starting current. Keep the zero-neuron residual from the start. Keep all rankings current.

Use the same equal weighting and paired whole-block bootstrap as in validation, averaging the seeds inside each block. At cap 128 require delayed to gain at least 0.25 points over each of current and frozen, with both two-sided 97.5% lower endpoints above zero and no dataset mean loss exceeding 0.50 points. Report delayed minus both_late and all other contrasts as descriptive with 95% intervals. Keep the default unchanged. No further switch tuning.
