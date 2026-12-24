# Development screen

Recorded before training the candidates. The earlier ranking study showed the fixed label bank had a slow start. Try six changes on its 35 known Optical Digits, Pen Digits and CIFAR-10 blocks with 640 labels and the first model seed. Use ordinary stopping with twelve proposals. Keep current-error gain, pruning and the readout fixed. Keep every proposal independent of prediction errors, readout weights and prior selections.

- Ramp the rotation sine from zero to 0.90 over the first twenty increments, instead of jumping to 0.90 after one round.
- Discount directions of high within-class variability in the class prototypes by solving against a regularized pooled within-class covariance. Try a diagonal shift of four times its mean diagonal, then one times. Both use the ramp.
- Also test the four-times correction without the ramp to isolate the schedule.
- Replace Gaussian probes with weighted means of subgroups selected by positive projection on a random axis within each class. Test the ramp with and without the four-times correction.

Compare at rounds 32 and 128. Average datasets equally. Choose the best 32-round result among rules within 0.50 points of the previous bank or better at 128. If none qualify, retain the best early candidate as a diagnostic only. Lock the choice and validation criteria before fitting on the follow-up images. No external registration.
