# Flat residual-weighted prototypes

## Inputs and readout

Average each 2 × 2 pixel block to obtain 196 inputs. Store the training mean and normalize each centered image to unit length. Call this matrix X.

The classifier starts with an intercept and 32 standardized random projections of the pooled pixels. Their scale is zero at exactly 80 labels and one otherwise. Only 80 and 640 balanced labels have been evaluated for this policy.

Let F contain the classifier inputs and accepted features. For one-hot targets Y, refit weights W by minimizing

$$
L = \|Y-FW\|_F^2/n + 0.03\|W_{1:}\|_F^2.
$$

The intercept is unpenalized. The residual R is Y − FW.

## One growth round

1. Take the positive parts of the ten residual columns and two seeded random linear combinations of those columns.
2. For each resulting request vector r, normalize the weighted sum Xᵀr to obtain direction u. An image x gets activation max(0, xᵀu). The implementation computes the equivalent crossing max(0, 1 − |1 − xᵀu|) and divides by the training root mean square, floored at 10⁻⁸.
3. Compute the exact drop in L for each proposed column v. With G = FᵀF/n + 0.03 diag(0, 1, …, 1) and k = Fᵀv/n, block elimination gives

$$
\Delta = \frac{\|v^\top R/n\|_2^2}{v^\top v/n + 0.03 - k^\top G^{-1}k}.
$$

4. Stop if the best drop is at most 0.0005. Otherwise append the winning feature and refit. Remove any learned feature whose deletion increases L by less than 0.0005, starting with the cheapest and refitting after each deletion.
5. Repeat with current errors for at most 32 rounds by default. All prototypes use the same input space. At prediction time reuse the fitted means, scales, directions and readout.

This rule decreases the training objective L + 0.0005 × live feature count on each accepted round in exact arithmetic. Its effect on unseen images requires separate measurement.
