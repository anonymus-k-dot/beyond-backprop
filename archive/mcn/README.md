# Moment-Compiled Networks (MCN)

MCN computes each weight from
statistics (moments) of the data. No gradients, no backprop, no loss iterations, no random
search. The output is an ordinary `784 -> H -> 10` ReLU MLP in the same format as `shared/baselines/mlp.py`,
evaluated by the same code as the backprop baseline. H is the number of hidden units.

## The idea in one sentence

Each new neuron's weights are an eigenvector of a matrix built from the network's current
mistakes. Neurons are added in rounds and never changed, which makes this cascade-correlation
without gradients.

## Derivation

A one-hidden-layer network is `f(x) = A · relu(W x + b)`.

**1. Readout `A`.** With the hidden features fixed, the best squared-error readout is ridge
regression. It depends on the data only through the sums `Phi^T Phi` and `Phi^T Y`.

**2. Hidden directions `W`.** Whiten the inputs, `z = P (x - mu)`. For the residual `r(z)`,
meaning what the network still gets wrong, Stein's lemma (exact for Gaussian `z`) gives

- order 1: `E[r(z) z] = E[grad r]` (where the residual slopes)
- order 2: `E[r(z) (z z^T - I)] = E[Hessian r]` (where it curves)

A ReLU unit `relu(u·z - q)` only acts along `u`, so new neurons point along the leading
eigenvectors of these residual moments.

**3. Local moments (v2).** Global moments see only the *average* curvature, and opposite
curvatures in different regions of input space cancel. In v2 the moments are therefore also
computed inside regions (one per label). Each region gets neurons in proportion to its residual
energy, with hinge knots at that region's quantiles.

**4. Biases.** Hinges sit at quantiles of `u·z`, wherever the data lies.

**5. Rounds.** Fit readout, compute residual and moments, add new neurons, refit. Eigenvector
signs are pinned deterministically so that rounding cannot flip a neuron.
