# Error-weighted rotation

The [original rule](rule.md) builds a prototype by averaging images with similar errors. Once the network already has that prototype, another average can look nearly identical. The [redundancy study](../results/redundancy/README.md) found that the ten class-based proposals had a mean absolute correlation of 0.9965 with their own responses one round earlier in late growth.

The [new rule](../src/rotation.py) also looks for variation **within** the images contributing to the current request. A prototype that points in a familiar direction gets a larger rotation. Previously accepted neurons keep their weights.

## One proposed feature

Let X contain the centered unit image vectors used by NCN and R be the current one-hot targets minus the fitted scores. Make the usual twelve nonnegative request columns from the positive parts of the ten columns of R and two fresh Gaussian contrasts of R. For each request q compute

$$
u = \operatorname{normalize}(X^\top q).
$$

With no live features, return the original prototype. Otherwise, for live unit directions v₁ through vₘ, set

$$
c=\max_j |v_j^\top u|,\qquad
p=X^\top (g \odot q / \max(\operatorname{RMS}(q),10^{-10})),\qquad
t=p-u(u^\top p).
$$

Each element of g is an independent standard Gaussian draw. Each example contributes only when its request is positive. Conditional on X and q, the probe has mean zero and covariance proportional to Xᵀ diag(q²) X. The same examples that define the prototype also define the directions available for variation.

For a nonzero tangent t and unit prototype, return

$$
d=\sqrt{1-c^2}\,u+c\,t/\|t\|_2 .
$$

Because t is perpendicular to u, d has unit length and its cosine with u is √(1−c²). If c is zero the direction stays unchanged. If c is one the proposal lies perpendicular to u whenever a tangent is available. A probe with tangent norm at most 10⁻¹⁰ leaves u alone. For a zero anchor in a nonempty network use the normalized probe, which is zero when the entire request is zero.

This rotates away from the proposed anchor. It gives no guarantee of orthogonality to the entire network. The measurement on [held-out activations](../results/construction/README.md) tests whether the resulting nonlinear features actually differ. Pruned features cease to influence the next round.

## Choosing the winner

Apply the same positive-cosine activation, training RMS normalization, ridge gain, cost threshold and pruning as the original. The candidate with largest exact training gain wins if the improvement exceeds the feature cost. Both **proposing** and **ranking** use prediction errors. Separate controls change one use at a time.

There is no backpropagation or gradient update. Each step adds a matrix product for the random probes and an overlap calculation against live directions. The extra per-round work for n images, p pooled pixels, m live directions and k candidates is O(npk + mpk). The separate probe generator preserves the original sequence of projection and contrast draws. The existing scorer needs no additional inference inputs or per-feature state.
