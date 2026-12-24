# Class prototypes with gradual rotation

The [fixed label bank](../results/ranking/README.md) showed that NCN could choose from a predetermined sequence of neurons with good accuracy late in training. The original bank rotates by a large amount from the second round onward. Early on, NCN has kept at most one class direction and may still need the other nine.

The [new rule](../src/prototypes.py) changes two things. It discounts directions that vary widely **within** classes when forming the prototype. It then starts with small rotations and gradually widens the search. All candidate batches are determined by the training images, labels, seed and round number. The model can generate the entire list before fitting the classifier.

## 1. Adjust class sums once

Let X be the n × p training matrix after 2 × 2 average pooling, subtraction of the training pixel mean and row normalization. Here p = 196. Let Y be the one-hot label matrix and let M contain the mean of X in each class. Assign zero to missing classes. Compute

$$
D=X-YM,\qquad S=D^\top D,\qquad
\lambda=4\max\left(\frac{\operatorname{tr}(S)}{p},10^{-8}\right).
$$

Solve the following system once by Cholesky factorization, with one right-hand side per class.

$$
(S+\lambda I)B=X^\top Y.
$$

If a direction of S has eigenvalue s, the solve scales that component of the class sum by 1 / (s + λ). Normalizing the result keeps relative changes. This favors class information along directions where examples of the same class agree. The shift limits amplification of nearly constant directions. It is a regularized discriminant construction using label statistics. No model scores, fitted weights or losses are used here. The sum weights more frequent classes more heavily in mixtures. All experiment blocks are balanced.

## 2. Generate twelve directions per round

Let π be the training class proportions. Draw a fresh 10 × 2 Gaussian matrix C with element variance 1/10 using the ordinary NCN contrast stream. Set

$$
A=\left[(I-\mathbf{1}\pi^\top)[\,I \;\; C\,]\right]_+.
$$

For each column a of A, form the unit prototype u = normalize(Ba). For the first ten slots this gives a class direction whenever that class is present. The remaining two slots mix classes. On round one, return these prototypes directly.

On subsequent rounds draw an independent standard Gaussian vector g per candidate. Form the weighted probe and remove its component along the prototype.

$$
v=X^\top(g\odot Ya),\qquad t=v-u(u^\top v).
$$

For round r starting at 1, set the rotation sine and output direction to

$$
c_r=0.90\min\left(1,\frac{r-1}{20}\right),\qquad
d=\sqrt{1-c_r^2}\,u+c_r\,\frac{t}{\|t\|_2}.
$$

The sine reaches 0.90 at round 21. A near-zero tangent leaves the prototype alone. A missing prototype falls back to the normalized probe. The [rotation implementation](../src/rotation.py) handles both cases. Neither live neurons nor earlier selections affect the sequence. The list is generated lazily, so early stopping avoids constructing later batches.

## 3. Use current errors for selection

Convert d to the ordinary NCN positive-cosine activation and normalize its training RMS. As in the [reference rule](rule.md), the current residual appears in the exact ridge gain that ranks the twelve columns. The winner must pay the same 0.0005 cost. Refitting and pruning are unchanged. No backpropagation is used.

The additional work at initialization is dominated by forming S and solving the small system, with cost O(np² + p³). Temporary storage includes the class indicators, within-class deviations and a p × p scatter matrix. The saved classifier has the same state and uses the same scoring function as the other methods. No training examples, labels or factorization are needed at prediction time.

See the [screen](../experiments/prototypes/screen.md), [locked comparison](../experiments/prototypes/protocol.md) and [results](../results/prototypes/README.md).
