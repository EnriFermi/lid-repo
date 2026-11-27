# Why one-point response/correction cannot identify the better readout

Status: exact mathematical counterexample, checked numerically in `reviewer_checks.py` / `reviewer_checks.json`. This is not a trained-model experiment and is not offered as a replacement for the complex-geometry evidence.

Set Gaussian corruption standard deviation to one and evaluate at the clean query `x=(0,0)` in two-dimensional observation space. We construct two populations with the **same posterior mean and full posterior Jacobian at this query**, but different true local dimensions and opposite readout rankings.

## Population A: two parallel one-dimensional components

The first clean coordinate is Gaussian with variance3 and mean0. Independently, the second coordinate is either0 or `a=1.7428425057933377`. Give the upper line prior probability `.7850946269800487`; the lower line has the remaining positive probability.

At the query, Gaussian observation weighting changes the upper-line probability to `p=4/9`. Equivalently, choose the prior odds to equal `p/(1-p) * exp(a²/2)`, and choose `a=sqrt(.6)/p`. Therefore the posterior mean is `(0,sqrt(.6))` and its covariance is `.75 I`: the first-coordinate posterior variance is `3/(3+1)=.75`; the second is `p(1-p)a²=.75`.

The query lies on the lower line with strictly positive line density. A sufficiently small neighborhood excludes the other line, so its true local dimension is **one**. This is a union of smooth one-dimensional components, not an off-support query or a mislabeled full-dimensional density.

## Population B: a full two-dimensional Gaussian

Take covariance `3 I` and mean `(0,sqrt(.6)/.75)`. At the same query and noise standard deviation, its posterior mean is again `(0,sqrt(.6))` and its posterior covariance is again `.75 I`.

This distribution has positive density at the query and true local dimension **two**.

## Identical local posterior information, different correct choice

For Gaussian corruption of standard deviation one, the posterior Jacobian equals the posterior covariance. Thus both populations have exactly the same posterior value and Jacobian, not merely the same scalar summaries:

| Quantity | Both populations |
|---|---:|
| Posterior mean | `(0,sqrt(.6))` |
| Posterior Jacobian | `.75 I` |
| Response | 1.5 |
| Correction | .6 |
| Full | 2.1 |

For Population A, response error is `.5` and full error is `1.1`: response wins. For Population B, response error is `.5` and full error is `.1`: full wins.

Consequently, no rule using only the posterior mean and first derivative at a single query/scale can always choose the readout closest to the underlying local dimension. This includes rules based on correction magnitude, its direction, the Jacobian eigenvalues, or symmetry/positive-semidefiniteness of that Jacobian. Both examples are exact, internally consistent population posteriors.

This does **not** rule out useful restricted or empirical selection rules. Additional scales, nearby queries, higher conditional moments, independent clean data, or justified geometric assumptions provide extra information. A candidate rule must state which of these it uses and what unresolved-resolution cases remain outside its guarantee.

## Feasible additional-data diagnostic, not an approved repair

When clean training data are available, a useful low-cost audit is to estimate Gaussian-weighted conditional means and covariances from two disjoint halves of the training set at the same query/physical scale. Compare their agreement and effective sample support before comparing either estimate to the model. This uses no dimension labels or known tangent directions.

Agreement can support a claim of systematic learned displacement at that sampled scale; disagreement or near-single-point weight concentration means that the data reference is not sufficiently resolved. It cannot certify arbitrarily fine continuous geometry from a finite cloud. Replacing the model by these kernel estimates would also be a separate, data-dependent estimator, not an out-of-the-box repair of a pretrained generative model. Root owns any further implementation or experiment decision.
