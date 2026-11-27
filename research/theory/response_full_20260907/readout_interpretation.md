# What exactly correction fixes, and when it gets in the way

A candidate fragment for the research PDF, not an edit to the main manuscript.
The Gaussian channel used in these experiments is considered below.
The scale `σ` is the noise standard deviation in the same coordinates as the data.

## Two distances with different centers

Let `x` be the clean point at which we estimate the dimension. Consider all
clean points `X` from which, after adding noise, the observation
`Y=x` could have arisen. Denote their conditional mean by `b`. This is not a manually shifted point and not
a random realization: `b` is the mean over this conditional distribution.

Response measures the spread of the possible `X` **around their mean**. Correction
measures how far the mean itself is **from the query**:

\[
R=\frac{\mathbb E[\|X-b\|^2\mid Y=x]}{\sigma^2},\qquad
C=\frac{\|b-x\|^2}{\sigma^2},\qquad
F=R+C.
\]

In other words, full measures the conditional mean squared distance from `X` to
`x`, and response the one to `b`. Correction arises from the change of reference center.
It is neither a penalty for a bad model nor a universal correction
"for curvature". Even the ideal conditional mean need not coincide with the clean
point. For the exact posterior `R=tr Jb`; for an approximate network we compute
the same derivative, but it can no longer automatically be regarded as the true
conditional variance.

## When adding C actually improves the estimate

If the true dimension `d` is known, the answer is exact and simple. For `C>0`,
full is closer to `d` than response if and only if

\[
\boxed{R<d\quad\text{and}\quad C<2(d-R).}
\]

This is the same condition for the absolute and the squared **error at a single
point**. Indeed, the difference of the squared errors equals
`C[2(R-d)+C]`. If response already overestimates the dimension, a positive
correction can only make the result worse. If response underestimates it, correction
helps as long as it does not overshoot the correct value by too much.
For `C=0` the estimates coincide; for `C=2(d-R)>0` their errors coincide.

This is a criterion for analysing results, not a ready-made way to choose a readout:
the right-hand side contains the unknown `d`. A small correction does not guarantee
a correct response, and a large one does not necessarily mean an error. Nor can this rule be applied
to a whole dataset using the table means of `R` and `C`:
what matters is at which points the underestimation and the shift occur.

## Why correction is needed at a boundary but can get in the way on a circle

At a flat boundary with constant local density, the possible clean points
lie only on one side of the query. The mean shifts into the support,
and the spread around it decreases. At the very edge of a half-line we get
`R=1−2/π`, `C=2/π`, `F=1`: the shift exactly makes up for the lost spread. At a
smooth boundary, the leading shift, of order `σ`, is directed **along the
surface, into it**; a smaller normal shift due to curvature is also
possible. Near the edge, but not on it, the recovery at
a finite scale is no longer guaranteed to be complete.

On a smooth curve something different happens. The clean points lie on an arc, but their
mean can end up inside the arc. It need not lie on the data itself.
For sufficiently small noise, the shift caused by curvature is of order `σ²`,
and the boundary shift of order `σ`. Therefore the boundary correction remains a quantity
of order one at the boundary itself (or in a layer of thickness of order `σ`),
while the correction from smooth curvature decreases with the scale.
On the uniform circle, response is already close to one, and adding a
positive correction can give an extra overestimate. In the figure this
is visible without any network error: `R=.9747`, `C=.2392`, but `F=1.2139` for `d=1`.

This difference is reproduced on **the original narrowing Exp tube**, not
only on the control circle. At `u=4` and raw scale `σ=.0442778`
the exact posterior gives `R=1.9738`, `C=.2399`, `F=2.2137` for `d=2`.
The frozen-radius control gives almost the same numbers: here the excess
correction is explained by averaging over the circular cross-section. Replacing the point distribution
by one uniform in area reduces the tangential shift but hardly
changes this normal contribution. We do not regard the original tube as a
product of independent axial and circular coordinates.

## Where this local picture is no longer enough

Further along the same tube, the circular cross-section becomes smaller than the noise. The posterior
covers it entirely and no longer resolves a separate angular direction.
At `u=6` and the same `σ` we get `R=1.0282`, `C=.0274`, `F=1.0556`.
Correction now **helps** slightly, but does not restore the lost unit of
dimension. Consequently, the rule "the normal shift must always be
discarded" is also wrong.

For Spiral the opposite situation arises: the noise covers neighbouring turns,
although each individual branch is one-dimensional. For example, at `t=60`, `σ=.0002`
the exact response is almost two. If in the control integral one keeps
only the same turn, response returns to one. A positive
correction cannot fix the original overestimate: the problem here is not
the loss of variance due to the shift of the mean, but the mixing of different branches.

In all these cases the equality `F=R+C` remains exact. What stops working is
the **local interpretation** of the spread as the dimension of a single tangent
plane. The split of the shift into tangential and normal parts does not by itself
determine the usefulness of correction either: the density can shift the mean
along the surface, and an unresolved cross-section changes the meaning of both contributions.

Therefore, when analysing a network, the first question is not "is the correction large" but
"what part of this shift does the exact posterior predict at this
scale". The remaining network error enters the squared distance and can
increase correction even without any change in the data geometry. It must be
separated from the boundary shift, curvature and the mixing of nearby branches.

---

Grounds for the editor: exact identities are the Gaussian conditional-moment
identity and the difference of squared errors; the numbers come from `oracle_causal_summary.md`,
`mechanism_figure_caption.md` and population-geometry artifacts. The statements about
small scales refer to smooth resolved geometry and a regular
density. This is not a universal label-free selector and not a proof
that finite noise for any model can be described by a single tangent plane.
