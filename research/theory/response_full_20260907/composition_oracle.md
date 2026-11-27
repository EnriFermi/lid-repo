# Applying the same posterior twice: a gain repair with geometric side effects

Two fixed-scale evaluations are a plausible correction for a **learned**
normal gain, but are not a geometrically neutral replacement for the original
readout. Exact examples already show both benefit and harm. At the flat
boundary, full1 becomes1.568; on the actual broad Exp boundary, full2.002
becomes2.573. These failures do not require any model error.

This note evaluates exact geometry controls only. It does not report a learned
model improvement or propose choosing the number of passes from LID labels.

## The mechanism and the correct chain rule

Keep the same sigma in both calls and define g(y)=b_sigma(b_sigma(y)). Then

```
Jg(y) = Jb_sigma(b_sigma(y)) Jb_sigma(y),
R_g = trace Jg,     C_g = ||g(y)-y||²/sigma².
```

The second call is generally **off the manifold**. Its derivative must be
evaluated there, not reused at y. Squaring the scalar response is incorrect;
even the matrix square is exact only if the two Jacobians agree.

For the local affine model b(x0+h)=x0+c+B h, composition has derivative B²
and clean displacement (I+B)c. If B is approximately identity on tangents
and epsilon times identity on normals, normal response changes from
`(D-d) epsilon` to `(D-d) epsilon²`. For0<epsilon<1 this can remove spurious
normal sensitivity without any new fitted coefficient. But a normal offset
c increases by1+epsilon, and a tangent offset approximately doubles. Negative
or large gains, cross-block errors and a varying Jacobian require the actual
chain rule, not this simplified argument.

## Exact iteration is mean-shift, not repeated recovery of a clean point

For a true Gaussian posterior,
`b_sigma(y)=y+sigma² grad log p_sigma(y)`. Iterating it is Gaussian mean-shift
on the **same smoothed density**, the classical fixed-point procedure analyzed
by [Carreira-Perpiñán, PAMI2007, equations7 and12](https://faculty.ucmerced.edu/mcarreira-perpinan/papers/pami07.pdf).
This is an established connection, not a new algorithmic claim.

The interpretation extends directly to our continuous compact data laws.
For any candidate z, conditioning at y and applying Jensen gives

```
log p_sigma(z) - log p_sigma(y)
 >= [||y-b_sigma(y)||² - ||z-b_sigma(y)||²] / (2 sigma²).
```

Putting z=b_sigma(y) shows that each nonzero exact mean-shift move raises
the smoothed density by at least `||b_sigma(y)-y||²/(2sigma²)` in log units.
Increasing that density is not the same objective as preserving local
dimension at the original clean query. At a boundary it favors moving
inward; on a curved surface the smoothed-density ridge need not coincide
with the clean support. No density-ascent guarantee is assigned to an
inaccurate, possibly nonconservative learned function.

## Flat boundary: the original correct full value is lost

For the locally uniform half-line, write m(t)=phi(t)/Phi(t). Its posterior
map and derivative are

```
b(y)=y+sigma m(y/sigma),
b'(y)=1-t m(t)-m(t)²,   t=y/sigma.
```

At the boundary y=0, the first mean is.797885 sigma and the second is
1.166354 sigma. Thus

| Boundary readout | One pass | Two passes |
|---|---:|---:|
| Response | .363380 | .207212 |
| Correction | .636620 | 1.360383 |
| Full | 1.000000 | 1.567594 |

The extra inward displacement overshoots the correction needed to restore
the missing boundary variance. This is the half-line Lebesgue-kernel local
control, or a long-interval boundary limit, not a normalized uniform prior
on an infinite support. Other boundary-layer points need not have the same
comparison: at y/sigma=.5, full.745420 becomes.936908 and improves; at4,
full.999465 becomes.998930 and worsens. There is no universal boundary rule.

## Uniform sphere: even a nearly exact posterior readout can be damaged

For a single uniform sphere S^d of radius r, let k=r²/sigma² and
`A(k)=I_((d+1)/2)(k)/I_((d-1)/2)(k)`. At an on-sphere query, define
`A1=A(k)` and `A2=A(k A1)`. The second concentration is smaller because
the first posterior mean is inside the sphere. The exact composed readouts
are

```
R_g = d A2 + k² A'(k) A'(k A1),
C_g = k(1-A2)².
```

The d tangential derivatives multiply to A2; the two radial derivatives
multiply to the second response term. In particular, A2 is not A1².
As k tends to infinity,

```
A2 = 1-d/(2k)-d(d+2)/(8k²)+O(k^-3),
R_g = d-d²/(2k)+O(k^-2),
C_g = d²/(4k)+O(k^-2),
F_g = d-d²/(4k)+O(k^-2).
```

The original full readout instead has
`F=d+d(2-d)/(4k)+O(k^-2)`. For the circle, composition changes its leading
full overshoot into an undershoot of the same order; response itself becomes
less accurate. For S2, original full has only exponentially small bias,
whereas composition introduces a1/k bias. At k100, S2 full2.000000 becomes
1.990103. For d>=3 the composed leading full bias is larger in magnitude.

The true resolved sphere's normal mean shift does **not** double: its normal
Jacobian is already of order1/k, so leading C is unchanged. The leading loss
is in response. This differs from a learned field with an erroneous normal
gain of order one. No isolated-sphere conclusion is silently extended to
the benchmark's mixture.

## Actual coupled Exp surface: the same three geometric cases

These are the previously audited original uniform-u/angle Exp queries,
not a new sweep. Raw sigma is.00442778 at u0 and.04427781 at u4/u6.
The second posterior is recomputed on the actual surface at the first mean,
including its axial/angular coupling.

| Query, d=2 | Original R | Original C | Original F | Composed R | Composed C | Composed F |
|---|---:|---:|---:|---:|---:|---:|
| Broad boundary, u0 | 1.362691 | .638878 | 2.001568 | 1.206178 | 1.366520 | 2.572698 |
| Curved interior, u4 | 1.973820 | .239873 | 2.213694 | 1.628393 | .522657 | 2.151050 |
| Unresolved narrow fiber, u6 | 1.028198 | .027414 | 1.055613 | 1.000180 | .028201 | 1.028381 |

The interior full error decreases modestly, but response becomes much worse
and correction more than doubles. This is not a more accurate original
posterior: the readout has changed. The frozen-radius cylinder gives a
similar full2.213929 to2.146144, independently isolating the circular-fiber
effect. Boundary overshoot and unresolved-fiber undercount both worsen.

## Consequence for a learned-model check

There is a specific plausible regime: already-resolved geometry, small clean
posterior bias, nearly correct tangent response, and residual normal gains
between zero and one. A fixed two-pass evaluation may reduce those gains.
The appropriate comparison must still retain the original posterior oracle,
the exact composed-oracle counterpart where available, the complete Jacobian
chain and new C. It must not call g the same posterior or assume repeated
denoising preserves a boundary's legitimate correction. No geometric or
global sampling-quality guarantee follows from a lower composed LID error.

## Verification and artifacts

Nested source: `experiments/response_full_composition_oracle_20260907.py`;
output `artifacts/response_full_20260907/composition_oracle/`. All13 fixed
controls and their first/second values/Jacobians are retained. Five tests
cover affine bias/gain, the exact boundary negative, finite-difference chain
rules including the coupled Exp surface, and the S2 negative. All pass
independently. The sphere formula/asymptotic expansion and off-support
chain rule also pass independent mathematical review. Exp orders128/256
and tail cutoffs12/14 satisfy the unchanged1e-7 consistency gate. No learned
model was evaluated, no training was performed, and source hashes remain
unchanged.
