# How spectral neurons work

A spectral neuron combines learned symmetric matrices using the input features
as weights. With `smoothing=0`, it returns one eigenvalue.

$$
\boldsymbol A(\boldsymbol x) = \boldsymbol A_0 + \sum_{i=1}^{n} x_i \boldsymbol A_i,
\qquad f(\boldsymbol x) = \lambda_k(\boldsymbol A(\boldsymbol x)).
$$

With `dim=1`, this reduces to an intercept plus a weighted sum of features.
Eigenvalues are indexed from zero in ascending order. The default selects
`dim // 2`. Choosing the smallest or largest gives a concave or convex function,
respectively. See [*The Spectral Neuron*, §4](https://arxiv.org/html/2608.08003v2#S4)
for the theory and the [README](../README.md) for usage.

## The smooth predictor

For `smoothing` equal to a positive width $\tau$, the model takes a
difference of two shifted Moreau envelopes. This is the construction in
Alex Shtoff's [*When Eigenvalues Collide*](https://github.com/alexshtf/alexshtf.github.io/blob/ff1edee08927f317efed956ca2bb67c170a72865/_posts/2026-07-01-Spectrum-Moreau.md#L555-L595).
If $d$ is the matrix dimension, the selected rank from the top is $r=d-k$.

$$
\begin{aligned}
C_{j,\tau}(\boldsymbol W)
  &=\max_{\boldsymbol 0\preceq\boldsymbol P\preceq\boldsymbol I,\ \operatorname{tr}\boldsymbol P=j}
    \left\{\langle\boldsymbol P,\boldsymbol W\rangle
        +\frac{\tau}{2}(j-\|\boldsymbol P\|_F^2)\right\},\\
f_\tau(\boldsymbol W)&=C_{r,\tau}(\boldsymbol W)-C_{r-1,\tau}(\boldsymbol W).
\end{aligned}
$$

The solver computes all eigenvalues and eigenvectors once per evaluation.
When the gaps immediately above and below the chosen eigenvalue are at
least $\tau$, its value and derivative are unchanged. Treat a missing
neighbor as an infinite gap. Otherwise the derivative mixes the
eigenprojectors with nonnegative weights summing to one. The value
includes a quadratic correction to the weighted average. At a tie the
gradient is unique.

The width is a model parameter in standardized regression-target units or
logits. The returned `SpectralModel` rescales it to original target units.
For the projection formula, a width selection rule and the convergence
argument, see [Moreau smoothing and descent](moreau.md).

## Feature strengths

The fitted `SpectralNeuron.feature_strengths_` array has shape
`(n_features_in_,)` and contains the spectral norms $\|\boldsymbol A_i\|_2$
of the learned feature matrices, excluding $\boldsymbol A_0$. Each value
bounds the change in the raw output when only that feature changes.
This holds at positive width because the gradient is positive semidefinite
with trace one. At zero width it follows from Weyl’s inequality.

$$
|f(\boldsymbol x + \delta\boldsymbol e_i) - f(\boldsymbol x)|
\leq \|\boldsymbol A_i\|_2 |\delta|.
$$

For `loss="log_loss"`, this is a bound on logits. Strengths are unnormalized
sensitivity bounds in the input units seen by the neuron. In a preprocessing
pipeline, they describe the transformed feature coordinates.

With `onehot_groups`, the reference feature in each group always has zero
strength. A group is removed only when all its feature strengths are zero.
Group indices are one-based, whereas `feature_strengths_` uses ordinary
zero-based array indexing.

## Objective and scaling

`SpectralGaussNewtonFitter` standardizes ungrouped input columns and, for
regression, the training targets. Columns in `onehot_groups` are centered
without rescaling. Write $\mathcal G$ for the groups and $U$ for the
ungrouped feature indices. The training objective is

$$
\begin{aligned}
F(\boldsymbol A)&=\frac1N\sum_{j=1}^N
\ell\bigl(f(\tilde{\boldsymbol x}_j),\tilde y_j\bigr)+\alpha R(\boldsymbol A),\\
R(\boldsymbol A)&=\sum_{i\in U}\|\boldsymbol A_i\|_{\mathrm{op}}
+\sum_{G\in\mathcal G}\max_{\substack{i,j\in G\\i<j}}
\|\boldsymbol A_i-\boldsymbol A_j\|_{\mathrm{op}}.
\end{aligned}
$$

The bias matrix $\boldsymbol A_0$ is unpenalized. `alpha=0` gives an
unregularized fit. Positive values encourage small feature sensitivities
and can set whole feature matrices to zero. Each group's diameter replaces
its individual matrix penalties and measures the largest matrix change
between any two categories. It bounds the corresponding change in any
prediction, including a smoothed prediction.

For each group, the first listed matrix is fixed to zero throughout fitting,
even with `alpha=0`. With a complete one-hot encoding, subtracting the
reference matrix from every matrix in the group and adding it to
$\boldsymbol A_0$ preserves every prediction. Zero diameter then means
every group matrix is exactly zero. The fitter applies the same constraint
to arbitrary numeric inputs without verifying one-hot encoding.

`onehot_groups` must contain disjoint groups of at least two distinct integer
indices in $1,\ldots,n$. Index 0 is reserved for the bias. With no groups,
$R$ is the sum of individual operator norms. The returned model and
`feature_strengths_` use original input and target units. Scaling never mixes
feature coordinates. Classification targets are encoded as 0 and 1.

## Initialization

`SpectralGaussNewtonFitter` uses spectral Gauss–Newton with rank-one
relaxation and the same decrease test for the affine fit and the nonlinear starts.

1. Fit a dimension-one model from zero. Embed each coefficient $\beta_i$
   as $\boldsymbol A_i=\beta_i\boldsymbol I$. Since
   $f_\tau(t\boldsymbol I)=t+\tau(2k+1-d)/(2d)$, subtract this offset
   times the identity from the bias. This preserves the scalar prediction
   and the values of both penalties.
2. For matrix dimension $d>1$, perturb the free matrix entries to
   break the eigenvalue ties. The fitter packs each lower triangle with
   off-diagonal entries scaled by $\sqrt{2}$ to preserve Frobenius distances.
   It adds independent Gaussian noise of standard deviation $1/\sqrt{(p-1)d}$
   to each packed entry, where $p$ counts free columns including the bias.
3. Split `max_iter` trials evenly among `n_init` starts, giving any remaining
   trials to the first starts. The defaults give three starts with 50 trials
   each. Both accepted and rejected trials count. Return the lowest exact
   objective among the refined starts and the affine baseline.

With `max_iter=0` the fitter scores the perturbed starts without refining
them. The affine baseline has a separate budget of 100 trials and uses
`tol`. With `dim=1` the affine fit is the entire model. It gets
`100 + max_iter` trials and a tolerance of $10^{-15}$.

## Spectral Gauss–Newton step

An iteration proposes a step with a cheap quadratic approximation. The
acceptance test uses the actual loss and penalty, plus a computable bound
on how much the local model could improve. The same test works for every
combination of the supported losses and penalties.

### Loss information

For one example, let $z$ be the current prediction, $r=z-y$,
$m=\max(\lvert r\rvert,\delta)$ and $\sigma(z)=1/(1+\exp(-z))$. The table
gives the initial slope $a$, the metric weight $w$ and the allowed slopes
$I$ before averaging over examples.

| Loss | Initial slope | Weight | Allowed slopes |
|---|---|---|---|
| Squared error | $2r$ | $2$ | $\{2r\}$ |
| Absolute error | $r/m$ | $1/m$ | $[-1,1]$ |
| Binary log loss | $\sigma(z)-y$ | $\sigma(z)\sigma(-z)$ | $\{\sigma(z)-y\}$ |

A single rule covers all three rows. Let
$\sigma_I(v)=\max_{b\in I}bv$. The first-order loss change for a predicted
increment $t$ is $\sigma_I(r+t)-\sigma_I(r)$. This gives $a t$ for a
singleton and exactly $|r+t|-|r|$ for absolute error.

At a residual $v$, the chosen slope has error $\sigma_I(v)-av$. Its
mean over examples is written $E$. The initial clipped slopes satisfy
$E(\boldsymbol r)\le\delta/4$. The same function of the residual computes
the [stopping bound and model gap](moreau.md#complete-one-square).

### Spectral curvature

Write $\boldsymbol E$ for the change in the example's matrix. Its predicted
output change is $t=\langle\nabla f_\tau,\boldsymbol E\rangle$. Let
$\boldsymbol v$ be the eigenvector at index $k$ and $\boldsymbol u$ the
one at $k-\operatorname{sign}(a)$. The gap $b$ between the pair is floored
at $\max(\tau,\sqrt{\epsilon_{\rm mach}})$. Put
$\pi=\boldsymbol v^\top\boldsymbol E\boldsymbol v$,
$\chi=\boldsymbol u^\top\boldsymbol E\boldsymbol u$ and
$\omega=\boldsymbol u^\top\boldsymbol E\boldsymbol v$. The solver averages

$$
\frac{w}{2}t^2 + \frac{|a|}{8b}\left[(\pi-\chi)^2+4\omega^2\right]
$$

to build its positive semidefinite metric. The pair term is the curvature
of a shifted two-dimensional envelope at width $2b$. It vanishes for zero
slope or a missing neighbor. The eigensolver may choose any orthonormal
basis at a tie. That choice can affect the metric. For positive width it
leaves the prediction and gradient unchanged.

### Rank-one relaxation

Write $\boldsymbol g$ and $\boldsymbol B$ for the linear coefficient and
positive semidefinite curvature in packed coordinates.
The last accepted step $\boldsymbol s$ may still point downhill under the
current slope and penalty dual estimate. In that case, relax the curvature
along $\boldsymbol s$ using

$$
\widehat{\boldsymbol B}=\boldsymbol B-
\frac{2}{3}\frac{(\boldsymbol B\boldsymbol s)(\boldsymbol B\boldsymbol s)^\top}
{\boldsymbol s^\top\boldsymbol B\boldsymbol s}.
$$

This allows a longer step in a productive direction while retaining at least
one third of the curvature in every direction. Skip the correction if the
step no longer points downhill or its curvature is lost in roundoff. More
precisely, the denominator must exceed
$\epsilon_{\rm mach}\max(1,\operatorname{tr}\boldsymbol B)\|\boldsymbol s\|_2^2$.
The same roundoff scale $\epsilon_{\rm mach}\max(1,\operatorname{tr}\boldsymbol B)$
sets the lower limit on damping.

### Penalty and trial acceptance

The penalty $P$ is a support function of a linear map $\boldsymbol D$ that
returns individual matrices and pairwise differences. One dual budget
$\alpha$ applies to the sum of nuclear norms in each block. A feature
matrix forms a block by itself. The dual vector is empty for `alpha=0`.

Let $\boldsymbol x$ denote packed coefficients. With damping $\mu$ and
$\rho=(\mu+\alpha)/\max(1,\|\boldsymbol D\|_2)$, factor

$$
\boldsymbol H=\widehat{\boldsymbol B}+\mu\boldsymbol I+
\rho\boldsymbol D^\top\boldsymbol D.
$$

Each attempt uses one Cholesky factorization and up to 12 penalty
projections. A feasible dual point bounds improvement at fixed loss slopes
by $U_0$. Projecting it and recovering the coefficients gives a trial with
gain $G_0$ in that same model. Compute its exact penalty once, including
any grouped differences changed by recovery. Reuse this value for scoring.
Stop projecting as soon as $U_0$ meets the goal or $U_0-G_0\le G_0$.

1. **Check the bound.** Stop if $U=U_0+E(\boldsymbol r)$ meets the
   tolerance. Set the next clipping radius to $U_0$ floored at machine
   epsilon. The initial radius is the starting objective with the same floor.
2. **Screen the proposal below the cap.** If the slope error exceeds
   both the new radius and the goal, rebuild at this center with tighter
   slopes. Otherwise, if $G_0<U_0/2$, increase damping and retry.
3. **Score the trial.** Accept a strict decrease of at least
   $\sqrt{\epsilon_{\rm mach}}\,U$ in the actual regularized objective.
   Divide damping by three if the drop reaches $G_0$ and triple it
   otherwise. A new center always uses its own damping bounds.
4. **Handle rejection.** Triple damping up to the
   [analytic cap](moreau.md#why-retries-terminate). At the cap, hold
   the metric fixed and update the loss slopes with the same raw step
   used for the last penalty projection.

Damping starts at the mean curvature weight divided by five times the
packed matrix width. Roundoff can make a nearly singular Gram matrix
indefinite. A failed factorization below the cap uses the same damping
increase as a rejected proposal and spends no trial. Failure at the cap
ends this run without a convergence certificate.

## Fit diagnostics

| Attribute | Meaning |
|---|---|
| `initialization_objectives_` | Initial scores for all starts, or the affine score at dimension one |
| `initial_loss_`, `initial_objective_` | Starting values of the best nonlinear run |
| `loss_curve_`, `objective_curve_` | Values after each accepted step of that run |
| `objective_`, `used_affine_` | Returned model's objective and whether the affine baseline won |
| `n_iter_`, `n_evaluations_` | Total nonlinear trials and evaluations, including one initial evaluation per start |
| `n_accepted_`, `affine_iterations_` | Accepted steps in the best nonlinear run and trials in the separate affine solve |
| `model_decrease_`, `duality_gap_` | Upper bound on local model decrease and its difference from the candidate decrease |
| `converged_`, `message_` | Result and explanation of the local stopping test |

Losses use original target units. Objectives include the penalty in standardized
coordinates. The objective decreases on accepted steps, even when the data loss
increases. `SpectralNeuron.loss_` is the loss name. The direct fitter's `loss_`
is the numeric loss of the returned model.

Curves and stopping diagnostics describe the best nonlinear run even when
the affine baseline wins. With `dim=1` the affine fit supplies the initial
values and stopping diagnostics, and both curves are empty. An accepted step
clears the bound and gap until the next local model is built.

The solver stops successfully when the bound $U$, including the mean
supporting-line error, is at most $\mathrm{tol}\max(1,F)$. Exhausting
a positive budget or hitting a numerical limit before that test succeeds
triggers `ConvergenceWarning`. The bound concerns the current damped model.
At fixed positive width, accumulation points of accepted iterates are
directionally stationary in exact arithmetic if there are infinitely many
accepted steps. The same holds for successful stops as tolerance tends to
zero on a common initial sublevel set. At zero width the argument applies
locally where the selected eigenvalues are simple. Unregularized logistic loss on
separable data has no finite minimizer.

## Computational cost

The solver caches distinct products of pairs of input columns and combines
them with eigenvector products in batches. This avoids storing three full
Jacobians. After the $O(Nd^3)$ eigensolve, the windows cost $O(N_a d^2)$
and forming the dense gradients costs $O(N_a d^3)$ for the $N_a$ affected
samples. With $M=pd(d+1)/2$ free parameters, the input cache costs
$O(Np^2)$ memory, the dense curvature costs $O(M^2)$ memory and each
Cholesky factorization takes $O(M^3)$ work. Large feature counts and matrix
dimensions can make this solver expensive.
