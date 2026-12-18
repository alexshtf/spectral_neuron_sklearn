# How spectral neurons work

A spectral neuron combines learned symmetric matrices using the input features
as weights, then returns one eigenvalue.

$$
\boldsymbol A(\boldsymbol x) = \boldsymbol A_0 + \sum_{i=1}^{n} x_i \boldsymbol A_i,
\qquad f(\boldsymbol x) = \lambda_k(\boldsymbol A(\boldsymbol x)).
$$

With `dim=1`, this reduces to an intercept plus a weighted sum of features.
Eigenvalues are indexed from zero in ascending order. The default selects
`dim // 2`. Choosing the smallest or largest gives a concave or convex function,
respectively. See [*The Spectral Neuron*, §4](https://arxiv.org/html/2608.08003v2#S4)
for the theory and the [README](../README.md) for usage.

## Feature strengths

The fitted `SpectralNeuron.feature_strengths_` array has shape
`(n_features_in_,)` and contains the spectral norms $\|\boldsymbol A_i\|_2$
of the learned feature matrices, excluding $\boldsymbol A_0$. Each value
bounds the change in the raw eigenvalue output when only that feature changes.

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
selected eigenvalue.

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
relaxation (SGN-R1) for both the affine fit and the nonlinear starts.

1. Fit a dimension-one model from zero. Embed each coefficient $\beta_i$
   as $\boldsymbol A_i=\beta_i\boldsymbol I$. Every eigenvalue gives the
   same affine prediction, and both kinds of penalty retain their values.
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

The solver builds a quadratic model of the loss, keeps the penalty exact
and accepts a trial only when the true objective decreases. A trial that
delivers its predicted decrease reduces damping for the next step.
The same loop handles every loss and penalty.

For one example, let $z$ be the selected eigenvalue and $\boldsymbol v$
its unit eigenvector. The local loss model uses a slope $a$, a curvature
weight $w$ and a supporting-line error $e$. Write $r=z-y$,
$m=\max(\lvert r\rvert,\delta)$ and $\sigma(z)=1/(1+\exp(-z))$.

| Loss | $a$ | $w$ | $e$ |
|---|---|---|---|
| Squared error | $2r$ | $2$ | $0$ |
| Absolute error | $r/m$ | $1/m$ | $\lvert r\rvert-ar$ |
| Binary log loss | $\sigma(z)-y$ | $\sigma(z)\sigma(-z)$ | $0$ |

For all three losses, $\ell(z+t,y)\geq\ell(z,y)+at-e$. For absolute
error, $e\leq\delta/4$. The initial radius $\delta$ equals the
starting objective. Each new quadratic uses the previous bound on possible
decrease as its radius. Machine epsilon is the lower limit in both cases.
Trial scores always use the exact loss.

A change in the coefficients perturbs the example's matrix by $\boldsymbol E$.
For a simple eigenvalue its first-order change is
$\pi=\boldsymbol v^\top\boldsymbol E\boldsymbol v$.
A nearby eigenvalue can limit this step. Take the neighbor with index
$h=k-\operatorname{sign}(a)$ in the direction of decreasing loss. Let
$\boldsymbol u$ be its eigenvector, $b$ the eigenvalue gap,
$\chi=\boldsymbol u^\top\boldsymbol E\boldsymbol u$ and
$\omega=\boldsymbol u^\top\boldsymbol E\boldsymbol v$.
The local model for the change in loss averages the following expression
over the training examples.

$$
a\pi+\tfrac12 w\pi^2+
\frac{\lvert a\rvert}{8b}\left[(\pi-\chi)^2+4\omega^2\right].
$$

The last term discourages closing a small gap or rotating the eigenvectors
too far. It vanishes for zero slope or a missing neighbor. The solver uses
the basis returned by `eigh` at ties and floors the gap at the square root
of machine epsilon. This is a local approximation to the full spectrum.

### Rank-one relaxation

Write $\boldsymbol g$ and $\boldsymbol B$ for the linear coefficient and
positive semidefinite curvature of this model in packed coordinates.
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

Let $\boldsymbol D$ extract ungrouped feature matrices and all within-group
differences. Each ungrouped matrix has a dual nuclear-norm budget of $\alpha$.
All differences in a group share one such budget. A single feature is a
two-level group whose other level is fixed to zero. The bias is free.
For $\alpha=0$ the operator has zero rows.

The solver adds $\mu\boldsymbol I+\rho\boldsymbol D^\top\boldsymbol D$
to the relaxed curvature, with $\rho=(\mu+\alpha)/\max(1,\|\boldsymbol D\|_2)$.
The extra term makes $\rho$ a safe step size for projected dual ascent.
Damping $\mu$ starts at one fifth of the mean loss curvature divided by
the number of packed entries per matrix. The same factor of three controls
the directional relaxation and changes to damping.

Call the damped curvature $\boldsymbol H$ and let $\boldsymbol c$ denote
the current packed coefficients. A candidate step $\boldsymbol s$ has
predicted decrease

$$
G=\alpha\left[R(\boldsymbol c)-R(\boldsymbol c+\boldsymbol s)\right]
-\boldsymbol g^\top\boldsymbol s
-\tfrac12\boldsymbol s^\top\boldsymbol H\boldsymbol s.
$$

A feasible dual point gives an upper bound $U$ on the best possible
decrease in this model. The gap $U-G$ bounds how much more a better
step could achieve. The solver reuses a Cholesky factorization for up
to 12 projections, stopping early if the gap is at most $G$ or $U$
meets the tolerance. It carries the last dual point into the next attempt.

1. If the mean slope error exceeds both the tolerance and the next radius,
   rebuild the model at the same point. The new radius is less than a
   quarter of the previous one because the error is at most $\delta/4$.
2. Stop when $U$ meets the tolerance. Success also requires the mean slope
   error to meet it. A numerical limit can prevent further refinement.
3. Score the trial only if the gap is at most $G$. Accept any strict decrease
   of the exact penalized objective. Only exact trial scores consume the budget.
4. Keep one third of the damping when the exact decrease reaches the
   prediction $G$, and triple it otherwise. An accepted trial can therefore
   increase damping. Reuse the quadratic when retrying with more damping
   at the same point.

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

The solver stops successfully when both the model decrease bound and the
mean supporting-line error are at most $\mathrm{tol}\max(1,F)$. Exhausting
a positive budget or hitting a numerical limit before that test succeeds
triggers `ConvergenceWarning`. A small local bound cannot certify stationarity
at eigenvalue ties or absolute-error kinks. Unregularized logistic loss on
separable data has no finite minimizer.

## Computational cost

The solver caches distinct products of pairs of input columns and combines
them with eigenvector products in batches. This avoids storing three full
Jacobians. With $M=pd(d+1)/2$ free parameters, the input cache costs
$O(Np^2)$ memory, the dense curvature costs $O(M^2)$ memory and each
Cholesky factorization takes $O(M^3)$ work. Large feature counts and matrix
dimensions can make this solver expensive.
