# Moreau smoothing and descent

The fitter evaluates the chosen predictor and the original convex penalty
at every scored trial. It uses the exact derivative of the smoothed neuron.
A two-eigenvector approximation determines the proposed direction. A
separate bound on the full spectrum guarantees a safe damping level.

[Training and parameters](explanation.md) describes the public API.
The implementation is in [`_moreau.py`](../src/spectral_neuron/_moreau.py)
and [`_solver.py`](../src/spectral_neuron/_solver.py).

## The loop in brief

Keep the width fixed for the entire fit. At a center compute the
prediction and its exact Jacobian, then build the usual spectral
Gauss–Newton metric with rank-one relaxation. Let $U$ be the upper
bound on model improvement below. It splits into a bound $U_0$ for
fixed slopes and their mean supporting-line error $\bar e$.

```text
repeat at the current center
    propose a trial by solving the damped quadratic at feasible slopes
    form U = U₀ + mean slope error
    if U meets the tolerance, return the center
    if the error dominates below the cap, tighten the slopes and restart this pass
    if the proposal is accurate enough or damping is at the cap
        score the actual regularized objective
        if the drop is at least η U, accept and start a new center
    if already at the cap, project both sets of dual variables
    otherwise raise damping up to the cap
```

The [implementation details](explanation.md#penalty-and-trial-acceptance)
specify projection accuracy, slope refinement and damping after acceptance.
Ordinary trials can use a much smaller damping than a full majorization
step. The bound derived below supplies the cap for retries.

## Two projections from one table of windows

Use zero-based ascending eigenvalues $\lambda_0\le\cdots\le\lambda_{d-1}$
of $\boldsymbol W$ and set $r=d-k$. For width $\tau>0$ the shifted
Moreau approximation in [*When Eigenvalues Collide*](https://github.com/alexshtf/alexshtf.github.io/blob/ff1edee08927f317efed956ca2bb67c170a72865/_posts/2026-07-01-Spectrum-Moreau.md#L555-L595)
is

$$
\begin{aligned}
K_j &= \{\boldsymbol P:\boldsymbol 0\preceq\boldsymbol P\preceq\boldsymbol I,\
                 \operatorname{tr}\boldsymbol P=j\},\\
C_{j,\tau}(\boldsymbol W)
  &=\max_{\boldsymbol P\in K_j}
    \left\{\langle\boldsymbol P,\boldsymbol W\rangle+
          \frac{\tau}{2}(j-\|\boldsymbol P\|_F^2)\right\},\\
f_\tau(\boldsymbol W)&=C_{r,\tau}(\boldsymbol W)-C_{r-1,\tau}(\boldsymbol W).
\end{aligned}
$$

Completing the square gives the maximizer
$\nabla C_{j,\tau}=\Pi_{K_j}(\boldsymbol W/\tau)$.
In the eigenbasis, each projection clips shifted eigenvalues to $[0,1]$.
Use $z=\lambda_k$ and $v_i=\operatorname{clip}((\lambda_i-z)/\tau,-1,1)$.
The shifts for masses $r-1$ and $r$ both lie in $[0,1]$, because the
entry at $k$ is zero at one endpoint and one at the other. Values outside
the clipped range therefore have the same weight in both projections.

For $e=0,1$ compute

$$
s_e=\min_{0\le l\le k}\ \max_{k\le u<d}
     \frac{e+u-k-\sum_{i=l}^{u}v_i}{u-l+1},
\qquad q_i^e=\operatorname{clip}(v_i+s_e,0,1).
$$

To see why, let $s\in[0,1]$. The excess of the total clipped mass over
$r-1$ is

$$
\max_{l\le k}\sum_{i=l}^k(v_i+s)
-\max_{u\ge k}\sum_{i=k+1}^u(1-v_i-s).
$$

Sorted order puts each sum of positive parts in a contiguous window.
The first maximum includes index $k$ and the second admits the empty
sum. The excess reaches $e$ precisely when some left window beats every
right window by at least $e$. Solving those linear inequalities for $s$
gives the formula. The code shares the two prefix sums and window lengths.
This uses $O(d^2)$ work per affected row after the eigensolve.

With $\boldsymbol V$ the eigenvectors and
$\boldsymbol w=\boldsymbol q^1-\boldsymbol q^0$, the value and derivative are

$$
\begin{aligned}
f_\tau(\boldsymbol W)
 &= z+\tau\sum_i w_i\left[v_i+\frac{1-q_i^1-q_i^0}{2}\right],\\
\nabla f_\tau(\boldsymbol W)&=\boldsymbol V\operatorname{diag}(\boldsymbol w)\boldsymbol V^\top .
\end{aligned}
$$

The weights are nonnegative and sum to one. The quadratic correction in
the value matters. For example, the smooth largest eigenvalue of
$\operatorname{diag}(t,-t)$ at width one is

$$
|t|+\tfrac14\max(1-2|t|,0)^2.
$$

At $t=0$ both weights are $1/2$, yet the value is $1/4$.
At a multiple eigenvalue the weights are equal within its eigenspace,
so the gradient is independent of the chosen basis. When both adjacent
gaps are at least $\tau$, the projections are hard cutoffs,
$f_\tau=z$ and $\boldsymbol w$ has only one nonzero entry.

## Choosing a width

For every $i$, $v_i\le q_i^0\le q_i^1\le v_i+1$. Thus the absolute
value of the bracket in the prediction is at most $(1-w_i)/2$. This gives
a pointwise bound that is sharp at a full tie for the extreme ranks.

$$
|f_\tau-\lambda_k|
\le\frac{\tau}{2}(1-\|\boldsymbol w\|_2^2)
\le\frac{\tau}{2}(1-1/d).
$$

Let $F_\tau$ and $F_0$ be the two mean training losses plus the same
nonnegative penalty at identical coefficients. Put $h=\tau/2$ and
$m=\min(F_0,F_\tau)$. For absolute and binary logistic loss,
$|F_\tau-F_0|\le h$ by scalar Lipschitz continuity. For squared error,
the triangle inequality for the root mean square residual gives
$|F_\tau-F_0|\le 2h\sqrt m+h^2$. For any desired resolution $\epsilon>0$,
one rule works for all three losses.

$$
\tau=\frac{2\epsilon}{1+\sqrt{1+\epsilon}}
\quad\Longrightarrow\quad
|F_\tau-F_0|\le\epsilon\max(1,m).
$$

This choice solves $2h+h^2=\epsilon$. It keeps the two objectives close
everywhere, though the fitted coefficients can differ. The same estimate
holds for the two infima, even if a minimizer is not attained. To see
this, take a minimizing sequence for the smaller infimum. At each point
the larger of the two function values is at most the smaller value plus
$\epsilon$ times the maximum of one and that smaller value. Pass to the
limit along the sequence.

Larger widths are useful when smoothing is part of the intended model. Width zero is the
default and recovers the exact eigenvalue.

## A safe damping level

Write $\boldsymbol E$ for a symmetric perturbation and
$\boldsymbol E^\circ=\boldsymbol E-\operatorname{tr}(\boldsymbol E)\boldsymbol I/d$.
The projection onto $K_j$ is nonexpansive. Convexity and $1/\tau$ smoothness
therefore put the first-order remainder of $C_{j,\tau}$ in
$[0,\|\boldsymbol E^\circ\|_F^2/(2\tau)]$. Adding an identity shift changes
$C_{j,\tau}$ by a linear function, which explains the trace removal.

If the gap at the $j$-th cutoff is $b_j>\tau$, then $C_{j,b_j}$ has
the same value and gradient at the center and dominates $C_{j,\tau}$
everywhere. Indeed, at the center the hard top-$j$ projector solves both
projections, and $j-\|\boldsymbol P\|_F^2\ge0$ on $K_j$. This also
holds for $\tau=0$ whenever $b_j>0$. Use an infinite gap for $j=0,d$,
whose remainders vanish. The difference of the two remainders satisfies

$$
\left| f_\tau(\boldsymbol W+\boldsymbol E)-f_\tau(\boldsymbol W)
             -\langle\nabla f_\tau,\boldsymbol E\rangle \right|
\le \frac{\|\boldsymbol E^\circ\|_F^2}{2\max(\tau,\min(b_r,b_{r-1}))}.
$$

There is no extra factor of two because both remainders are nonnegative.
The same constant holds globally for the gradient at positive width.
Indeed, each reflected projection $2\Pi_{K_j}-\mathrm{Id}$ is nonexpansive
by firm nonexpansiveness of convex projection. Half the difference of
the two reflections equals the difference of the projections, so

$$
\|\nabla f_\tau(\boldsymbol W+\boldsymbol E)
     -\nabla f_\tau(\boldsymbol W)\|_F
\le \frac{\|\boldsymbol E^\circ\|_F}{\tau}.
$$

The prediction change is also at most $\|\boldsymbol E\|_{\rm op}$ by
the trace-one positive semidefinite gradient, or Weyl's inequality at zero width.

Let $\boldsymbol x$ denote all free coefficients packed isometrically,
$\boldsymbol X$ the design including the bias, $z_i$ the predictions,
$r_i=z_i-y_i$, and $\boldsymbol J$ the full prediction Jacobian. Define
the first-order loss changes by

$$
h_i(t)=\begin{cases}
\ell'_i(z_i)t & \text{for squared and logistic loss},\\
|r_i+t|-|r_i| & \text{for absolute loss}.
\end{cases}
$$

Put $P=\alpha R$ and define

$$
\begin{aligned}
q_{\boldsymbol x}(\boldsymbol s)
&=\frac1N\sum_i h_i((\boldsymbol J\boldsymbol s)_i)
                 +P(\boldsymbol x+\boldsymbol s)-P(\boldsymbol x),\\
\kappa&=\|\boldsymbol X\|_F^2/N,\qquad
A=\max(1,2\sqrt{NF_\tau(\boldsymbol x_{\rm initial})}),\\
b&=\max(\tau,\min_{i}\{b_{i,r},b_{i,r-1}\}),\qquad
L=\kappa(2+A/b).
\end{aligned}
$$

Every accepted center stays in the initial sublevel set. Its smooth
loss slopes are bounded by $A$, and their second derivatives are at most
two. For the absolute loss, changing the predicted increment to its
linearization costs at most the spectral remainder. Since
$\|\boldsymbol E_i\|_F\le\|\boldsymbol X_{i,:}\|_2\|\boldsymbol s\|_2$,
for every step

$$
F_\tau(\boldsymbol x+\boldsymbol s)-F_\tau(\boldsymbol x)
\le q_{\boldsymbol x}(\boldsymbol s)+\frac L2\|\boldsymbol s\|_2^2.
$$

Equivalently, intersect the quadratic prediction interval with the
operator-norm interval before bounding the loss. The same inequality
then holds for the worst loss over the intersection. The solver can
use this safe level only on difficult iterations and try a smaller
damping first.

## Why the global interval is a fallback

Using the same worst-case interval at **every** step can require a number
of updates proportional to $1/\tau$, even with an exact subproblem solver.
Consider absolute error without a penalty, scalar inputs $-1,0,0,1$ and
targets $y=|u|$. In the solver's units choose $0<\tau\le 1$ and start at

$$
\boldsymbol W(u)=-\tfrac{\tau}{4}\boldsymbol I+t u\boldsymbol Z,
\qquad \boldsymbol Z=\operatorname{diag}(1,-1),\qquad t=2.
$$

Use the smoothed largest eigenvalue. For $t\ge 3/2$ the central two
predictions are zero even though the eigenvalues coincide. The outer
two residuals are $r=t-1-\tau/4>0$. The mean loss is $r/2$.

Let $\boldsymbol A,\boldsymbol B$ be arbitrary symmetric changes to the
bias and feature matrix. Set $\boldsymbol E(u)=\boldsymbol A+u\boldsymbol B$
and $p(u)=\langle\nabla f_\tau(\boldsymbol W(u)),\boldsymbol E(u)\rangle$.
The earlier symmetric interval method minimizes

$$
\frac14\sum_{i=1}^4\left(
 |f_\tau(\boldsymbol W(u_i))-y_i+p(u_i)|
 +\frac{\|\boldsymbol E(u_i)^\circ\|_F^2}{2\tau}\right)
 +\frac{\gamma}{2}\left(\|\boldsymbol A\|_F^2+\|\boldsymbol B\|_F^2\right)
$$

for $\gamma>0$. Write $q=\operatorname{tr}(\boldsymbol A)/2$ and
$s=\langle\boldsymbol B,\boldsymbol Z\rangle/2$. The two central linear
changes are both $q$. The two outer changes average to $q+s$, so the
triangle inequality bounds their average absolute residual from below by
$|r+q+s|$. Averaging the squared trace-free changes gives
$\|\boldsymbol A^\circ\|_F^2+\|\boldsymbol B^\circ\|_F^2/2\ge s^2$.
Orthogonal projection bounds the damping from below by $\gamma(q^2+s^2)$.
All three bounds are attained by $\boldsymbol A=q\boldsymbol I$ and
$\boldsymbol B=s\boldsymbol Z$. The **unrestricted** subproblem thus reduces to

$$
\min_{q,s}\ \frac{|q|+|r+q+s|}{2}+\frac{s^2}{2\tau}+\gamma(q^2+s^2).
$$

The triangle inequality and positive damping force $q=0$. The remaining
minimizer is $s=-\min(r,\tau/(2+4\gamma\tau))$. The new model has the
same form with $t$ replaced by $t+s$. Reducing the original loss by
$1/4$ requires taking $t$ from $2$ to $3/2$ or less. Each update moves
by at most $\tau/2$, so this takes at least $1/\tau$ updates.

For $\tau=10^{-6}$ and $\gamma=1$, the exact count is 1,000,002.
Moreau SGN-R1 reached the same decrease on its first trial on this
example. The count for the interval method is analytic. This comparison
concerns the global symmetric radius at every step. It gives no lower
bound for tighter, gap-dependent intervals or for SGN-R1.

## What the neighbor term does

The Gauss–Newton term uses the full derivative $\boldsymbol J$.
The additional pair term comes from a different, local envelope.
For a two-by-two matrix of trace $2m$ and gap $g$, the shifted upper
envelope at width $\nu$ equals $m+\nu/4+g^2/(4\nu)$ for $g\le\nu$.
Negating the upper envelope of the negative matrix handles the lower
branch. Choose the lower neighbor if the slope $a>0$ and the upper
neighbor if $a<0$. Set $\nu=2b_{\rm pair}$, where $b_{\rm pair}$ is
the pair gap floored at the model width and a numerical floor.

A perturbation restricted to the pair has entries $\pi,\chi$ on the
diagonal and $\omega$ off it. Subtracting the local value and linear term,
and multiplying by the signed loss slope, leaves

$$
\frac{|a|}{8 b_{\rm pair}}\left[(\pi-\chi)^2+4\omega^2\right].
$$

This identity holds in the quadratic region. Continuing the quadratic
elsewhere yields a positive semidefinite metric. The global inequality
above uses all eigenvalues and does not depend on this local approximation
being an upper bound. A missing neighbor or zero slope contributes zero.

## A certificate from any feasible dual point

At one center use a fixed metric
$\boldsymbol H=\boldsymbol B+\mu\boldsymbol I+\rho\boldsymbol D^\top\boldsymbol D$,
where $\boldsymbol B$ includes the rank-one relaxation. Consider the
strongly convex model
$Q(\boldsymbol s)=q_{\boldsymbol x}(\boldsymbol s)+
\boldsymbol s^\top\boldsymbol H\boldsymbol s/2$.

The penalty is $P(\boldsymbol x)=\max_{\boldsymbol u\in K}
\langle\boldsymbol u,\boldsymbol D\boldsymbol x\rangle$.
Each feature or categorical block in $K$ has one budget $\alpha$ on
the sum of nuclear norms. Anchors are omitted from the free coordinates.
When $\alpha=0$, the operator and dual vector have zero rows.

For squared and logistic loss take $\beta_i=\ell'_i(z_i)$. For absolute
loss allow every $\beta_i\in[-1,1]$. Write $e_i=0$ in the smooth cases
and $e_i=|r_i|-\beta_i r_i$ for absolute loss. Thus
$h_i(t)=\max_{\beta_i}(\beta_i t-e_i)$.
The code stores slopes already divided by $N$. For any feasible
$(\boldsymbol\beta,\boldsymbol u)$ put

$$
\begin{aligned}
\boldsymbol c&=\boldsymbol J^\top\boldsymbol\beta/N+
                    \boldsymbol D^\top\boldsymbol u,\qquad
\boldsymbol d=-\boldsymbol H^{-1}\boldsymbol c,\\
U&=\frac1N\sum_i e_i+P(\boldsymbol x)
       -\langle\boldsymbol u,\boldsymbol D\boldsymbol x\rangle
       -\frac12\boldsymbol c^\top\boldsymbol d .
\end{aligned}
$$

Fixing the two dual variables and minimizing the resulting quadratic in
$\boldsymbol s$ gives $-U$. Hence $0\le-\min Q\le U$ even if the
inner loop is truncated. Minimizing $U$ over the two compact convex dual
sets gives equality by convex duality. The recovered trial $\boldsymbol t$
need only satisfy

$$
F_\tau(\boldsymbol x)-F_\tau(\boldsymbol t)\ge\eta U>0.
$$

The implementation uses $\eta=\sqrt{\epsilon_{\rm mach}}$ as a small
fixed sufficient-decrease fraction. The trial score always uses the
actual predictor, loss and penalty. The local bound is deliberately one
sided. Strong convexity gives $\|\boldsymbol s_*\|_{\boldsymbol H}^2\le 2U$
for the exact minimizer of the model. A large metric can give small
predicted improvement far from a Euclidean stationary point.

### Why the slope error matters

Consider a bias-only fit with $d=3$, $k=1$ and absolute loss. Along
$\boldsymbol W=t\boldsymbol I$, the smooth prediction is $t$ at every
width. Set $\boldsymbol y=a(2,-1/2,-1/2)^\top$ for $a>0$.
At $t=0$ the loss and the initial clipping radius are both $a$.
The clipped slopes are $(-1,1/2,1/2)$, so their mean vanishes.
The corresponding quadratic alone would predict zero improvement.

The true median is $-a/2$. It decreases the objective from $a$ to
$5a/6$. Here the mean supporting-line error is precisely $a/6$,
so the corrected bound rules out a premature stop for smaller tolerances.
The [regression test](../tests/test_moreau.py) forces this situation at
the damping cap and checks that the joint update finds the median.

## Why retries terminate

Assume exact arithmetic, a fixed positive width, positive numerical floors,
a positive tolerance and no budget limit. Each rebuild caused by the
absolute-loss error reduces its radius by at least a factor of four, down
to its floor. After finitely many such rebuilds, repeated failed trials
reach the damping cap $\max(L,\text{roundoff floor})$ by geometric growth.
There the metric is frozen and $Q$ majorizes the actual objective change.

At the cap every retry takes between one and twelve penalty projections.
Only the last one also projects the loss slopes, using the same raw
$\boldsymbol d$ as that penalty projection. With $\theta=1/3$, let
$w_i$ be the nonnegative loss metric weights, and
$c_i=\theta w_i+\mu/\kappa$. The simultaneous updates are

$$
\begin{aligned}
\boldsymbol u^+&=\Pi_K\big(\boldsymbol u+\rho\boldsymbol D(\boldsymbol x+\boldsymbol d)\big),\\
\beta_i^+&=\Pi_{I_i}\big(\beta_i+c_i(r_i+(\boldsymbol J\boldsymbol d)_i)\big),
\end{aligned}
$$

where each $I_i$ is its allowed slope interval, a singleton for the
smooth losses. These are projected gradient steps on $U$, with step
sizes $\rho$ and $Nc_i$. In fact the rank-one relaxation preserves at
least a fraction $\theta$ of the full positive semidefinite metric, and
$\boldsymbol J^\top\boldsymbol J/N\preceq\kappa\boldsymbol I$.
Consequently

$$
\boldsymbol H\succeq
\rho\boldsymbol D^\top\boldsymbol D+
\boldsymbol J^\top\operatorname{diag}(c_i)\boldsymbol J/N .
$$

For $\boldsymbol C=[\boldsymbol D^\top,\boldsymbol J^\top/N]$ and
$\boldsymbol S=\operatorname{diag}(\rho\boldsymbol I,N\operatorname{diag}(c_i))$,
this says $\boldsymbol H\succeq\boldsymbol C\boldsymbol S\boldsymbol C^\top$.
Hence $\nabla^2 U=\boldsymbol C^\top\boldsymbol H^{-1}\boldsymbol C
\preceq\boldsymbol S^{-1}$ on the allowed coordinates. Projection
optimality and the quadratic expansion decrease $U$ by at least half
the squared $\boldsymbol S^{-1}$ norm of the update. The same argument
works on penalty coordinates alone.

If rejections persisted, those updates would vanish. The feasible sets
are compact, and a joint projection occurs at least once every twelve
updates. Every limit point just before a joint projection must be a
fixed point, hence dual optimal. The corresponding raw step approaches
the unique model minimizer. At a fixed point, the projection normal
divided by $\rho$ is exactly $\boldsymbol D(\boldsymbol x+\boldsymbol d)$.
The recovery map inverts this on all anchored free features and keeps
the raw bias. Its trial therefore has the same limit.

If $U_*=-\min Q>0$, the limiting true drop is at least $U_*$, so any
fixed $\eta<1$ eventually permits acceptance. If $U_*=0$, the bound
eventually passes any positive stopping tolerance.

## What convergence means

For any positive tolerance, the number of accepted steps before stopping
is at most $F_\tau(\boldsymbol x_{\rm initial})/(\eta\,\mathrm{tol})$.
The bound is too conservative for predicting runtime.
With zero tolerance, an infinite inner sequence may converge to a zero
model minimum without triggering an exact floating-point zero.

Along infinitely many accepted steps, summability of the decreases gives
$U_j\to0$. Metrics are bounded above by some $M\boldsymbol I$ because
the design is fixed, slopes are bounded, the radius and the pair gap have
positive floors, and the analytic cap is bounded at fixed positive width.
We can translate the certificate into a measure of stationarity that
does not depend on the proposal metric. For radius $a>0$, let

$$
\mathcal G_a(\boldsymbol x)=
-\min_{\|\boldsymbol s\|_2\le a} q_{\boldsymbol x}(\boldsymbol s).
$$

Write $U=E+\boldsymbol c^\top\boldsymbol H^{-1}\boldsymbol c/2$, with
$E\ge0$ the sum of the two supporting-line errors. Since
$q_{\boldsymbol x}(\boldsymbol s)\ge\boldsymbol c^\top\boldsymbol s-E$,
we have

$$
0\le\mathcal G_a(\boldsymbol x)
\le E+a\|\boldsymbol c\|_2\le U+a\sqrt{2MU}.
$$

In the first $T$ accepted steps at least one center has
$U\le F_\tau(\boldsymbol x_{\rm initial})/(\eta T)$.
This gives a worst-case $O(T^{-1/2})$ bound on the best such gap for
fixed $a$. The constants may be very large. This bound counts accepted
steps only and gives no wall-clock guarantee.

The gap is continuous in the center for positive width, by continuity
of $q$ and compactness of the comparison ball. Every accumulation point
of infinitely many accepted steps therefore has zero gap. Since
$q_{\boldsymbol x}$ is convex, vanishes at the origin and matches all
first-order directional derivatives of $F_\tau$, zero gap is equivalent
to $F_\tau'(\boldsymbol x;\boldsymbol v)\ge0$ in every direction.
The same argument applies to successful stops with tolerances tending
to zero and a common initial sublevel bound.

At width zero the argument is local to simple selected eigenvalues. At a
sharp tie the code uses the eigensolver's basis and a numerical fallback
for the cap. There is no stationarity guarantee at such a tie. No argument
here establishes global optimality or bounded iterates for separable
unregularized logistic fits. A finite trial budget can end before the
stopping test succeeds.
