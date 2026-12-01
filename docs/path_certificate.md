# Certifying a continuous OPF path

**Guarantee.** If the Julia verifier returns **certified**, the reported piecewise-affine control path has a continuous voltage solution joining the validated endpoint roots. The power-flow Jacobian stays nonsingular and every engineering inequality encoded in the loaded case holds at every parameter value. The claim uses the stored model coefficients and original limits, including any active bounds. The supplied voltages are numerical approximations to the enclosed roots.

## A certificate for one edge

In rectangular coordinates write $F(x,u)=f(x)-u$, where each component of $f$ is an affine function plus $\tfrac12 x^\top H_jx$. Here $u$ is the full input after the solver's affine embedding of the free controls. All vector and induced matrix norms below are infinity norms. Let $a,b$ be the numerical voltages at the ends of an edge, $d=b-a$, $p(s)=a+sd$, $u(s)=(1-s)u_a+su_b$, and $\tau=s(1-s)$ for $s\in[0,1]$. Quadratic expansion gives the **exact residual identity**

$$
F(p(s),u(s))=(1-s)F(a,u_a)+sF(b,u_b)-\tau D,\qquad
D_j=\tfrac12 d^\top H_jd.
$$

Choose a numerical inverse $A$ of the voltage Jacobian at $a$. Let $\eta$ bound the larger of $\|AF(a,u_a)\|$ and $\|AF(b,u_b)\|$, and let $C$ bound $\|AD\|$. Take $\delta$ at least as large as both certified endpoint root radii. The verifier seeks $R\ge0$ such that, throughout the balls $T_s$ of radius $r(s)=\delta+R\tau$ about $p(s)$,

$$
\|I-AJ(z)\|\le q<1,\qquad
\eta\le(1-q)\delta,\qquad C\le(1-q)R.
$$

These are finite checks. The Jacobian $J=Df$ is affine in voltage. Its defect along the predictor is bounded by the larger endpoint defect $q_0$. The constant Hessians give $M\ge\sup_{\|e\|\le1}\|A\,DJ[e]\|$, so $q=q_0+M(\delta+R/4)$ bounds the defect throughout every ball. The code uses absolute row sums to bound $M$.

**Proof.** For fixed $s$, set $N_s(z)=z-AF(z,u(s))$. The mean-value inequality on $T_s$ makes $N_s$ a contraction with factor $q$. The residual identity gives

$$
\|N_s(z)-p(s)\|\le q\,r(s)+\eta+C\tau\le r(s).
$$

Thus $N_s$ maps the closed ball to itself and has a unique fixed point there. The bound $\|I-AJ\|<1$ makes $AJ$ invertible by the Neumann series. Since both matrices are square, $A$ and $J$ are invertible, so the fixed point solves $F=0$ and is regular. Iterating from $p(s)$ gives continuous functions of $s$ converging uniformly to that root, with error at most $q^k(\delta+R/4)$ after $k$ iterations. The root therefore varies continuously. At each end the tube contains a separately isolated endpoint root. Uniqueness identifies the two roots there.

## Operating limits and shared knots

The verifier bounds every control constraint on the full control chord and every state constraint over the voltage tube. For a quadratic, the three degree-two Bernstein coefficients bound its values along the predictor. The endpoint gradient norms and constant Hessian then bound the Taylor remainder for every voltage within the tube radius. For a branch rating, the verifier encloses squared voltage and squared current and takes the interval product to bound squared apparent power. A nonpositive upper bound for every residual proves all the inequalities. A strictly positive lower bound at an isolated prescribed knot or a branch-validated interior point proves a violation.

The knot root enclosure uses the same contraction argument at a single parameter value. Its residual and Jacobian defect are verified there. At shared knots, both adjacent tubes contain that same enclosed root. Their lifts therefore agree and concatenate into a continuous feasible lift. Verification may bisect a difficult edge, apply the same checks to both halves, and identify their common midpoint root. The control action on the original edge is preserved.

## Why adaptive repair has the same proof

Take any finite sequence of proposed meshes, including proposals that depend on earlier violation witnesses or estimates. Fix the candidate selected for return. A successful repair has passed the preceding test for **every edge of that candidate**. When it repairs several pinned edges separately, the implementation checks the assembled path again. The concatenation proof applies directly to the final mesh, regardless of how its knots were chosen. If a later optimization fails certification, the solver can retain an earlier certified candidate. If there is no certified candidate, it reports failure. In adaptive mode the driver also checks exact equality of the squared edge speeds on the prescribed time grid. If enforcing that equality changes any control, the OPF proof is repeated on the changed path. A successful repair therefore establishes both continuous OPF feasibility and global constant speed. The adaptive search may exhaust its budget, and any shortest-path optimality or minimum-point claim requires a separate argument. [Point-count bounds and examples](path_mesh_refinement.md)

## Numerical interpretation

Outward-rounded binary64 intervals enclose each arithmetic operation used for proof decisions. Numerical Newton solves and inverses supply candidate centers and preconditioners. A proof comparison uses the enclosing bounds on both sides, with exact rational fallback for inconclusive arithmetic under the remaining budget. A singular or unisolated root, an exhausted budget, or an undecided constraint can produce **unresolved**. A proposed path receives success only on **certified**. [Julia implementation](../path_tube.jl)
