# How many control knots does a feasible path need?

For a **given polyline**, a verified interior violation identifies an edge that must change. Inserting collinear points keeps exactly the same edge. If its two endpoint controls and states must be retained, a detour needs at least one new movable knot on that edge. One new knot proves sufficiency for the timed problem only if the entire assembled route also passes the global speed test. If the existing interior knots can move, the same violation gives no positive lower bound on the number of additional knots.

## What the Julia report measures

The `mesh` field of `certify_path` refers to the reported edge and constraint. The verifier stops at the first proved violation. `minimum_if_waypoints_fixed` and `estimated_additional` are local to that edge. An inconclusive root, time limit, or verification-depth limit gives no control-point count. A violation at a fixed endpoint must be addressed at that operating point. At a movable knot, the first repair is to reposition it.

For an interior witness at local parameter $t$, let $g_a,g_b$ be the numerical endpoint residuals for the implicated row, with negative values feasible, and let $v>0$ be its certified residual lower bound at $t$. The report estimates a curvature scale in normalized edge coordinates from its departure from the endpoint interpolant.

$$
 \widehat B=\frac{2\{v-[(1-t)g_a+tg_b]\}}{t(1-t)}, \qquad
 m=-\max(g_a,g_b).
$$

With positive endpoint slack $m$, the trial estimate for the number of **additional** knots is

$$
 \max\!\left(1,\ \left\lceil\sqrt{\widehat B/(8m)}\right\rceil-1\right).
$$

It assumes reoptimization can give the replacement knots comparable slack, length and directional curvature. One observed departure cannot bound the worst curvature in a different part of the feasible set. New constraint rows can become active. The implementation therefore tries one witnessed insertion at a time and reports the accepted count separately as `certified_additional`. A failed search returns no certified count.

The factor eight has a rigorous interpretation. On a regular power-flow branch, suppose the *reduced* residual $g$, including the implicit voltage response, satisfies $d^2 g/d\ell^2\ge-H$ along a proposed straight control segment of length $h$. Here $\ell$ is control-space distance along the segment. Subtract the endpoint linear interpolant and $H\ell(h-\ell)/2$ from $g$. The result is convex and vanishes at both ends. Thus, if both residuals are at most $-m$, the maximum is at most $-m+Hh^2/8$. A verified $H$ and positive $m$ give the sufficient length $h\le\sqrt{8m/H}$ for that row. The condition must hold for every replacement chord and every constraint, with the branch defined and regular. The fitted $\widehat B$ in the report is a heuristic substitute for $Hh^2$.

## Existence on a fine mesh

Suppose a feasible reference curve of control-space length $L$ is parameterized by arclength. Assume its closed $\rho$-neighborhood admits the same regular feasible branch, with $\rho>0$, and its second derivative has norm at most $\kappa$. There exists a feasible interpolating polyline with

$$
 N=\max\!\left(1,\left\lceil L\sqrt{\kappa/(8\rho)}\right\rceil\right)
$$

equal-arclength pieces and $N-1$ interior knots. To see this, interpolate the reference at spacing $h=L/N$. For any unit vector, the projection of the interpolation error vanishes at both ends and has second derivative bounded in magnitude by $\kappa$. Applying the scalar bound in both directions gives an error at most $\kappa h^2/8$. Taking the supremum over unit vectors gives the same bound for the Euclidean distance. Every chord therefore stays in the feasible neighborhood. The formula requires bounds on a reference route. It guarantees the OPF feasibility of this interpolant. Its chord speeds on the reference time grid still need checking. A node-only optimization may select a shorter, infeasible polyline on the same mesh.

For example, consider the exterior of the open unit disk and two points on the circle subtending an angle $0<\theta<\pi$. Every continuously feasible path has length at least $\theta$, since radial projection onto the circle cannot increase length there. For any finite $N$, the equally spaced nodes on the shorter circular arc have equal chord lengths and total polygon length $2N\sin(\theta/(2N))<\theta$. Thus **every global minimizer** of the uniform node-only problem in this example is continuously infeasible for every finite $N$. The maximum chord penetration tends to zero as $N$ increases. This example uses closed engineering limits.

## A scalar control obstruction

With one scalar control $u$, each connected regular power-flow component is a graph over an interval of $u$. Indeed the implicit equation gives $dx/du=-F_x^{-1}F_u$. Its locally unique maximal solutions have disjoint graphs, and each graph is open in the regular solution manifold by the implicit function theorem. A connected component is therefore just one such graph. On any path from the initial root to the final control, $u$ must assume every intermediate value. A validated interior violation on the initial branch at such a value rules out every regular feasible path with these endpoints in this scalar control subspace. The code reports `:scalar_control_obstruction` only for an interior witness tied to the initial branch. A violation on an excursion outside the endpoint interval can instead require moving the overshooting knots.

On the two-bus case, holding $w=|V|^2=1$ forces a crossing of $p=0$, where the two voltage roots give $Q=0$ and $Q=2$. Both violate the generator's $0.01\le Q\le0.50$ limits. With voltage available as a second control, one middle knot can restore OPF feasibility. The speed check rejects that pinned detour on its prescribed times.

## Using the repair

    proof = SP.certify_path(case, v; u0)
    proof.mesh
    repair = SP.repair_path_mesh(case, v, tvec; u0, max_added_points=4,
                                 preserve_waypoints=true)
    repair.status, repair.certified_additional, repair.attempts

The default allows existing interior knots to move. A successful repair returns the certified controls in `repair.path`, the prescribed times including any insertions in `repair.tvec`, the OPF proof in `repair.certificate.opf`, and exact squared speeds in `repair.speed.squared_speeds`. The compatibility field `constant_speed_tvec` gives the same grid on success. Failure returns no path or certified count. Rounding rational controls for export can change speed equality and calls for another check.

## Constant speed on the prescribed grid

For duration $h_i=t_{i+1}-t_i>0$, the squared speed is $s_i^2=(u_{i+1}-u_i)^T G(u_{i+1}-u_i)/h_i^2$. Here $G=I$ in ordinary control coordinates, and $G=Q^TQ$ if $Q$ embeds reduced coordinates in physical controls. Equation (15) holds everywhere on each open edge precisely when all these numbers are equal. The verifier uses exact rational arithmetic for this test. It takes binary floating-point inputs at their stored values and preserves exact rational inputs such as `1//3`. An OPF-certified incumbent goes through this check before an adaptive run can select it.

For free knots, take rational reflectors $H_i$ approximating the numerical edge directions, satisfying $H_i^T G H_i=G$. Solve $(\sum_i h_i H_i)v=u_{\rm end}-u_{\rm start}$ and use velocities $H_iv$. Their displacement sums to the prescribed endpoint difference, and their squared speeds all equal $v^TGv$. The implementation independently checks these identities on the returned controls and repeats the OPF proof on the corrected geometry. Singular constructions, insufficient clearance, or exhausted search budgets can leave the repair unresolved. [Implementation](../path_speed.jl)

For pinned knots, the triangle inequality gives a lower bound on the common speed from the fastest original chord. Every slower chord needs an insertion. If a fastest chord has a proved interior crossing, its detour must be strictly longer, so **every original interval** needs an insertion. For original chords of equal speed, the implementation can rotate and scale a repaired subdivision onto the other pinned intervals. It keeps their prescribed endpoints and times, then verifies the assembled route. More general pinned geometries can remain unresolved even with additional budget. `fixed_lower_bound` is a necessary count. Matching it with an accepted path proves minimality.

## Two-bus and nine-bus results

On the two-bus input stored in binary64, moving the existing interior knots gave exact common speed and continuous feasibility with zero additions. Pinning the four original knots and inserting one midpoint gave an OPF-feasible route with unequal speeds. The adaptive solver rejected it. On these literal inputs it also returned unresolved with a budget of three. This records the outcome of the search.

For the exact rational version of the example, the prescribed times are `[0, 1//3, 2//3, 1]`, generator controls are `[2//5, 4//5, 6//5, 8//5]`, and squared voltage is initially one. All three original chord speeds are exactly `6//5`. The middle chord has a proved crossing, so the common speed must increase and all three intervals must acquire an insertion. The solver certified the six-edge detour with one new knot at the midpoint of each interval. Three additions are necessary and sufficient for this pinned instance.

On the paper's connected nine-bus case, the solver certified all ten actions on the prescribed grid with zero additions. The standalone speed test found identical rational squared speeds on all actions. The rational OPF backend also verified the corrected restoration independently. In the second nine-bus variant, restoration produced no nodally feasible candidate for the tested endpoints.

### Warm timings

Measurements use Julia 1.12.4, a Ryzen 5 7600X3D, one Julia thread and one BLAS thread. Two-bus repair times are medians of five calls. Nine-bus verification times are medians of seven. Inputs were loaded before each series, and each operation was warmed up.

| Operation | Median |
| --- | ---: |
| Two-bus, zero-addition free repair and verification | 8.26 ms |
| Two-bus, reject the one-addition pinned repair on binary64 inputs | 7.37 ms |
| Two-bus, certify the three-addition pinned repair on exact thirds and setpoints | 10.60 ms |
| Nine-bus, exact speed comparison on ten corrected actions | 0.126 ms |
| Nine-bus, OPF and speed verification together on those actions | 13.96 ms |
| Nine-bus, correct and recertify an existing OPF-feasible restoration | 26.24 ms |

For a matched end-to-end comparison, both drivers used `max_added_points=0`, which permits moving existing knots. The benchmark alternates the old and new drivers across seven warm pairs and uses the solver-stage time returned by `run_case`. This includes the search to repair a rejected optimization candidate. A run with adaptive repair disabled measures a different workflow.

| 9-bus adaptive driver | Previous adaptive median | Joint adaptive median | Median of paired increases |
| --- | ---: | ---: | ---: |
| Run 1 | 977 ms | 1,017 ms | 30 ms |
| Run 2 | 977 ms | 1,026 ms | 52 ms |

The increase in paired solves was about 3–5% of the previous adaptive run time. The last column pairs individual observations before taking their median. For context, the nonadaptive OPF-only driver took 183 ms in the regression run. All 472 regression checks passed, including rejection of a speed discrepancy smaller than one binary64 unit of precision.

From an instantiated project, run the following commands with a local checkout of the previous adaptive implementation at `BASELINE_CHECKOUT` (commit `4f7507e`).

```sh
julia --project=. --startup-file=no -t 1 scripts/path_tube_selftest.jl
julia --project=. --startup-file=no -t 1 scripts/compare_path_repair.jl BASELINE_CHECKOUT
```
