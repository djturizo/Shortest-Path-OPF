# How many control knots does a feasible path need?

For a **given polyline**, a verified interior violation identifies an edge that must change. Inserting collinear points keeps exactly the same edge. If its two endpoint controls and states must be retained, a detour needs at least one new movable knot on that edge. A certified detour with one new knot proves that one is both necessary and sufficient under that restriction. If the existing interior knots can move, the same violation gives no positive lower bound on the number of additional knots.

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

equal-arclength pieces and $N-1$ interior knots. To see this, interpolate the reference at spacing $h=L/N$. For any unit vector, the projection of the interpolation error vanishes at both ends and has second derivative bounded in magnitude by $\kappa$. Applying the scalar bound in both directions gives an error at most $\kappa h^2/8$. Taking the supremum over unit vectors gives the same bound for the Euclidean distance. Every chord therefore stays in the feasible neighborhood. The formula requires bounds on a reference route. It guarantees existence of this interpolant. A node-only optimization may select a shorter, infeasible polyline on the same mesh.

For example, consider the exterior of the open unit disk and two points on the circle subtending an angle $0<\theta<\pi$. Every continuously feasible path has length at least $\theta$, since radial projection onto the circle cannot increase length there. For any finite $N$, the equally spaced nodes on the shorter circular arc have equal chord lengths and total polygon length $2N\sin(\theta/(2N))<\theta$. Thus **every global minimizer** of the uniform node-only problem in this example is continuously infeasible for every finite $N$. The maximum chord penetration tends to zero as $N$ increases. This example uses closed engineering limits.

## A scalar control obstruction

With one scalar control $u$, each connected regular power-flow component is a graph over an interval of $u$. Indeed the implicit equation gives $dx/du=-F_x^{-1}F_u$. Its locally unique maximal solutions have disjoint graphs, and each graph is open in the regular solution manifold by the implicit function theorem. A connected component is therefore just one such graph. On any path from the initial root to the final control, $u$ must assume every intermediate value. A validated interior violation on the initial branch at such a value rules out every regular feasible path with these endpoints in this scalar control subspace. The code reports `:scalar_control_obstruction` only for an interior witness tied to the initial branch. A violation on an excursion outside the endpoint interval can instead require moving the overshooting knots.

On the two-bus case, holding $w=|V|^2=1$ forces a crossing of $p=0$, where the two voltage roots give $Q=0$ and $Q=2$. Both violate the generator's $0.01\le Q\le0.50$ limits. With $w$ available as a second control and the four original waypoints locked, the solver inserted one knot at net injection $p=0$ and $w\approx1.04313$. With the two original interior knots free, it found a certified detour with zero additions.

## Using the repair

    proof = SP.certify_path(case, v; u0)
    proof.mesh
    repair = SP.repair_path_mesh(case, v, tvec; u0, max_added_points=4,
                                 preserve_waypoints=true)
    repair.status, repair.certified_additional, repair.attempts

The default allows existing interior knots to move. With pinned waypoints, the solver first checks the original edges. Each distinct proved crossing contributes one to `fixed_lower_bound`. If this exceeds the budget, the report can give that lower bound before any new control points are tried. Otherwise the solver repairs affected edges and verifies the assembled route on the shared endpoint states. When the verified count attains the lower bound, `minimum_proved` is true.

The returned `tvec` preserves the original time slots in fixed-waypoint mode. A detour can change segment speeds at those times. `constant_speed_tvec` supplies the arclength parameterization when all control segments have positive length. The verified output is a feasible witness with the reported point count. The local optimizer supplies no global optimality guarantee.
