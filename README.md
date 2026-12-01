### Syntax

    run_case(case_dir::String;
    u_start=nothing, u_end=nothing,
    μ=1e-5, μ_large=0.0125, K=9, rng::MersenneTwister=MersenneTwister(),
    print_str=false, print_K=false, disable_msgs=false,
    certificates=nothing, max_added_points=nothing, preserve_waypoints=false);
    
This function compues the shortest path between two feasible points of the [MATPOWER](https://github.com/MATPOWER/matpower) OPF test case with file address specified by the String `case_dir`, and outputs the tuple `(max_violation, max_violation_after, path_diff_pc, fobj_diff_pc, total_time)` with values corresponding to the metrics used in out [paper](https://arxiv.org/abs/2408.02172). Keyword arguments `u_start` and `u_end` are the starting and ending points of the desired path, respectively. If the endpoints are not provided, `u_start` is taken as the solution of the minimum losss problem, and `u_end` is taken as the solution of the ACOPF problem. Keyword arguments `μ` and `μ_large` are the barrier parameters for the shorest path step and feasible path step of the algorithm, respectively; they should not be changed unless you know what you are doing. Keywrod argument `K` is the number of breakpoints used to compute the shortest path. Keyword argument `rng` (deprecated, not in use) specifies a Mersenne Twister RNG object, in case seed control is needed for replicability (defaults to `MersenneTwister()` a standard, uncontrolled instance of type `MersenneTwister`). Keyword argument `disable_msgs` disables warning messages if set to `true`. Keyword arguments `print_str` and `print_K` are not for public use and should be left as `false`.

### Continuous path feasibility

The solver checks the interpolated control actions against the original OPF limits on one continuous, nonsingular power-flow branch. It checks the straight-line shortcut, the restoration and the final optimization. When centering yields a certified restoration and the final optimization violates a limit, the solver can return the restoration. With no certified path, the second return value is `Inf` and the length metrics are `NaN`. The five-value return interface is preserved. [Proof of the edge certificate and adaptive repair](docs/path_certificate.md)

```julia
include("barrier_case_time_v2.jl")
reports = Ref{Any}(nothing)
metrics = run_case("MATPOWER/case9dongchan.m"; certificates=reports)
reports[].selected  # e.g. :restored
```

For an existing packed path, call `SP.certify_path(case, v; u0)` with the same base controls used in the solve. The report gives `:certified`, `:violated`, or `:unresolved`. A proved violation includes the edge, local parameter, constraint row and a positive residual lower bound. The default uses outward-rounded binary64 intervals and can retry inconclusive arithmetic with exact rationals within the remaining budget. Use `arithmetic=:exact` to request exact arithmetic directly.

Set `max_added_points` in `run_case` to require both continuous OPF feasibility and exact global constant speed on the prescribed grid. Use `max_added_points=0` to allow only existing knots to move. In adaptive mode every retained candidate, including a restoration, must pass both checks. `reports[].repair.path` and `.tvec` carry the certified controls and times. `reports[].repair.speed.squared_speeds` gives the exact squared speed of every action. With `preserve_waypoints=true`, repair keeps the original operating points and their times. [Point counts, proof and timings](docs/path_mesh_refinement.md)

To check a specific path and schedule without running the optimizer, use `SP.certify_timed_path(case, v, tvec; u0)`. It accepts the exact rational controls returned by repair.

Run the two-bus and nine-bus tests and warm timings from the repository root.

```sh
julia --project=. --startup-file=no -t 1 scripts/path_tube_selftest.jl
```

For the OPF-only baseline on the paper's 9-bus obstacle case (nine interior knots), one complete check of the accepted path took **10.6 ms**. Exact rational checking of the identical path took **486–515 ms**. The verifier split the ten original edges 22 times to cover all of them. The solver kept its original nine interior knots.

Across two warm benchmark runs on a Ryzen 5 7600X3D with Julia 1.12.4 and one Julia/BLAS thread, the nodal solve took **137–150 ms** and the solver with certification and its centering retry took **193–194 ms**. The paired differences were **43 and 57 ms**. Timings exclude case loading and compilation. Each run reports medians of seven alternating calls per arithmetic backend and five full solves per setting. Tight operating limits and poorly conditioned power flows can require more subdivisions.

### Examples
If the dependencies are not installed we can use the sample project provided in `Project.toml` (it is not clean though):

    ]activate .
    instantiate
    
After instantiating the sample project, or if all dependencies are already installed, we can run the code directly. For example:

    include("barrier_case_time_v2.jl");
    max_violation, max_violation_after, path_diff_pc, fobj_diff_pc, total_time = run_case("MATPOWER/case9mod.m");

Or if you want to provide the endpoints manually you could write, for example:

    include("barrier_case_time_v2.jl");
    u_start = [0.5; 0.5];
    u_end = [1.5; 1.3];
    max_violation, max_violation_after, path_diff_pc, fobj_diff_pc, total_time = run_case("MATPOWER/case9dongchan.m"; u_start=u_start, u_end=u_end);

### Citation

    @misc{turizo2025discreteshortestpathsoptimal,
      title={Discrete Shortest Paths in Optimal Power Flow Feasible Regions}, 
      author={Daniel Turizo and Diego Cifuentes and Anton Leykin and Daniel K. Molzahn},
      year={2025},
      eprint={2408.02172},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2408.02172}, 
    }
