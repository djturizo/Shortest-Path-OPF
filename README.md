### Syntax

    run_case(case_dir::String;
    u_start=nothing, u_end=nothing,
    μ=1e-5, μ_large=0.0125, K=9, rng::MersenneTwister=MersenneTwister(),
    print_str=false, print_K=false, disable_msgs=false, kkt_solver=:sparse_lu);
    
This function compues the shortest path between two feasible points of the [MATPOWER](https://github.com/MATPOWER/matpower) OPF test case with file address specified by the String `case_dir`, and outputs the tuple `(max_violation, max_violation_after, path_diff_pc, fobj_diff_pc, total_time)` with values corresponding to the metrics used in out [paper](https://arxiv.org/abs/2408.02172). Keyword arguments `u_start` and `u_end` are the starting and ending points of the desired path, respectively. If the endpoints are not provided, `u_start` is taken as the solution of the minimum losss problem, and `u_end` is taken as the solution of the ACOPF problem. Keyword arguments `μ` and `μ_large` are the barrier parameters for the shorest path step and feasible path step of the algorithm, respectively; they should not be changed unless you know what you are doing. Keywrod argument `K` is the number of breakpoints used to compute the shortest path. Keyword argument `rng` (deprecated, not in use) specifies a Mersenne Twister RNG object, in case seed control is needed for replicability (defaults to `MersenneTwister()` a standard, uncontrolled instance of type `MersenneTwister`). Keyword argument `disable_msgs` disables warning messages if set to `true`. Keyword arguments `print_str` and `print_K` are not for public use and should be left as `false`.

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

### Newton solvers

The default `kkt_solver=:sparse_lu` factors the full Newton system with UMFPACK and reuses its symbolic analysis when the sparsity pattern repeats. Two optional CPU methods exploit the path structure. `:condensed` eliminates the inequality slacks and multipliers before sparse factorization. `:schur` eliminates the variables private to each knot and solves the remaining banded system with LAPACK. Each method checks the componentwise backward error against the original equations. The structured solvers retry with full sparse LU if their pivots fail or their corrected step exceeds the error tolerance.

Run the CPU regression tests or compare complete path solves against another checkout from the repository root. The benchmark reports median elapsed time and cumulative Julia allocations over three warm trials, with the same endpoints for all methods.

```sh
julia --project=. -t2 test/runtests.jl
julia --project=. -t2 benchmark/path.jl pglib_opf_case500_goc /path/to/upstream-checkout
```

To vary the length of the block chain, pass `--knots=31` to `benchmark/path.jl`. To test larger linear systems independently of nonlinear convergence, run `julia --project=. -t2 benchmark/newton_step.jl pglib_opf_case2383wp_k`. It replays two consecutive Newton systems and checks the backward error of each CPU method. Pass `--gpu` in the GPU environment to check cuDSS as well.

An optional NVIDIA backend uses cuDSS with numerical matching and the same full-equation check. After instantiating the root project, instantiate the GPU environment with `julia --project=gpu -e "using Pkg; Pkg.instantiate()"`. Start Julia with `julia --project=gpu -t2` from the repository root and run the following. Use one solver instance for both stages of a path so cuDSS can reuse its analysis. [CUDSS.jl](https://github.com/exanauts/CUDSS.jl)

```julia
push!(LOAD_PATH, pwd())
include("barrier_case_time_v2.jl")
include("path_kkt_cudss.jl")
run_case("MATPOWER/case9dongchan.m"; kkt_solver=PathKKTCUDA.CuDSSSolver())
```

Run `julia --project=gpu -t2 test/cudss.jl` for the GPU tests. The benchmark accepts `--gpu` in that environment to include cuDSS in the comparison.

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
