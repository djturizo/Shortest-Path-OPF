# From the repository root:
# julia --project=. -t2 benchmark/path.jl pglib_opf_case200_activ [upstream_checkout] [--knots=31] [--gpu]
using LinearAlgebra, Printf, Random, Statistics

const ROOT = dirname(@__DIR__)
push!(LOAD_PATH, ROOT)  # Also allow running with --project=gpu.
import PowerModels, Memento
include(joinpath(ROOT, "shortest_path_v2.jl"))
module Baseline end

function prepare_case(mod, name)
    controls = name == "case9dongchan" ? collect(2:3) : nothing
    return mod.load_case(joinpath(ROOT, "MATPOWER", name * ".m"), controls)
end

function path_endpoints(case, name)
    if name == "case9dongchan"
        return [0.5, 0.5], [1.5, 1.3], case.qc_data.u0
    end
    u0, _, u1, _ = ShortestPathOPF.get_endpoints(case.mpc, case, 1e-6, MersenneTwister(1))
    idx = case.ind_u
    return u0[idx] + case.PdQd[idx], u1[idx] + case.PdQd[idx], u0
end

function solve_path(mod, case, grid, endpoints; kwargs...)
    a, b, u0 = endpoints
    tolerance = 1e-6
    v, beta, _, _, data, restoration = mod.get_feasible_path(case, a, b, grid,
        1e-3, tolerance, 1e-8, 100, 20, 0.0125, 1e-6, u0; kwargs...)
    beta < tolerance || error("Restoration stopped at relaxation $beta")
    isnothing(data) && return (; v, restoration, shortest=0)
    # Restoration returns unrelaxed inequalities. The final barrier uses g - tol.
    if length(data) > 2
        for g in data[1]
            g .-= tolerance
        end
    end
    f = mod.make_functions(case, tolerance, 1e-8, 20, u0)
    v, flag, _, _, shortest = mod.get_shortest_path(f, grid, v;
        μ=1e-5, path_data=data, kwargs...)
    flag == 1 || error("Shortest-path stage returned $flag after $shortest iterations")
    return (; v, restoration, shortest)
end

function benchmark_case(name; baseline=false, gpu=false, interior_knots=9)
    interior_knots >= 1 || throw(ArgumentError("A path needs at least one interior knot"))
    mod = ShortestPathOPF
    case = prepare_case(mod, name)
    endpoints = path_endpoints(case, name)
    grid = collect(range(0.0, 1.0; length=interior_knots + 2))
    @printf("%s, %d interior knots\n", name, interior_knots)
    runs = Pair{String,Function}[]
    if baseline
        upstream = Baseline.ShortestPathOPF
        original = prepare_case(upstream, name)
        push!(runs, "upstream" => () -> solve_path(upstream, original, grid, endpoints))
    end
    for method in (:sparse_lu, :condensed, :schur)
        push!(runs, string(method) => () -> solve_path(mod, case, grid, endpoints; kkt_solver=method))
    end
    if gpu
        push!(runs, "cuDSS" => () -> solve_path(mod, case, grid, endpoints;
                                                kkt_solver=PathKKTCUDA.CuDSSSolver()))
    end

    # The reference and timings cover both barrier stages. Endpoint OPFs,
    # warmup, the independent feasibility checks and plotting are excluded.
    reference = first(runs).second()
    timings = [Float64[] for _ in runs]
    allocations = [Int[] for _ in runs]
    oracle = mod.make_functions(case, 0.0, 1e-8, 20, endpoints[3])
    for (label, run) in runs
        result = run()
        knots = collect(eachcol(reshape(result.v, :, length(grid))))
        g, pf = oracle.path_oracle(oracle, knots)
        violation = maximum(maximum, g)
        mismatch = maximum(r -> norm(r, Inf), pf)
        difference = norm(result.v - reference.v, Inf)
        @printf("%s %s iterations=%d+%d max_g=%.3e max_pf=%.3e max_delta=%.3e\n",
                name, label, result.restoration, result.shortest, violation, mismatch, difference)
        @assert violation <= 1e-6 && mismatch <= 1e-3 && difference <= 1e-6
        flush(stdout)
    end
    for trial in 1:3, i in circshift(eachindex(runs), trial)
        GC.gc()
        sample = @timed runs[i].second()
        push!(timings[i], sample.time)
        push!(allocations[i], sample.bytes)
    end
    for (i, (label, _)) in enumerate(runs)
        @printf("%s %-10s median %.3f s, %.3f GiB allocated\n",
                name, label, median(timings[i]), median(allocations[i]) / 2^30)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    Memento.setlevel!(PowerModels._LOGGER, "error")
    gpu = "--gpu" in ARGS
    args = filter(!=("--gpu"), ARGS)
    interior_knots = 9
    knots_arg = findfirst(startswith("--knots="), args)
    if !isnothing(knots_arg)
        interior_knots = parse(Int, chopprefix(popat!(args, knots_arg), "--knots="))
    end
    1 <= length(args) <= 2 || error("Usage: path.jl CASE [upstream_checkout] [--knots=N] [--gpu]")
    if length(args) == 2
        Base.include(Baseline, joinpath(abspath(args[2]), "shortest_path_v2.jl"))
    end
    if gpu
        include(joinpath(ROOT, "path_kkt_cudss.jl"))
    end
    benchmark_case(args[1]; baseline=length(args) == 2, gpu, interior_knots)
end
