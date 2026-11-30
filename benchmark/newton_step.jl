# Replay two consecutive Newton systems from a relaxed straight path. This
# exercises larger networks without requiring the nonlinear path to converge.
include("path.jl")
import .ShortestPathOPF as SP

struct RecordSystems
    systems::Vector{NamedTuple}
end

function SP._solve_path_kkt(M, rhs, bs, width, record::RecordSystems, prev, n_con)
    push!(record.systems, (; M, rhs, bs, width, n_con))
    return SP._solve_path_kkt(M, rhs, bs, width, :sparse_lu, prev, n_con)
end

function check_newton_steps(name; gpu=false)
    case = prepare_case(SP, name)
    a, b, u0 = path_endpoints(case, name)
    grid = collect(range(0.0, 1.0; length=11))
    knots, v = SP.get_straight_line_path(case, a, b, grid, 1e-8, 20, u0)
    f = SP.make_functions(case, 0.0, 1e-8, 20, u0)
    worst = maximum(maximum, f.path_oracle(f, knots)[1])
    SP.relax_constraints!(f, max(1e-6, worst + 1e-4))
    record = RecordSystems(NamedTuple[])
    SP.get_shortest_path(f, grid, v; μ=0.0125, iter_max=2, kkt_solver=record)
    length(record.systems) >= 2 || error("Expected two Newton systems")

    methods = gpu ? (:sparse_lu, :condensed, :schur, PathKKTCUDA.CuDSSSolver()) :
                    (:sparse_lu, :condensed, :schur)
    for method in methods
        cache = nothing
        label = method isa Symbol ? string(method) : "cuDSS"
        for (i, system) in enumerate(record.systems[1:2])
            (; M, rhs, bs, width, n_con) = system
            sample = @timed SP._solve_path_kkt(M, rhs, bs, width, method, cache, n_con)
            x, cache = sample.value
            err = SP._path_backward_error(M, x, rhs)
            @printf("%s step=%d order=%d %s %.3f s backward_error=%.2e\n",
                    name, i, length(rhs), label, sample.time, err)
            @assert err <= SP.PATH_KKT_BACKWARD_TOL
            flush(stdout)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    Memento.setlevel!(PowerModels._LOGGER, "error")
    gpu = "--gpu" in ARGS
    args = filter(!=("--gpu"), ARGS)
    length(args) == 1 || error("Usage: newton_step.jl CASE [--gpu]")
    if gpu
        include(joinpath(ROOT, "path_kkt_cudss.jl"))
    end
    check_newton_steps(only(args); gpu)
end
