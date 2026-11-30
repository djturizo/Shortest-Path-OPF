push!(LOAD_PATH, normpath(joinpath(@__DIR__, "..")))
using Test, LinearAlgebra, SparseArrays, CUDA
include(joinpath(@__DIR__, "..", "shortest_path_v2.jl"))
include(joinpath(@__DIR__, "..", "path_kkt_cudss.jl"))
using .PathKKTCUDA
import .ShortestPathOPF as SP

@testset "cuDSS path pattern and guarded solves" begin
    CUDA.functional(true) || error("A working NVIDIA GPU is required")
    # Two knots, two rectangular voltage coordinates, one inequality per knot.
    bs, width, nc = 7, 1, 1
    M = spdiagm(collect(1.0:14.0))
    M[7,2] = M[2,7] = 0.5
    pattern = PathKKTCUDA.voltage_pattern(M, bs, width, nc)
    @test pattern == M
    @test nnz(pattern) > nnz(M)
    b = collect(1.0:14.0)
    backend = CuDSSSolver()
    x, cpu = SP._solve_path_kkt(M, b, bs, width, backend, nothing, nc)
    initial_system = backend.system
    @test !isnothing(initial_system) && isnothing(cpu)
    @test x ≈ M \ b
    # A connection appears at the other knot and the first one disappears.
    M[7,2] = M[2,7] = 0.0
    dropzeros!(M)
    M[14,10] = M[10,14] = 0.75
    x, cpu = SP._solve_path_kkt(M, b, bs, width, backend, cpu, nc)
    @test backend.system === initial_system && isnothing(cpu)
    @test x ≈ M \ b
    # A genuinely new inter-knot entry must cause reanalysis.
    M[8,1] = M[1,8] = 0.5
    x, cpu = SP._solve_path_kkt(M, b, bs, width, backend, cpu, nc)
    @test backend.system !== initial_system && isnothing(cpu)
    @test SP._path_backward_error(M, x, b) <= SP.PATH_KKT_BACKWARD_TOL

    # An inconsistent zero row must reach the full CPU factorization, which
    # reports singularity. A later path can start with fresh GPU matching.
    singular = spdiagm(0 => vcat(0.0, ones(13)))
    @test_throws SingularException SP._solve_path_kkt(singular, b, bs, width, backend, cpu, nc)
    @test isnothing(backend.system)
end
