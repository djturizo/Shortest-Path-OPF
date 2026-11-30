using Test, LinearAlgebra, SparseArrays, Random
module Driver
include(joinpath(@__DIR__, "..", "barrier_case_time_v2.jl"))
end
import .Driver.ShortestPathOPF as SP
using .Driver.ShortestPathOPF: _schur_path_step, _assemble_path_kkt, _solve_path_kkt,
    _path_backward_error, _path_refinement_residual, PATH_KKT_BACKWARD_TOL,
    _quadratic_jacobian_map, _weighted_hessian_map, _quadratic_value_gradient,
    _weighted_derivative, _line_rate_derivatives!

@testset "Variable-block, symmetric indefinite path KKT solves" begin
    rng = MersenneTwister(1604)
    for nodes in (1, 2, 7, 8), width in (1, 3)
        bs = width + 5
        M = spzeros(nodes*bs, nodes*bs)
        for k in 1:nodes
            rows = (k-1)*bs+1:k*bs
            block = randn(rng, bs, bs)
            M[rows, rows] = block + block' + Diagonal([isodd(i) ? 9.0 : -9.0 for i in 1:bs])
            if k < nodes
                shared = first(rows):first(rows)+width-1
                edge = randn(rng, width, width)
                M[shared .+ bs, shared] = edge
                M[shared, shared .+ bs] = edge'
            end
        end
        rhs = randn(rng, nodes*bs)
        expected = Matrix(M) \ rhs
        for parallel in (false, true)
            step = _schur_path_step(M, rhs, bs, width; parallel)
            @test step ≈ expected
            @test _path_backward_error(M, step, rhs) < 1e-12
        end
    end
end

@testset "Slack-pair condensation, assembly and residual compensation" begin
    rng = MersenneTwister(21)
    d, nx, nc = 2, 2, 3
    width, bs = 1+d, 1+d+2nx+2nc
    for K in (1, 4)
        Hu = [sparse(tril(randn(rng,d,d))) for _ in 1:K]
        Hx = [sparse(tril(randn(rng,nx,nx))) for _ in 1:K]
        J = [sparse(randn(rng,nx,d+nx)) for _ in 1:K]
        G = [sparse(randn(rng,nc,d+nx)) for _ in 1:K]
        grad = [randn(rng,d) for _ in 1:K]
        edge_grad = [randn(rng,d) for _ in 1:K-1]
        edge = randn(rng,K+1)
        node = edge[1:end-1] + edge[2:end]
        z = [ones(nc) for _ in 1:K]
        s = [[1.0, 1e4, 1e-4] for _ in 1:K]
        M = _assemble_path_kkt(Hu,Hx,J,G,grad,edge_grad,node,edge,z,s,d,nx)
        lower = zeros(K*bs,K*bs)
        for k in 1:K
            y = (k-1)*bs+1
            u, x = y+1:y+d, y+d+1:y+d+nx
            p = first(u):last(x)
            sl = last(x)+1:last(x)+nc
            pf = last(sl)+1:last(sl)+nx
            dual = last(pf)+1:last(pf)+nc
            lower[u,y] = grad[k]
            lower[u,u] = Hu[k] + node[k]*I
            lower[x,x] = Hx[k]
            lower[sl,sl] = Diagonal(z[k] ./ s[k])
            lower[pf,p] = J[k]
            lower[dual,p] = G[k]
            lower[dual,sl] = Matrix(I,nc,nc)
            if k < K
                lower[y+bs,u] = -edge_grad[k]
                lower[u .+ bs,y] = -edge_grad[k]
                lower[u .+ bs,u] = -edge[k+1]*Matrix(I,d,d)
            end
        end
        @test Matrix(M) ≈ Symmetric(lower,:L)
        rhs = randn(rng,K*bs)
        x, cache = _solve_path_kkt(M,rhs,bs,width,:condensed,nothing,nc)
        @test size(cache.factor,1) == K*(bs-2nc)
        @test x ≈ Matrix(M) \ rhs
        @test _path_backward_error(M,x,rhs) <= PATH_KKT_BACKWARD_TOL
        y, reused = _solve_path_kkt(M,-rhs,bs,width,:condensed,cache,nc)
        @test reused.factor === cache.factor
        @test y ≈ -x
    end
    # The Gram product overflows although the original equations are finite.
    M = sparse([0.0 0 1e160; 0 1 1; 1e160 1 0])
    b = [0.0,1.0,2.0]
    x, cache = _solve_path_kkt(M,b,3,1,:condensed,nothing,1)
    @test size(cache.factor) == size(M)
    @test _path_backward_error(M,x,b) <= PATH_KKT_BACKWARD_TOL
    A = sparse([1e16 1.0 -1e16])
    @test _path_refinement_residual(A, ones(3), [0.0]) == [-1.0]
end

@testset "Packed quadratic and line-limit derivatives" begin
    A = sparse([2.0 0 1 0; 0 0 0 0; 1 0 3 0; 0 0 0 0])
    B = sparse([0.0 1 0 0; 1 0 0 0; 0 0 0 0; 0 0 0 0])
    J = sparse([0.0 0 0 0; -1 0 0 1])
    x, w = [1.1,0.2,-0.1,0.4], [1.5,-0.7]
    grad_map = _quadratic_jacobian_map([A,B],J)
    hess_map = _weighted_hessian_map([tril(A),tril(B)],4)
    q, grad = _quadratic_value_gradient(grad_map,x)
    g = A*x
    v2, dv = x[1]^2+x[3]^2, [2x[1],0,2x[3],0]
    @test q ≈ [dot(x,A,x),dot(x,B,x)]/2
    H = _weighted_derivative(hess_map,[v2*w[1],w[2]])
    _line_rate_derivatives!(H,grad,[1],x,q,w,2)
    @test grad[:,1] ≈ v2*g + q[1]*dv
    @test grad[:,2] ≈ B*x + J[2,:]
    @test Symmetric(H,:L) ≈ w[1]*(v2*A + g*dv' + dv*g' + q[1]*Diagonal([2,0,2,0])) + w[2]*B
    @test last(_quadratic_value_gradient(grad_map,x))[:,1] ≈ g
end

@testset "Restricted pivots and full-system fallback" begin
    # No within-node private pivot exists, although the full KKT is invertible.
    M = sparse([0.0 1; 1 0])
    rhs = [2.0, 3.0]
    @test isnothing(_schur_path_step(M, rhs, 2, 1))
    step, cache = _solve_path_kkt(M, rhs, 2, 1, :schur, nothing)
    @test step == [3.0, 2.0]
    # A zero local interface pivot can use a row from the neighboring node.
    band_pivot = sparse([0.0 0 1 0; 0 -1 0 0; 1 0 0 0; 0 0 0 2])
    b = [1.0, -2.0, 3.0, 4.0]
    @test _schur_path_step(band_pivot, b, 2, 1) ≈ band_pivot \ b
    singular = sparse([0.0 0; 0 1])
    @test isnothing(_schur_path_step(singular, rhs, 2, 1))
    @test_throws SingularException _solve_path_kkt(singular, rhs, 2, 1, :schur, cache)

    same = sparse([0.0 -4; -4 0])
    x, same_cache = _solve_path_kkt(same, rhs, 2, 1, :sparse_lu, cache)
    @test x ≈ same \ rhs
    @test same_cache.factor === cache.factor
    # Same nnz, different positions.
    changed = sparse([1.0 0; 0 2])
    x, new_cache = _solve_path_kkt(changed, rhs, 2, 1, :sparse_lu, same_cache)
    @test x ≈ changed \ rhs
    @test new_cache.factor !== same_cache.factor
    @test _path_backward_error(sparse([1e18 0; 0 1.0]), [1.0, 0], [1e18, 1.0]) == 1.0
end

@testset "Dongchan path through the public driver" begin
    # Straight-line violation, final violation, path difference and length increase.
    expected = (0.0278700440, -6.264813e-7, 85.33161134, 34.39082372)
    cd(dirname(@__DIR__)) do
        for options in ((;), (; kkt_solver=:condensed), (; kkt_solver=:schur))
            result = Driver.run_case("MATPOWER/case9dongchan.m"; K=9, options...)
            @test all(isapprox(a, b; atol=1e-9, rtol=1e-8)
                      for (a, b) in zip(result[1:4], expected))
        end
    end
end

@testset "Projected controls and branch thermal limits" begin
    file = joinpath(@__DIR__, "..", "MATPOWER", "pglib_opf_case14_ieee.m")
    case = SP.load_case(file, [2, 3], reshape([0.6, 0.8], 2, 1), [0.1, 0.2])
    f = SP.make_functions(case, 1e-6)
    @test !isempty(case.opf_x.rate_con_buses)
    u, x = [0.1], copy(case.qc_data.x0)
    rng = MersenneTwister(31)
    x .+= 0.01 .* randn(rng, length(x))
    z = rand(rng, f.n_opf_u + f.n_opf_x)
    λ = rand(rng, length(x))
    du, dx = [0.7], normalize(randn(rng, length(x)))
    h = 1e-5
    evaluate(t) = f.point_oracle(f, u + t*du, x + t*dx, λ, z)
    g, pf, Ju, Jx, Pu, Px, Hu, Hx = evaluate(0.0)
    values = f.point_oracle(f, u, x)
    @test values[1] ≈ g
    @test values[2] ≈ pf
    plus, minus = evaluate(h), evaluate(-h)
    @test (plus[1] - minus[1]) / (2h) ≈ vcat(Ju*du, Jx*dx) rtol=1e-6
    @test (plus[2] - minus[2]) / (2h) ≈ Pu*du + Px*dx rtol=1e-6
    function lagrangian_gradient(output)
        _, _, Ju, Jx, Pu, Px = output
        return vcat(Ju' * z[1:f.n_opf_u] + Pu' * λ, Jx' * z[f.n_opf_u+1:end] + Px' * λ)
    end
    difference = (lagrangian_gradient(plus) - lagrangian_gradient(minus)) / (2h)
    @test difference ≈ vcat(Symmetric(Hu, :L)*du, Symmetric(Hx, :L)*dx) rtol=1e-6
end
