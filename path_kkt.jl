# Newton variables at a path point are ordered (y, u, x, s, λ_pf, z).
# Only (y, u) couple adjacent points. The remaining variables are private.

const PATH_KKT_BACKWARD_TOL = 1e-10

# Assemble both triangles directly from the nonzero blocks. Sparse LU and
# the full-system residual check use the same CSC matrix in all backends.
function _assemble_path_kkt(Hu, Hx, Jpf, G, spacing_diag, spacing_edge,
                            node_curvature, edge_curvature, z, s, dim_u, nx)
    nodes = length(Hu)
    nc = length(s[1])
    bs = 1 + dim_u + 2nx + 2nc
    entries = 2 * (sum(SA.nnz, Hu) + sum(SA.nnz, Hx) + sum(SA.nnz, Jpf) +
                   sum(SA.nnz, G)) + nodes * (9dim_u + 3nc)
    rows = sizehint!(Int[], entries)
    cols = sizehint!(Int[], entries)
    values = sizehint!(Float64[], entries)
    function add!(i, j, value)
        push!(rows, i)
        push!(cols, j)
        push!(values, value)
        if i != j
            push!(rows, j)
            push!(cols, i)
            push!(values, value)
        end
    end
    function add_block!(block, row_offset, col_offset)
        for j in axes(block, 2), p in SA.nzrange(block, j)
            add!(row_offset + SA.rowvals(block)[p], col_offset + j, SA.nonzeros(block)[p])
        end
    end
    for k in 1:nodes
        y = (k-1)*bs + 1
        slack = y + dim_u + nx
        pf = slack + nc
        dual = pf + nx
        add_block!(Hu[k], y, y)
        add_block!(Hx[k], y + dim_u, y + dim_u)
        add_block!(Jpf[k], pf, y)
        add_block!(G[k], dual, y)
        for i in 1:nc
            add!(slack+i, slack+i, z[k][i] / s[k][i])
            add!(dual+i, slack+i, 1.0)
        end
        for j in 1:dim_u
            add!(y+j, y+j, node_curvature[k])
            add!(y+j, y, spacing_diag[k][j])
            if k < nodes
                slope = -spacing_edge[k][j]
                add!(y+bs, y+j, slope)
                add!(y+bs+j, y, slope)
                add!(y+bs+j, y+j, -edge_curvature[k+1])
            end
        end
    end
    return SA.sparse!(rows, cols, values, nodes*bs, nodes*bs)
end

struct CondensedPathNode
    diagonal::Matrix{Float64}
    reduced_rhs::Vector{Float64}
    response::Matrix{Float64}
    coupling::SA.SparseMatrixCSC{Float64,Int}
    factor::SA.UMFPACK.UmfpackLU{Float64,Int}
end

function _condense_path_node(M, rhs, block_size, width, k)
    offset = (k - 1) * block_size
    shared = offset+1:offset+width
    private = offset+width+1:offset+block_size
    coupling = M[private, shared]
    factor = lu(M[private, private]; check=false)
    issuccess(factor) || return nothing
    response = factor \ [Matrix(coupling) rhs[private]]
    diagonal = Matrix(M[shared, shared]) - coupling' * view(response, :, 1:width)
    reduced_rhs = rhs[shared] - coupling' * view(response, :, width+1)
    return CondensedPathNode(diagonal, reduced_rhs, response, coupling, factor)
end

# LAPACK band storage has kl spare rows for fill from partial pivoting.
function _put_path_band!(band, center, rows, cols, block)
    for (j, col) in enumerate(cols), (i, row) in enumerate(rows)
        band[center + row - col, col] = block[i, j]
    end
end

function _condense_path_nodes(M, rhs, block_size, width, parallel)
    nodes = length(rhs) ÷ block_size
    condense(k) = _condense_path_node(M, rhs, block_size, width, k)
    blocks = Vector{Union{Nothing,CondensedPathNode}}(undef, nodes)
    if parallel && Threads.nthreads() > 1 && nodes > 1
        Threads.@threads :greedy for k in 1:nodes
            blocks[k] = condense(k)
        end
    else
        for k in 1:nodes
            blocks[k] = condense(k)
        end
    end
    return blocks
end

function _factor_path_band(blocks, M, block_size, width)
    nodes = length(blocks)
    order = nodes * width
    bandwidth = min(2width - 1, order - 1)
    center = 2bandwidth + 1
    band = zeros(3bandwidth + 1, order)
    for k in 1:nodes
        cols = (k-1)*width+1:k*width
        _put_path_band!(band, center, cols, cols, blocks[k].diagonal)
        if k < nodes
            shared = (k-1)*block_size+1:(k-1)*block_size+width
            edge = Matrix(M[shared .+ block_size, shared])
            next_cols = cols .+ width
            _put_path_band!(band, center, next_cols, cols, edge)
            _put_path_band!(band, center, cols, next_cols, edge')
        end
    end
    _, pivots = LAPACK.gbtrf!(bandwidth, bandwidth, order, band)
    return (; band, pivots, bandwidth, order)
end

# Each last response column holds the private solve for this right-hand side.
function _recover_path_step!(step, blocks, shared_step, block_size, width)
    for k in eachindex(blocks)
        offset = (k-1)*block_size
        x = view(shared_step, (k-1)*width+1:k*width)
        step[offset+1:offset+width] = x
        recovered = view(step, offset+width+1:offset+block_size)
        response = blocks[k].response
        copyto!(recovered, view(response, :, width+1))
        mul!(recovered, view(response, :, 1:width), x, -1.0, 1.0)
    end
    return step
end

function _schur_path_step(M, rhs, block_size, width; parallel=USE_PARALLEL)
    blocks = _condense_path_nodes(M, rhs, block_size, width, parallel)
    any(isnothing, blocks) && return nothing
    F = try
        _factor_path_band(blocks, M, block_size, width)
    catch e
        e isa LAPACKException || rethrow()
        return nothing
    end
    solve_band!(b) = LAPACK.gbtrs!('N', F.bandwidth, F.bandwidth, F.order, F.band, F.pivots, b)
    shared_rhs = reduce(vcat, [block.reduced_rhs for block in blocks])
    step = _recover_path_step!(similar(rhs), blocks, solve_band!(shared_rhs), block_size, width)
    initial_error = _path_backward_error(M, step, rhs)
    initial_error <= PATH_KKT_BACKWARD_TOL && return step
    isfinite(initial_error) || return nothing

    # Refine against the full KKT equations using the existing local and band
    # factors. This also corrects cancellation during private-variable recovery.
    residual = _path_refinement_residual(M, step, rhs)
    for k in eachindex(blocks)
        offset = (k-1)*block_size
        block = blocks[k]
        private_rhs = view(residual, offset+width+1:offset+block_size)
        private_step = view(block.response, :, width+1)
        ldiv!(private_step, block.factor, private_rhs)
        reduced = view(shared_rhs, (k-1)*width+1:k*width)
        copyto!(reduced, view(residual, offset+1:offset+width))
        mul!(reduced, block.coupling', private_step, -1.0, 1.0)
    end
    step .+= _recover_path_step!(residual, blocks, solve_band!(shared_rhs), block_size, width)
    return _path_backward_error(M, step, rhs) <= PATH_KKT_BACKWARD_TOL ? step : nothing
end

# Compensated dot products are only needed on a failed backward-error check.
# TwoSum recovers the rounded addition error and FMA recovers the product error.
function _path_refinement_residual(M, x, rhs)
    residual = copy(rhs)
    low = zeros(length(rhs))
    for j in axes(M, 2), p in SA.nzrange(M, j)
        i = SA.rowvals(M)[p]
        a = SA.nonzeros(M)[p]
        term = -a * x[j]
        old = residual[i]
        hi = old + term
        part = hi - old
        low[i] += ((old - (hi - part)) + (term - part)) + fma(-a, x[j], -term)
        residual[i] = hi
    end
    return residual .+= low
end

# Componentwise backward error in the original (uncondensed) equations.
# One large barrier diagonal can mask errors in other rows in a normwise test.
function _path_backward_error(M, x, rhs)
    all(isfinite, x) || return Inf
    residual = copy(rhs)
    scale = abs.(rhs)
    rows = SA.rowvals(M)
    values = SA.nonzeros(M)
    for j in axes(M, 2)
        for p in SA.nzrange(M, j)
            i = rows[p]
            term = values[p] * x[j]
            residual[i] -= term
            scale[i] += abs(term)
        end
    end
    worst = 0.0
    for i in eachindex(rhs)
        isfinite(residual[i]) && isfinite(scale[i]) || return Inf
        if scale[i] > 0
            worst = max(worst, abs(residual[i]) / scale[i])
        end
    end
    return worst
end

function _factor_path_lu(M, previous; check=true)
    # UMFPACK can reuse its ordering while choosing new numerical pivots.
    # Values crossing zero can also change the stored sparsity pattern.
    if !isnothing(previous) && previous.colptr == M.colptr && previous.rowval == M.rowval
        factor = lu!(previous.factor, M; check=false)
        if !issuccess(factor)
            factor = lu(M; check)
        end
    else
        factor = lu(M; check)
    end
    return (; factor, M.colptr, M.rowval)
end

# Eliminate the local pairs [σ I; I 0] for the inequality slacks and duals.
# The retained controls, voltages and equality multipliers still form an
# indefinite, sparse path system. There is no division by a small σ.
function _condensed_path_step(M, rhs, bs, width, n_con, previous)
    nx = (bs - width - 2n_con) ÷ 2
    offsets = 0:bs:length(rhs)-1
    primal = 1:(width + nx)
    local_slack = (last(primal) + 1):(last(primal) + n_con)
    local_pf = (last(local_slack) + 1):(last(local_slack) + nx)
    retained = vcat(primal, local_pf)
    keep = [o + i for o in offsets for i in retained]
    slack = [o + i for o in offsets for i in local_slack]
    dual = slack .+ (n_con + nx)
    G = M[dual, keep]
    σ = [M[i,i] for i in slack]
    reduced = M[keep, keep] + G' * (Diagonal(σ) * G)
    all(isfinite, SA.nonzeros(reduced)) || return nothing
    cache = _factor_path_lu(reduced, previous; check=false)
    issuccess(cache.factor) || return nothing
    function solve(b)
        kept_step = cache.factor \ (b[keep] + G' * (σ .* b[dual] - b[slack]))
        slack_step = b[dual] - G * kept_step
        x = similar(b)
        x[keep] = kept_step
        x[slack] = slack_step
        x[dual] = b[slack] - σ .* slack_step
        return x
    end
    step = solve(rhs)
    err = _path_backward_error(M, step, rhs)
    err <= PATH_KKT_BACKWARD_TOL && return (step, cache)
    isfinite(err) || return nothing
    step .+= solve(_path_refinement_residual(M, step, rhs))
    return _path_backward_error(M, step, rhs) <= PATH_KKT_BACKWARD_TOL ? (step, cache) : nothing
end

function _solve_path_kkt(M, rhs, block_size, width, solver, previous, n_con=0)
    if solver === :condensed
        if n_con > 0
            result = _condensed_path_step(M, rhs, block_size, width, n_con, previous)
            isnothing(result) || return result
        end
    elseif solver === :schur
        step = _schur_path_step(M, rhs, block_size, width)
        if !isnothing(step)
            return step, previous
        end
    elseif solver !== :sparse_lu
        throw(ArgumentError("unknown path KKT solver $solver"))
    end
    cache = _factor_path_lu(M, previous)
    factor = cache.factor
    step = factor \ rhs
    error_before = _path_backward_error(M, step, rhs)
    for _ in 1:3
        error_before <= PATH_KKT_BACKWARD_TOL && break
        refined = step + factor \ _path_refinement_residual(M, step, rhs)
        error_after = _path_backward_error(M, refined, rhs)
        error_after < error_before || break
        step, error_before = refined, error_after
    end
    return step, cache
end
