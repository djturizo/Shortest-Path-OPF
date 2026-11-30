# Optional GPU backend. Include this after shortest_path_v2.jl in an
# environment with CUDA.jl 5.x and CUDSS.jl 0.6.x available.
module PathKKTCUDA

using CUDA, CUDSS
using SparseArrays: SparseMatrixCSC, findnz, nonzeros, nzrange, sparse
import ..ShortestPathOPF as SP

export CuDSSSolver

"""Use NVIDIA cuDSS. Create one instance per path to reuse analysis across restoration calls."""
mutable struct CuDSSSolver
    const guard::ReentrantLock
    system::Union{NamedTuple,Nothing}
    CuDSSSolver() = new(ReentrantLock(), nothing)
end

# A zero flow or flat voltage can remove a derivative at one knot. Every
# knot uses the same network. Reserve the observed bus connections for both
# rectangular voltage components at all knots, with zero numerical values.
function voltage_pattern(M, bs, width, nc)
    nx = (bs-width-2nc) ÷ 2
    n = nx ÷ 2
    rows, cols, vals = findnz(M)
    pattern_rows, pattern_cols = Int[], Int[]
    paired(i) = i <= width+n ? i+n : i-n
    for p in eachindex(vals)
        if rows[p] < cols[p] || (rows[p]-1) ÷ bs != (cols[p]-1) ÷ bs
            continue
        end
        i, j = mod1(rows[p],bs), mod1(cols[p],bs)
        width < j <= width+nx || continue
        if i <= width+nx
            for v in (i, paired(i)), w in (j, paired(j))
                push!(pattern_rows, max(v,w))
                push!(pattern_cols, min(v,w))
            end
        elseif i > bs-nc
            append!(pattern_rows, (i,i))
            append!(pattern_cols, (j,paired(j)))
        end
    end
    r, c, _ = findnz(sparse(pattern_rows,pattern_cols,trues(length(pattern_rows)),bs,bs))
    for offset in 0:bs:size(M,1)-1, k in eachindex(r)
        push!(rows, offset+r[k])
        push!(cols, offset+c[k])
        push!(vals, 0.0)
        if r[k] != c[k]
            push!(rows, offset+c[k])
            push!(cols, offset+r[k])
            push!(vals, 0.0)
        end
    end
    return sparse(rows, cols, vals, size(M)...)
end

function new_gpu_system(M, rhs)
    # Both triangles have identical entries. The full CSC arrays therefore
    # describe the same matrix in CSR, in the same numerical value order.
    pointers = CuArray(Int32.(M.colptr))
    columns = CuArray(Int32.(M.rowval))
    values = CuArray(nonzeros(M))
    b = CuArray(rhs)
    x = similar(b)
    solver = CudssSolver(pointers, columns, values, "G", 'F')
    cudss_set(solver, "use_matching", 1)
    cudss_set(solver, "ir_n_steps", 2)
    cudss("analysis", solver, x, b)
    # The cuDSS descriptor holds device pointers. Keep all owning arrays alive.
    return (; solver, pointers, columns, values, x, b, M.colptr, M.rowval,
            host_values=similar(nonzeros(M)))
end

# Derivatives can become exactly zero as a path moves. Keep entries that
# disappear as numerical zeros so the GPU can keep its symbolic analysis.
function values_in_pattern!(system, M)
    M.colptr == system.colptr && M.rowval == system.rowval && return nonzeros(M)
    values = fill!(system.host_values, 0.0)
    for col in axes(M, 2)
        slot = system.colptr[col]
        stop = system.colptr[col+1]
        for p in nzrange(M, col)
            row = M.rowval[p]
            while slot < stop && system.rowval[slot] < row
                slot += 1
            end
            (slot < stop && system.rowval[slot] == row) || return nothing
            values[slot] = nonzeros(M)[p]
            slot += 1
        end
    end
    return values
end

function expanded_pattern(system, M)
    pattern = SparseMatrixCSC(size(M)..., system.colptr, system.rowval,
                              zeros(length(system.rowval)))
    i, j, v = findnz(pattern)
    r, c, a = findnz(M)
    # sparse retains explicit zeros, including positions absent from M.
    return sparse(append!(i,r), append!(j,c), append!(v,a), size(M)...)
end

function gpu_solve(system)
    cudss("solve", system.solver, system.x, system.b)
    x = Array(system.x)
    return cudss_get(system.solver, "info") == 0 ? x : nothing
end

function gpu_step!(system, M, rhs)
    cudss("factorization", system.solver, system.x, system.b)
    CUDA.synchronize()
    cudss_get(system.solver, "info") == 0 || return nothing
    step = gpu_solve(system)
    isnothing(step) && return nothing
    err = SP._path_backward_error(M, step, rhs)
    err <= SP.PATH_KKT_BACKWARD_TOL && return step
    isfinite(err) || return nothing
    copyto!(system.b, SP._path_refinement_residual(M, step, rhs))
    correction = gpu_solve(system)
    isnothing(correction) && return nothing
    step .+= correction
    return SP._path_backward_error(M, step, rhs) <= SP.PATH_KKT_BACKWARD_TOL ? step : nothing
end

function solve_locked(backend, M, rhs, bs, width, cpu_factor, n_con)
    system = backend.system
    if !isnothing(system) && length(system.colptr) != length(M.colptr)
        system = nothing
    end
    step = try
        values = isnothing(system) ? nothing : values_in_pattern!(system, M)
        if isnothing(values)
            matrix = isnothing(system) ? voltage_pattern(M, bs, width, n_con) : expanded_pattern(system, M)
            system = new_gpu_system(matrix, rhs)
        else
            copyto!(system.values, values)
            copyto!(system.b, rhs)
        end
        gpu_step!(system, M, rhs)
    catch e
        e isa Union{CUDSS.CUDSSError,CUDA.OutOfGPUMemoryError} || rethrow()
        nothing
    end
    if isnothing(step)
        # Request fresh numerical matching on the next step.
        backend.system = nothing
        return SP._solve_path_kkt(M, rhs, bs, width, :sparse_lu, cpu_factor, n_con)
    end
    backend.system = system
    return step, cpu_factor
end

function SP._solve_path_kkt(M, rhs, bs, width, backend::CuDSSSolver, previous, n_con)
    lock(backend.guard) do
        solve_locked(backend, M, rhs, bs, width, previous, n_con)
    end
end

end
