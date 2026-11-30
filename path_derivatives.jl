# A fixed CSC pattern whose numerical entries depend linearly on the voltage
# vector or on the Lagrange multipliers. Each evaluation owns its values.
struct PathDerivativeMatrix
    template::SA.SparseMatrixCSC{Float64,Int}
    coefficients::SA.SparseMatrixCSC{Float64,Int}
end

# Row p of coefficients maps the input vector to stored entry p of the CSC
# result. Include the constant part even where the weighted terms vanish.
function _derivative_map(rows, cols, inputs, values, constant, num_inputs)
    r, c, v = SA.findnz(constant)
    slots = SA.sparse(vcat(rows, r), vcat(cols, c),
                      ones(Int, length(rows) + length(r)), size(constant)...)
    SA.nonzeros(slots) .= eachindex(SA.nonzeros(slots))
    positions = [slots[i, j] for (i, j) in zip(rows, cols)]
    coefficients = SA.sparse(positions, inputs, values, SA.nnz(slots), num_inputs)
    template = similar(slots, Float64)
    fill!(SA.nonzeros(template), 0)
    for (i, j, value) in zip(r, c, v)
        SA.nonzeros(template)[slots[i, j]] = value
    end
    return PathDerivativeMatrix(template, coefficients)
end

function _quadratic_jacobian_map(H, J)
    rows, cols, variables, values = Int[], Int[], Int[], Float64[]
    for (k, h) in enumerate(H)
        r, c, v = SA.findnz(h)
        append!(rows, r)
        append!(cols, fill(k, length(v)))
        append!(variables, c)
        append!(values, v)
    end
    # A gradient slot (i,k) receives H[k][i,j] * x[j].
    return _derivative_map(rows, cols, variables, values, copy(transpose(J)), size(J, 2))
end

function _weighted_hessian_map(H, nvar)
    rows, cols, equations, values = Int[], Int[], Int[], Float64[]
    for (k, h) in enumerate(H)
        r, c, v = SA.findnz(h)
        append!(rows, r)
        append!(cols, c)
        append!(equations, fill(k, length(v)))
        append!(values, v)
    end
    return _derivative_map(rows, cols, equations, values, SA.spzeros(nvar, nvar), length(H))
end

struct PathDerivativeModel
    grad_u::PathDerivativeMatrix
    grad_x::PathDerivativeMatrix
    hess_u::PathDerivativeMatrix
    hess_x::PathDerivativeMatrix
end

function _derivative_model(case)
    return PathDerivativeModel(
        _quadratic_jacobian_map(case.opf_u.H, case.opf_u.J),
        _quadratic_jacobian_map(case.opf_x.H, case.opf_x.J),
        _weighted_hessian_map(case.opf_u_H_sym, length(case.ind_u)),
        _weighted_hessian_map(vcat(case.Hpf_sym, case.opf_x_H_sym), 2*case.qc_data.n))
end

function _weighted_derivative(model, weights)
    matrix = copy(model.template)
    mul!(SA.nonzeros(matrix), model.coefficients, weights)
    return matrix
end

function _quadratic_value_gradient(model, x)
    grad = _weighted_derivative(model, x)
    quadratic = (grad' * x) ./ 2
    SA.nonzeros(grad) .+= SA.nonzeros(model.template)
    return quadratic, grad
end

# For a line limit V² I² the Hessian adds the two cross products and
# I² times the Hessian of V². Store each contribution in the lower triangle.
function _line_rate_derivatives!(H, grad, rates, x, current2, weights, n)
    for (k, bus) in enumerate(rates)
        imag_bus = n + bus
        voltage2 = x[bus]^2 + x[imag_bus]^2
        for p in SA.nzrange(grad, k)
            i = SA.rowvals(grad)[p]
            gi = SA.nonzeros(grad)[p]
            for r in (bus, imag_bus)
                cross = 2 * x[r] * gi * weights[k]
                H[max(i,r), min(i,r)] += i == r ? 2 * cross : cross
            end
            SA.nonzeros(grad)[p] = voltage2 * gi
        end
        for r in (bus, imag_bus)
            H[r,r] += 2 * current2[k] * weights[k]
            grad[r,k] += 2 * x[r] * current2[k]
        end
    end
end
