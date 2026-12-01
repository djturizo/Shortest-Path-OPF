# Equation (15) in the paper, evaluated at the actual stored coordinates and
# times. Squaring removes the square root without introducing a tolerance.
function control_metric(case)
    (isnothing(case.Q) || isnothing(case.u_center)) && return I
    embedding = TubeExact.(case.Q)
    return embedding' * embedding
end

function path_speed_certificate(path, grid, du, width, metric=I)
    0 < du <= width || throw(ArgumentError("invalid control dimension"))
    length(path) == width*length(grid) || throw(DimensionMismatch("mesh and path disagree"))
    all(isfinite,grid) || throw(ArgumentError("nonfinite time"))
    times = TubeExact.(grid)
    length(times) >= 2 && all(>(0),diff(times)) || throw(ArgumentError("invalid time grid"))
    coordinates = view(reshape(path,width,:),1:du,:)
    all(isfinite,coordinates) || throw(ArgumentError("nonfinite controls"))
    controls = TubeExact.(coordinates)
    squares = map(1:length(times)-1) do k
        step = controls[:,k+1]-controls[:,k]
        dot(step,metric*step)/(times[k+1]-times[k])^2
    end
    mismatch = findfirst(!=(first(squares)),squares)
    return (;status=isnothing(mismatch) ? :certified : :violated, edge=mismatch,
            squared_speeds=squares)
end

function timed_certificate(opf, speed)
    mismatch = opf.status == :certified && speed.status != :certified
    mesh = mismatch ? (;opf.mesh...,action=:repair_speed,estimated_additional=nothing,
                       minimum_if_waypoints_fixed=nothing) : opf.mesh
    return (;opf...,opf,speed,status=mismatch ? :violated : opf.status,
            reason=mismatch ? :constant_speed : opf.reason,edge=mismatch ? speed.edge : opf.edge,mesh)
end

"""Verify an existing packed path against the original OPF limits and equation (15) on grid."""
function certify_timed_path(case::TestCase,path,grid;kwargs...)
    opf = certify_path(case,path;kwargs...)
    opf.status == :certified || return (;opf...,opf,speed=nothing)
    du = isnothing(case.Q) || isnothing(case.u_center) ? length(case.ind_u) : size(case.Q,2)
    speed = path_speed_certificate(path,grid,du,du+2case.qc_data.n,control_metric(case))
    return timed_certificate(opf,speed)
end

# Choose rational orthogonal matrices near the observed directions. If h_i
# are the prescribed durations, solve (sum h_i H_i) v = endpoint displacement.
# Every edge velocity H_i v then has precisely the same squared norm.
function equal_speed_controls(path,grid,du,width,bits,metric)
    knots = reshape(path,width,:)
    u = TubeExact.(knots[1:du,:])
    times = TubeExact.(grid)
    durations = diff(times)
    displacement = u[:,end]-u[:,1]
    if all(iszero,displacement)
        constant = repeat(TubeExact.(knots[:,1:1]),1,length(times))
        constant[:,end] = knots[:,end]
        return vec(constant)
    end
    identity_matrix = Matrix{TubeExact}(I,du,du)
    numerical_metric = metric === I ? I : Float64.(metric)
    # Send a fixed coordinate vector to each desired direction by a reflection.
    # Either sign of a reflection is orthogonal. Choose the well-conditioned
    # sign, so its defining vector never comes from subtracting nearly equal vectors.
    steps = diff(Float64.(u);dims=2)
    all(isfinite,steps) || return nothing
    axis = argmax(abs.(Float64.(displacement)))
    basis = identity_matrix[:,axis]
    axis_norm2 = Float64(dot(basis,metric*basis))
    axis_norm2 > 0 && isfinite(axis_norm2) || return nothing
    transforms = Matrix{TubeExact}[]
    for step in eachcol(steps)
        measured = numerical_metric*step
        norm2 = dot(step,measured)
        isfinite(norm2) && norm2 > 0 || return nothing
        direction = step*sqrt(axis_norm2/norm2)
        sign_axis = measured[axis] >= 0 ? 1 : -1
        direction[axis] += sign_axis
        scale = maximum(abs,direction)
        isfinite(scale) && scale > 0 || return nothing
        normal = TubeExact.(round.(Int,(direction/scale) .* (2^bits)))
        covector = metric*normal
        denominator = dot(normal,covector)
        denominator > 0 || return nothing
        push!(transforms,sign_axis*(2*(normal*covector')/denominator-identity_matrix))
    end
    total = sum(h*H for (h,H) in zip(durations,transforms))
    velocity = try
        total \ displacement
    catch err
        err isa SingularException || rethrow()
        return nothing
    end
    controls = copy(u)
    for (k,H) in enumerate(transforms)
        controls[:,k+1] = controls[:,k]+durations[k]*(H*velocity)
    end
    controls[:,end] == u[:,end] || error("exact endpoint reconstruction failed")
    result = TubeExact.(knots)
    result[1:du,:] = controls
    return vec(result)
end

# With equal original chord speeds, the same timed detour can be rotated onto
# every pinned span. A rational reflection sends one mean velocity to another
# with the same norm. The inserted times repeat the donor's subdivision.
function repeat_pinned_detour(case,proposal,original,times,du,width,budget,u0,deadline,metric)
    grid = proposal.tvec
    pins = [searchsortedfirst(grid,t) for t in times]
    counts = diff(pins)
    donor = argmax(counts)
    pieces = counts[donor]
    pieces > 1 || return nothing
    added = (pieces-1)*length(counts)
    added <= budget || return nothing
    indices = pins[donor]:pins[donor+1]
    local_grid = grid[indices]
    original_knots = TubeExact.(reshape(original,width,:))
    source = TubeExact.(reshape(proposal.path,width,:)[:,indices])
    source[:,1] = original_knots[:,donor]
    source[:,end] = original_knots[:,donor+1]
    timed = equal_speed_controls(vec(source),local_grid,du,width,16,metric)
    isnothing(timed) && return nothing
    source = reshape(timed,width,:)
    duration = last(local_grid)-first(local_grid)
    fractions = (local_grid .- first(local_grid)) ./ duration
    offsets = (source[1:du,:] .- source[1:du,1]) ./ duration
    reference = offsets[:,end]
    all(iszero,reference) && return nothing
    # Retain any subdivision already proposed on a different span.
    for k in eachindex(counts)
        h = times[k+1]-times[k]
        all(t->(t-times[k])/h in fractions,grid[pins[k]:pins[k+1]]) || return nothing
    end
    new_grid = TubeExact[first(times)]
    path = copy(original_knots[:,1])
    for k in eachindex(counts)
        h = times[k+1]-times[k]
        a,b = original_knots[:,k],original_knots[:,k+1]
        direction = (b[1:du]-a[1:du])/h
        dot(direction,metric*direction) == dot(reference,metric*reference) || return nothing
        normal = reference-direction
        covector = metric*normal
        denominator = dot(covector,normal)
        !iszero(normal) && iszero(denominator) && return nothing
        for j in 2:pieces
            time() >= deadline && return nothing
            e = offsets[:,j]
            rotated = iszero(normal) ? e : e - (2*dot(e,covector)/denominator)*normal
            u = a[1:du]+h*rotated
            seed = (1-fractions[j])*a[du+1:end]+fractions[j]*b[du+1:end]
            x = tube_newton(case,tube_full_control(case,u,u0),seed)
            isnothing(x) && return nothing
            append!(path,u)
            append!(path,TubeExact.(x))
            push!(new_grid,times[k]+h*fractions[j])
        end
        append!(path,b)
        push!(new_grid,times[k+1])
    end
    return (;path,tvec=new_grid,added)
end
