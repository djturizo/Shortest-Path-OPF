# Both arithmetic backends enclose the exact binary coefficients of the model.
include("tube_bounds.jl")
const TubeExact = Rational{BigInt}

struct TubeForm{T}
    constant::T
    linear::Vector{Tuple{Int,T}}
    quadratic::Vector{Tuple{Int,Int,T}}
end

function tube_form(T,c, row, H)
    terms = Tuple{Int,Int,T}[]
    issymmetric(H) || throw(ArgumentError("expected symmetric quadratic form"))
    for (i,j,h) in zip(SA.findnz(H)...)
        if i < j
            push!(terms, (i,j,T(h)))
        elseif i == j
            push!(terms, (i,j,T(h)/2))
        end
    end
    linear = [(i,T(v)) for (i,v) in zip(SA.findnz(row)...)]
    return TubeForm(T(c), linear, terms)
end

function tube_model(case,T=TubeExact)
    forms(data) = [tube_form(T,data.c[i],data.J[i,:],H) for (i,H) in enumerate(data.H)]
    pf = [tube_form(T,0,case.qc_data.Jpf[i,:],H) for (i,H) in enumerate(case.qc_data.Hpf)]
    # Upper bound on the row sums of |DJ[z]| for ||z||_inf <= 1.
    curvature = [2sum((abs(h) for (_,_,h) in f.quadratic); init=zero(T)) for f in pf]
    return (;pf, curvature, control=forms(case.opf_u), state=forms(case.opf_x),
        rates=vec(case.opf_x.rate_con_buses))
end

quad_value(f,x) = sum((h*x[i]*x[j] for (i,j,h) in f.quadratic); init=zero(f.constant))
linear_value(f,x) = sum((h*x[i] for (i,h) in f.linear); init=f.constant)
form_value(f,x) = linear_value(f,x) + quad_value(f,x)

function tube_gradient(f,x; quadratic_only=false)
    g = SA.spzeros(eltype(x),length(x))
    if !quadratic_only
        for (i,h) in f.linear
            g[i] += h
        end
    end
    for (i,j,h) in f.quadratic
        g[i] += h*x[j]
        g[j] += h*x[i]
    end
    return g
end

# Quadratic Bernstein coefficients on the predictor, plus an exact Taylor
# bound over an infinity-norm ball. This also works on a single point.
function tube_range(f,a,b,d,r; quadratic_only=false)
    value(x) = quadratic_only ? quad_value(f,x) : form_value(f,x)
    va = value(a)
    vb = a === b ? va : value(b)
    middle = a === b ? va : (va+vb-quad_value(f,d))/2
    error = zero(f.constant)
    if !iszero(r)
        ga = tube_gradient(f,a;quadratic_only)
        gb = a === b ? ga : tube_gradient(f,b;quadratic_only)
        error = r*max(sum(abs,ga.nzval),sum(abs,gb.nzval)) +
            r^2*sum((abs(h) for (_,_,h) in f.quadratic); init=zero(f.constant))
    end
    return min(va,vb,middle)-error, max(va,vb,middle)+error
end

function tube_state_range(model,i,a,b,d,r)
    f = model.state[i]
    i > length(model.rates) && return tube_range(f,a,b,d,r)
    # Apparent power squared is voltage squared times current squared.
    lo,hi = tube_range(f,a,b,d,r;quadratic_only=true)
    k = model.rates[i]
    j = k + length(a)÷2
    T = eltype(a)
    voltage = TubeForm(zero(T),Tuple{Int,T}[],[(k,k,one(T)),(j,j,one(T))])
    vl,vh = tube_range(voltage,a,b,d,r)
    products = (lo*vl,lo*vh,hi*vl,hi*vh)
    la,lb = linear_value(f,a),linear_value(f,b)
    err = r*sum((abs(h) for (_,h) in f.linear); init=zero(f.constant))
    return minimum(products)+min(la,lb)-err, maximum(products)+max(la,lb)+err
end

function tube_limits(model,ua,ub,a,b,r; point=false)
    for (group,forms) in ((:control,model.control),(:state,model.state))
        d = group == :control ? ub-ua : b-a
        for (i,f) in enumerate(forms)
            lo,hi = group == :control ? tube_range(f,ua,ub,d,0) :
                tube_state_range(model,i,a,b,d,r)
            if point ? tube_lower(lo) > 0 : tube_upper(hi) > 0
                return (;group,row=i,lower=tube_lower(lo),upper=tube_upper(hi))
            end
        end
    end
    return nothing
end

tube_radius(x::TubeBound) = TubeBound(tube_upper(x))

# A dyadic trial radius keeps subsequent exact products inexpensive. The
# contraction inequalities below are rechecked even if this conversion rounds.
function tube_radius(x)
    iszero(x) && return zero(TubeExact)
    y = nextfloat(Float64(x))
    return isfinite(y) ? TubeExact(y) : x
end

function tube_defect(A,J)
    E = A*J
    for i in axes(E,1)
        E[i,i] -= 1
    end
    return maximum(sum(abs,E;dims=2))
end

struct TubeNode{T}
    u::Vector{T}
    x::Vector{T}
    J::SA.SparseMatrixCSC{T,Int}
    residual::Vector{T}
    A::Matrix{T}
    defect::T
    curvature::T
    eta::T
    radius::T
end

function tube_node(model,u,xguess)
    T = eltype(u)
    x = T.(xguess)
    # Sparse PF rows are already available as the gradients of the quadratics.
    J = SA.sparse(transpose(reduce(hcat,[tube_gradient(f,x) for f in model.pf])))
    inverse = try
        inv(Matrix(tube_guess.(J)))
    catch e
        e isa SingularException || e isa LAPACKException || rethrow()
        return nothing
    end
    all(isfinite,inverse) || return nothing
    A = T.(inverse)
    defect = tube_defect(A,J)
    tube_upper(defect) < 1 || return nothing
    M = maximum(abs.(A)*model.curvature)
    residual = [form_value(f,x)-u[i] for (i,f) in enumerate(model.pf)]
    eta = maximum(abs,A*residual)
    radius = tube_radius(2eta/(1-defect))
    q = defect + M*radius
    tube_upper(q) < 1 && tube_upper(eta) <= tube_lower((1-q)*radius) || return nothing
    return TubeNode(u,x,J,residual,A,defect,M,eta,radius)
end

function tube_edge(model,a,b)
    q0 = max(a.defect,tube_defect(a.A,b.J))
    tube_upper(q0) < 1 || return nothing
    eta = max(a.eta,maximum(abs,a.A*b.residual))
    d = b.x-a.x
    C = maximum(abs,a.A*[quad_value(f,d) for f in model.pf])
    pad = max(a.radius,b.radius,tube_radius(2eta/(1-q0)))
    R = tube_radius(2C/(1-q0))
    # The radius is pad + s(1-s)R. The pad contains both validated
    # endpoint roots. Affine interpolation of endpoint residuals costs eta.
    radius = pad + R/4
    q = q0 + a.curvature*radius
    if tube_upper(q) < 1 && tube_upper(eta) <= tube_lower((1-q)*pad) &&
            tube_upper(C) <= tube_lower((1-q)*R)
        return radius
    end
    return nothing
end

function tube_full_control(case,u,u0,T=TubeExact)
    full = T.(u0)
    if isnothing(case.Q) || isnothing(case.u_center)
        full[case.ind_u] = T.(u) - T.(case.PdQd[case.ind_u])
    else
        full[case.ind_u] = T.(case.Q)*T.(u) + T.(case.u_center)
    end
    return full
end

function tube_newton(case,full,seed)
    x,ok = try
        QC.rect_pf(tube_guess.(full),case.ind.pq,case.ind.pv,case.ind.vd,
            case.qc_data.Yrec_mod,1e-13,30,tube_guess.(seed))
    catch e
        e isa SingularException || e isa LAPACKException || rethrow()
        return nothing
    end
    return ok == 1 && all(isfinite,x) ? x : nothing
end

"""
    certify_path(case, v; u0=case.qc_data.u0, max_depth=18, max_boxes=4096, deadline=Inf)

Verify all control edges in a packed solver path [u₀;x₀;u₁;x₁;…] against
the original constraints. A :violated report includes a strictly positive
exact residual lower bound at a prescribed knot or on a validated lift. :unresolved includes limits
on time/subdivision, a singular Jacobian, or inconclusive root isolation.
Only :certified is success. The parameter is local to the reported edge.
"""
function certify_path(case::TestCase,v; u0=case.qc_data.u0, max_depth::Int=18,
        max_boxes::Int=4096, deadline=Inf, arithmetic=:auto)
    proof = _certify_arithmetic(case,v,u0,max_depth,max_boxes,deadline,arithmetic)
    return (;proof...,mesh=_mesh_advice(case,v,u0,proof))
end

function _certify_arithmetic(case,v,u0,max_depth,max_boxes,deadline,arithmetic)
    arithmetic in (:auto,:exact) || throw(ArgumentError("arithmetic must be :auto or :exact"))
    if arithmetic == :exact || !(v isa Union{AbstractVector{Float64},AbstractVector{<:Rational}}) ||
            eltype(u0) != Float64 || get_zero_subnormals()
        return _certify_tube(TubeExact,case,v,u0,max_depth,max_boxes,deadline)
    end
    fast = _certify_tube(TubeBound,case,v,u0,max_depth,max_boxes,deadline)
    if fast.status != :unresolved || fast.reason in (:deadline,:box_budget,:invalid_path) ||
            fast.boxes >= max_boxes || time() >= deadline
        return fast
    end
    precise = _certify_tube(TubeExact,case,v,u0,max_depth,max_boxes-fast.boxes,deadline)
    return (;precise...,arithmetic=:exact_fallback,boxes=fast.boxes+precise.boxes,
        splits=fast.splits+precise.splits,nodes=fast.nodes+precise.nodes,
        seconds=fast.seconds+precise.seconds)
end

# The fit estimates one constraint's normalized second derivative. It uses
# approximate endpoint residuals and a proved interior witness. It is guidance
# for reoptimization; every resulting segment still needs a proof.
function _mesh_advice(case,v,u0,p)
    decision(action; estimate=nothing,minimum_fixed=nothing,margin=nothing,bend=nothing) =
        (;action,estimated_additional=estimate,minimum_if_waypoints_fixed=minimum_fixed,
          target_slack=margin,fitted_negative_second_derivative=bend)
    p.status == :certified && return decision(:keep_mesh;estimate=0,minimum_fixed=0)
    p.status == :violated || return decision(:investigate_verification)
    du = isnothing(case.Q) || isnothing(case.u_center) ? length(case.ind_u) : size(case.Q,2)
    width = du+2case.qc_data.n
    t = p.parameter
    if t == 0 || t == 1
        knot = p.edge + Int(t)
        if knot == 1 || knot == length(v)÷width
            return decision(:fixed_endpoint_violation)
        end
        return decision(:move_violating_knot;estimate=0)
    end
    if du == 1
        # A regular one-control component is a graph over its scalar
        # control (uniqueness of the power-flow continuation ODE).
        # Interior witnesses are linked to the initial root by verified tubes.
        a,b = TubeExact(v[(p.edge-1)*width+1]),TubeExact(v[p.edge*width+1])
        witness = a+TubeExact(t)*(b-a)
        first_u,last_u = TubeExact(v[1]),TubeExact(v[end-width+1])
        if min(first_u,last_u) <= witness <= max(first_u,last_u)
            return decision(:scalar_control_obstruction)
        end
        return decision(:move_overshooting_knots;estimate=0)
    end
    row = p.limit.row
    data = p.limit.group == :control ? case.opf_u : case.opf_x
    function nodal_residual(k)
        knot = view(v,(k-1)*width+1:k*width)
        x = p.limit.group == :control ? case.case_input(knot[1:du],u0) : knot[du+1:end]
        quad = dot(x,data.H[row]*x)/2
        if p.limit.group == :state && row <= length(case.opf_x.rate_con_buses)
            bus = case.opf_x.rate_con_buses[row]
            quad *= x[bus]^2+x[case.qc_data.n+bus]^2
        end
        return data.c[row]+dot(data.J[row,:],x)+quad
    end
    ga,gb = nodal_residual(p.edge),nodal_residual(p.edge+1)
    margin = -max(ga,gb)
    bend = 2*(Float64(p.limit.lower)-((1-t)*ga+t*gb))/(t*(1-t))
    pieces = margin > 0 && bend > 0 ? sqrt(bend/(8margin)) : NaN
    estimate = isfinite(pieces) && pieces < typemax(Int) ? max(1,ceil(Int,pieces)-1) : nothing
    return decision(:repair_edge;estimate,minimum_fixed=1,margin,bend)
end

function _certify_tube(T,case,v,u0,max_depth,max_boxes,deadline)
    start = time_ns()
    boxes = leaves = splits = nodes = 0
    edge = 0
    function report(status,reason,t=NaN,limit=nothing)
        if !isnothing(limit)
            limit = (;limit...,lower=TubeExact(limit.lower),upper=TubeExact(limit.upper))
        end
        return (;status,reason,edge,parameter=t,limit,boxes,leaves,splits,nodes,
            arithmetic=T == TubeBound ? :interval : :exact,
            seconds=(time_ns()-start)/1e9)
    end
    du = isnothing(case.Q) || isnothing(case.u_center) ? length(case.ind_u) : size(case.Q,2)
    m = 2case.qc_data.n
    width = du+m
    if !(v isa AbstractVector) || length(v)<2width || length(v)%width!=0 ||
            !all(isfinite,v) || !all(isfinite,u0)
        return report(:unresolved,:invalid_path)
    end
    time() >= deadline && return report(:unresolved,:deadline)
    max_boxes <= 0 && return report(:unresolved,:box_budget)
    model = try
        tube_model(case,T)
    catch e
        e isa TubePrecisionLoss || rethrow()
        return report(:unresolved,:arithmetic_range)
    end
    function knot(k)
        nodes += 1
        part = view(v,(k-1)*width+1:k*width)
        u = tube_full_control(case,part[1:du],u0,T)
        node = tube_node(model,u,part[du+1:end])
        # If a stored Newton iterate is coarse, narrow its root enclosure.
        # Containment identifies exactly the same root at the common knot.
        if !isnothing(node) && tube_upper(node.radius) > 1e-10
            seed = tube_newton(case,u,node.x)
            if !isnothing(seed)
                tight = tube_node(model,u,seed)
                if !isnothing(tight) &&
                        tube_upper(maximum(abs,tight.x-node.x)+tight.radius) <= tube_lower(node.radius)
                    return tight
                end
            end
        end
        return node
    end
    function check_edge(a,b,l,h,depth)
        time() >= deadline && return report(:unresolved,:deadline,l)
        boxes >= max_boxes && return report(:unresolved,:box_budget,l)
        boxes += 1
        radius = tube_edge(model,a,b)
        if !isnothing(radius)
            limit = tube_limits(model,a.u,b.u,a.x,b.x,radius)
            if isnothing(limit)
                leaves += 1
                return nothing
            end
            # This tube ties the root at b to the selected lift.
            bad = tube_limits(model,b.u,b.u,b.x,b.x,b.radius;point=true)
            !isnothing(bad) && return report(:violated,:operating_limit,h,bad)
        end
        depth >= max_depth && return report(:unresolved,:depth_limit,l)
        t = (l+h)/2
        (t == l || t == h) && return report(:unresolved,:parameter_resolution,l)
        um = (a.u+b.u)/2
        predictor = (a.x+b.x)/2
        seed = tube_newton(case,um,predictor)
        isnothing(seed) && return report(:unresolved,:midpoint_newton,t)
        nodes += 1
        mid = tube_node(model,um,seed)
        isnothing(mid) && return report(:unresolved,:midpoint_root,t)
        splits += 1
        if !isnothing(radius) &&
                tube_upper(maximum(abs,mid.x-predictor)+mid.radius) <= tube_lower(radius)
            bad = tube_limits(model,um,um,mid.x,mid.x,mid.radius;point=true)
            !isnothing(bad) && return report(:violated,:operating_limit,t,bad)
        end
        failure = check_edge(a,mid,l,t,depth+1)
        isnothing(failure) || return failure
        return check_edge(mid,b,t,h,depth+1)
    end
    try
        # Cheap screen for a violated prescribed knot. Only the subsequent root
        # enclosure can reject it. Keep dense inverses local to the active edge.
        for k in 1:length(v)÷width
            edge = max(1,k-1)
            local_t = k == 1 ? 0. : 1.
            time() >= deadline && return report(:unresolved,:deadline,local_t)
            part = view(v,(k-1)*width+1:k*width)
            full = tube_full_control(case,part[1:du],u0,T)
            guess = T.(part[du+1:end])
            if !isnothing(tube_limits(model,full,full,guess,guess,0;point=true))
                node = knot(k)
                isnothing(node) && return report(:unresolved,:endpoint_root,local_t)
                bad = tube_limits(model,node.u,node.u,node.x,node.x,node.radius;point=true)
                !isnothing(bad) && return report(:violated,:operating_limit,local_t,bad)
            end
        end
        edge = 1
        left = knot(1)
        isnothing(left) && return report(:unresolved,:endpoint_root,0.)
        bad = tube_limits(model,left.u,left.u,left.x,left.x,left.radius;point=true)
        !isnothing(bad) && return report(:violated,:operating_limit,0.,bad)
        for k in 1:(length(v)÷width-1)
            edge = k
            time() >= deadline && return report(:unresolved,:deadline,0.)
            right = knot(k+1)
            isnothing(right) && return report(:unresolved,:endpoint_root,1.)
            failure = check_edge(left,right,0.,1.,0)
            isnothing(failure) || return failure
            left = right
        end
        return report(:certified,:all_edges)
    catch e
        e isa TubePrecisionLoss || rethrow()
        return report(:unresolved,:arithmetic_range)
    end
end
