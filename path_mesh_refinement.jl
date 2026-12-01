include("path_speed.jl")

"""
    repair_path_mesh(case, v, tvec; max_added_points=8, preserve_waypoints=false,
                     u0=case.qc_data.u0, deadline=Inf, μ_large=0.0125, μ=1e-5)

Try to repair a packed path after certification. Movable interior knots get a
same-mesh solve first. If an edge still has a proved interior violation, add
one movable knot there, warm-start the solver, and certify again. With
`preserve_waypoints=true`, only inserted knots can move. A successful count
is constructive. The returned controls satisfy the global speed equality
exactly on the returned grid, which retains every prescribed time. A failure
to find a path is inconclusive about other routes.
"""
function repair_path_mesh(case::TestCase,v,tvec; max_added_points::Int=8,
        preserve_waypoints::Bool=false,u0=case.qc_data.u0,deadline=Inf,
        μ_large=0.0125,μ=1e-5)
    proposal = _opf_mesh_proposal(case,v,tvec;max_added_points,preserve_waypoints,
                                  u0,deadline,μ_large,μ)
    du = isnothing(case.Q) || isnothing(case.u_center) ? length(case.ind_u) : size(case.Q,2)
    width = du+2case.qc_data.n
    metric = control_metric(case)
    lower_bound = proposal.fixed_lower_bound
    if preserve_waypoints && all(isfinite,v) && time() < deadline
        chord_speeds = path_speed_certificate(v,tvec,du,width,metric).squared_speeds
        fastest = maximum(chord_speeds)
        # A fixed interval whose chord is too slow must gain a vertex.
        # A proved detour on a fastest chord forces every interval to split.
        crossings = [searchsortedfirst(tvec,a.grid_start) for a in proposal.attempts
                     if a.stage == :fixed_edge && a.mesh.action == :repair_edge]
        lower_bound = any(k->chord_speeds[k]==fastest,crossings) ? length(chord_speeds) :
                      max(lower_bound,count(<(fastest),chord_speeds))
    end
    if proposal.status != :certified
        opf = proposal.certificate
        return (;proposal...,fixed_lower_bound=lower_bound,constant_speed_tvec=nothing,speed=nothing,
                certificate=(;opf...,opf,speed=nothing))
    end
    grid = proposal.tvec
    path = proposal.path
    # Numerical optimizers can round exact inputs. Restore all prescribed knots
    # before checking either the returned geometry or its velocities.
    slots = [searchsortedfirst(grid,t) for t in tvec]
    all(k -> slots[k] <= length(grid) && grid[slots[k]] == tvec[k], eachindex(tvec)) ||
        error("internal repair omitted a prescribed time")
    locked = preserve_waypoints ? eachindex(tvec) : (firstindex(tvec),lastindex(tvec))
    stored = reshape(v,width,:)
    proposed = reshape(path,width,:)
    if any(k->proposed[:,slots[k]] != stored[:,k],locked)
        proposed = TubeExact.(proposed)
        for k in locked
            proposed[:,slots[k]] = stored[:,k]
        end
        path = vec(proposed)
    end
    opf = path === proposal.path ? proposal.certificate : certify_path(case,path;u0,deadline)
    speed = path_speed_certificate(path,grid,du,width,metric)
    proof = timed_certificate(opf,speed)
    added = proposal.added
    if proof.status != :certified && (!preserve_waypoints || length(tvec) == 2) && time() < deadline
        for bits in (16,28)
            time() >= deadline && break
            candidate = equal_speed_controls(path,grid,du,width,bits,metric)
            isnothing(candidate) && continue
            speed = path_speed_certificate(candidate,grid,du,width,metric)
            opf = certify_path(case,candidate;u0,deadline)
            proof = timed_certificate(opf,speed)
            push!(proposal.attempts,(;stage=:equal_speed,points=length(grid),
                  status=proof.status,opf=opf.status,speed=speed.status))
            if proof.status == :certified
                path = candidate
                break
            end
        end
    elseif proof.status != :certified && preserve_waypoints && time() < deadline
        original_speed = path_speed_certificate(v,tvec,du,width,metric)
        if original_speed.status == :certified && lower_bound > 0
            # A strict detour requires greater speed than the original chords.
            # Every pinned interval must then acquire at least one new vertex.
            lower_bound = length(tvec)-1
            if max_added_points >= lower_bound
                extension = repeat_pinned_detour(case,proposal,v,TubeExact.(tvec),
                                                 du,width,max_added_points,u0,deadline,metric)
                if !isnothing(extension)
                    added,grid,path = extension.added,extension.tvec,extension.path
                    speed = path_speed_certificate(path,grid,du,width,metric)
                    opf = certify_path(case,path;u0,deadline)
                    proof = timed_certificate(opf,speed)
                    push!(proposal.attempts,(;stage=:match_pinned_speeds,points=length(grid),
                          status=proof.status,opf=opf.status,speed=speed.status))
                end
            end
        end
    end
    if proof.status == :certified
        reason = path === v ? :already_feasible : :feasible
        return (;proposal...,reason,path,tvec=grid,added,certified_additional=added,
                fixed_lower_bound=lower_bound,minimum_proved=added==0 || added==lower_bound,
                certificate=proof,speed,constant_speed_tvec=grid)
    end
    reason = time() >= deadline ? :deadline : proof.reason
    return (;proposal...,status=:unresolved,reason,path=nothing,tvec=grid,added,
            fixed_lower_bound=lower_bound,certificate=proof,speed,
            constant_speed_tvec=nothing,minimum_proved=false,certified_additional=nothing)
end

function _opf_mesh_proposal(case::TestCase,v,tvec;max_added_points,preserve_waypoints,
                            u0,deadline,μ_large,μ)
    max_added_points >= 0 || throw(ArgumentError("negative control-point budget"))
    length(tvec)>=2 && all(isfinite,tvec) ||
        throw(ArgumentError("the path mesh must be strictly increasing"))
    ts = TubeExact.(collect(tvec))
    all(>(0),diff(ts)) || throw(ArgumentError("the path mesh must be strictly increasing"))
    du = isnothing(case.Q) || isnothing(case.u_center) ? length(case.ind_u) : size(case.Q,2)
    width = du+2case.qc_data.n
    length(v)==width*length(ts) || throw(DimensionMismatch("packed path and mesh disagree"))
    added = iterations = 0
    fixed_lower_bound = preserve_waypoints ? 0 : nothing
    history = NamedTuple[]
    function result(status,reason,path,grid,proof)
        return (;status,reason,path,tvec=grid,added,
            certified_additional=status == :certified ? added : nothing,fixed_lower_bound,
            minimum_proved=status == :certified && (added == 0 || added == fixed_lower_bound),
            iterations,preserve_waypoints,
            certificate=proof,attempts=history)
    end
    function check(candidate,grid,stage)
        proof = certify_path(case,candidate;u0,deadline)
        push!(history,(;stage,grid_start=first(grid),grid_end=last(grid),points=length(grid),
            status=proof.status,edge=proof.edge,parameter=proof.parameter,mesh=proof.mesh))
        return proof
    end

    function repair_region(path,grid,proof)
        while true
            proof.status == :certified && return result(:certified,:feasible,path,grid,proof)
            proof.status == :violated || return result(:unresolved,proof.reason,nothing,grid,proof)
            proof.mesh.action == :scalar_control_obstruction &&
                return result(:infeasible,:scalar_control_obstruction,nothing,grid,proof)
            proof.mesh.action == :fixed_endpoint_violation &&
                return result(:unresolved,:fixed_endpoint_violation,nothing,grid,proof)
            time() >= deadline && return result(:unresolved,:deadline,nothing,grid,proof)
            # The two endpoints stay fixed in every solve for this region.
            if length(grid)>2
                scale = Float64.((grid .- first(grid))./(last(grid)-first(grid)))
                all(>(0),diff(scale)) || return result(:unresolved,:mesh_resolution,nothing,grid,proof)
                path = Float64.(path)
                a,b = path[1:du],path[end-width+1:end-width+du]
                if a == b
                    constant_path = repeat(path[1:width],length(grid))
                    constant_path[end-width+1:end] = path[end-width+1:end]
                    constant_proof = check(constant_path,grid,:coincident_endpoints)
                    constant_proof.status == :certified &&
                        return result(:certified,:feasible,constant_path,grid,constant_proof)
                    return result(:unresolved,:coincident_endpoints,nothing,grid,constant_proof)
                end
                restored,beta,_,_,_,steps = _nodal_feasible_path(case,a,b,scale,
                    1e-3,1e-6,1e-8,100,20,μ_large,1e-6,u0;initial_path=path,deadline)
                iterations += steps
                if !isnothing(restored) && beta < 1e-6
                    f = make_functions(case,1e-6,1e-8,20,u0)
                    path = restored
                    proof = check(path,grid,:restore)
                    if proof.status == :violated && time() < deadline
                        centered,flag,_,_,steps = _nodal_shortest_path(f,scale,path;
                            μ=4μ_large,deadline)
                        iterations += steps
                        if !isnothing(centered) && flag >= 0
                            path = centered
                            proof = check(path,grid,:move_knots)
                        end
                    end
                    if proof.status == :certified
                        # Keep the feasible incumbent if the low-barrier solve
                        # cuts a corner or runs out of time.
                        if time() < deadline
                            trial,flag,_,_,steps = _nodal_shortest_path(f,scale,path;μ,deadline)
                            iterations += steps
                            if !isnothing(trial) && flag >= 0
                                candidate = check(trial,grid,:optimize)
                                if candidate.status == :certified && sum(mesh_edge_lengths(trial,du,width)) <
                                        sum(mesh_edge_lengths(path,du,width))
                                    path,proof = trial,candidate
                                end
                            end
                        end
                        return result(:certified,:feasible,path,grid,proof)
                    end
                end
            end
            proof.status == :violated || return result(:unresolved,proof.reason,nothing,grid,proof)
            proof.mesh.action == :scalar_control_obstruction &&
                return result(:infeasible,:scalar_control_obstruction,nothing,grid,proof)
            proof.mesh.action == :repair_edge ||
                return result(:unresolved,proof.mesh.action,nothing,grid,proof)
            added < max_added_points || return result(:unresolved,:point_budget,nothing,grid,proof)
            time() >= deadline && return result(:unresolved,:deadline,nothing,grid,proof)
            k,t = proof.edge,proof.parameter
            newtime = grid[k]+TubeExact(t)*(grid[k+1]-grid[k])
            grid[k]<newtime<grid[k+1] || return result(:unresolved,:mesh_resolution,nothing,grid,proof)
            points = reshape(path,width,:)
            predictor = (1-t)*points[:,k]+t*points[:,k+1]
            u = predictor[1:du]
            x = tube_newton(case,tube_full_control(case,u,u0),predictor[du+1:end])
            isnothing(x) && return result(:unresolved,:inserted_root,nothing,grid,proof)
            path = vcat(path[1:k*width],u,x,path[k*width+1:end])
            grid = vcat(grid[1:k],newtime,grid[k+1:end])
            added += 1
            proof = check(path,grid,:insert)
        end
    end

    first_proof = check(v,ts,:input)
    first_proof.status == :certified && return result(:certified,:already_feasible,v,ts,first_proof)
    if !preserve_waypoints
        return repair_region(copy(v),ts,first_proof)
    end
    first_proof.status == :violated || return result(:unresolved,first_proof.reason,nothing,ts,first_proof)
    first_proof.mesh.action in (:scalar_control_obstruction,:move_overshooting_knots) &&
        return result(:infeasible,:scalar_control_obstruction,nothing,ts,first_proof)
    first_proof.mesh.action == :repair_edge ||
        return result(:unresolved,:fixed_waypoint_violation,nothing,ts,first_proof)
    # Distinct failed original edges each require a new interior vertex.
    # Count all witnessed failures before spending the control-point budget.
    edge_proofs = NamedTuple[]
    for k in 1:length(ts)-1
        edge = v[(k-1)*width+1:(k+1)*width]
        times = ts[k:k+1]
        proof = check(edge,times,:fixed_edge)
        push!(edge_proofs,proof)
        if proof.mesh.action == :repair_edge
            fixed_lower_bound += 1
        elseif proof.status != :certified
            return repair_region(edge,times,proof)
        end
    end
    fixed_lower_bound > max_added_points &&
        return result(:unresolved,:point_budget,nothing,ts,first_proof)
    repaired = copy(v[1:width])
    grid = ts[1:1]
    for (k,edge_proof) in enumerate(edge_proofs)
        edge = v[(k-1)*width+1:(k+1)*width]
        times = ts[k:k+1]
        local_result = repair_region(edge,times,edge_proof)
        if local_result.status != :certified
            return local_result
        end
        append!(repaired,local_result.path[width+1:end])
        append!(grid,local_result.tvec[2:end])
    end
    proof = check(repaired,grid,:assembled)
    proof.status == :certified && return result(:certified,:feasible,repaired,grid,proof)
    return result(:unresolved,proof.reason,nothing,grid,proof)
end

function mesh_edge_lengths(path,du,width)
    knots = reshape(path,width,:)
    return [norm(knots[1:du,k+1]-knots[1:du,k]) for k in 1:size(knots,2)-1]
end
