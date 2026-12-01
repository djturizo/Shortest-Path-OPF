"""
    repair_path_mesh(case, v, tvec; max_added_points=8, preserve_waypoints=false,
                     u0=case.qc_data.u0, deadline=Inf, μ_large=0.0125, μ=1e-5)

Try to repair a packed path after certification. Movable interior knots get a
same-mesh solve first. If an edge still has a proved interior violation, add
one movable knot there, warm-start the solver, and certify again. With
`preserve_waypoints=true`, only inserted knots can move. A successful count
is constructive. A failure to find a path is inconclusive about other routes.
"""
function repair_path_mesh(case::TestCase,v,tvec; max_added_points::Int=8,
        preserve_waypoints::Bool=false,u0=case.qc_data.u0,deadline=Inf,
        μ_large=0.0125,μ=1e-5)
    max_added_points >= 0 || throw(ArgumentError("negative control-point budget"))
    ts = Float64.(collect(tvec))
    length(ts)>=2 && all(isfinite,ts) && all(>(0),diff(ts)) ||
        throw(ArgumentError("the path mesh must be strictly increasing"))
    du = isnothing(case.Q) || isnothing(case.u_center) ? length(case.ind_u) : size(case.Q,2)
    width = du+2case.qc_data.n
    length(v)==width*length(ts) || throw(DimensionMismatch("packed path and mesh disagree"))
    added = iterations = 0
    fixed_lower_bound = preserve_waypoints ? 0 : nothing
    history = NamedTuple[]
    function result(status,reason,path,grid,proof)
        arc_grid = nothing
        if status == :certified
            lengths = mesh_edge_lengths(path,du,width)
            if all(>(0),lengths)
                fractions = vcat(0.,cumsum(lengths))
                arc_grid = first(grid) .+ (last(grid)-first(grid)).*(fractions./last(fractions))
                arc_grid[1],arc_grid[end] = first(grid),last(grid)
            end
        end
        return (;status,reason,path,tvec=grid,constant_speed_tvec=arc_grid,added,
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
                scale = (grid .- first(grid))./(last(grid)-first(grid))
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
            newtime = (1-t)*grid[k]+t*grid[k+1]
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
