# From the repository root: julia --project=. -t 1 scripts/path_tube_selftest.jl
using LinearAlgebra, Test, Statistics, Printf, Random
import PowerModels, Memento
Memento.setlevel!(PowerModels._LOGGER,"error")
include(joinpath(@__DIR__,"..","barrier_case_time_v2.jl"))
BLAS.set_num_threads(1)
casefile(name) = joinpath(@__DIR__,"..","MATPOWER",name*".m")

function show_proof(label,p)
    @printf("%s: %s (%s), edge %d t=%.6g, boxes %d, splits %d, nodes %d, %.4f s\n",
        label,p.status,p.reason,p.edge,p.parameter,p.boxes,p.splits,p.nodes,p.seconds)
    if !isnothing(p.limit)
        println("  ",p.limit.group," row ",p.limit.row," residual >= ",Float64(p.limit.lower))
    end
    flush(stdout)
end

function two_bus()
    case = SP.load_case(casefile("case2_tube"),[2,4])
    ts = [0.,1/3,2/3,1.]
    for (w,expected) in ((1.,:violated),(1.04,:certified))
        cert = Ref{Any}(nothing)
        v,beta,_,_,_,_ = SP.get_feasible_path(case,[0.4,w],[1.6,w],ts;certificate=cert)
        show_proof("two-bus w=$w",cert[])
        @test cert[].status == expected
        @test (beta < 1e-6) == (expected == :certified)
        if expected == :violated
            @test cert[].edge == 2 && cert[].parameter == 0.5
            @test cert[].limit.lower > 0.00999
            f = SP.make_functions(case,1e-6)
            candidate,flag,_,_,_ = SP.get_shortest_path(f,ts,v;iter_max=0,certificate=cert)
            @test isnothing(candidate) && flag == -3 && cert[].status == :violated
        else
            @test SP.certify_path(case,v;max_boxes=0).status == :unresolved
            @test SP.certify_path(case,v;deadline=time()-1).reason == :deadline
            @test SP.certify_path(case,fill(NaN,length(v))).status == :unresolved
            # A second regular root at the same controls cannot be substituted
            # for the selected voltage at the next knot.
            wrong = copy(v)
            wrong[10] *= -1 # real PV voltage of the second packed knot
            @test SP.certify_path(case,wrong).status != :certified
        end
        trials = [SP.certify_path(case,v).seconds for _ in 1:5]
        @printf("two-bus w=%s certificate median: %.3f ms\n",w,1000median(trials))
    end
    # The endpoints and the midpoint all pass. A left-hand subinterval
    # crosses p=0, so accepting these three samples would be unsound.
    _,asymmetric = SP.get_straight_line_path(case,[.75,1.],[1.55,1.],[0.,1.])
    @test SP.certify_path(case,asymmetric;max_depth=0).status == :unresolved
    inside = SP.certify_path(case,asymmetric)
    @test inside.status == :violated && 0 < inside.parameter < 0.5
    rejected = Ref{Any}(nothing)
    result, flag, _, _, _ = SP.get_shortest_path(SP.make_functions(case,1e-6),[0.,1.],asymmetric;
        certificate=rejected)
    @test isnothing(result) && flag == -3 && rejected[].status == :violated
    singular = [2.,1.,1.,0.,0.,1.]
    @test SP.certify_path(case,vcat(singular,singular)).status == :unresolved
    ts = [0.,0.5,1.]
    _,v = SP.get_straight_line_path(case,[.8,1.04],[1.2,1.04],ts)
    @test SP.certify_path(case,v;max_depth=0).status != :violated
    # The quartic apparent-power constraint and affine control embedding use
    # the same coefficients as the original oracle.
    model = SP.tube_model(case)
    f = SP.make_functions(case,0.)
    x = [1.03,.91,.02,-.17]
    u = [.9,1.04]
    raw,pf = f.point_oracle(f,u,x)
    full = SP.tube_full_control(case,u,case.qc_data.u0)
    xe = SP.TubeExact.(x)
    @test Float64.([SP.form_value(p,xe)-z for (p,z) in zip(model.pf,full)]) ≈ pf
    engineering = [Float64(first(SP.tube_state_range(model,i,xe,xe,zero(xe),0)))
        for i in eachindex(model.state)]
    @test engineering ≈ raw[length(model.control)+1:end]
    mapped = SP.load_case(casefile("case2_tube"),[2,4],[2. 0.;0. .5],[0.,1.])
    _,p = SP.get_straight_line_path(mapped,[-.1,.08],[.1,.08],ts)
    @test SP.certify_path(mapped,p).status == :certified
    # Both knots meet the control limit exactly (exact binary coefficients).
    fixed = SP.load_case(casefile("case2_tube"),[2,4])
    row = findfirst(i->fixed.opf_u.J[i,4]==1,eachindex(fixed.opf_u.c))
    fixed.opf_u.c[row] = -1.04
    @test SP.certify_path(fixed,v).status == :certified
    fixed.opf_u.c[row] = -1.03
    report = SP.certify_path(fixed,v)
    @test report.status == :violated && report.limit.group == :control
    fixed = SP.load_case(casefile("case2_tube"),[2,4])
    fixed.opf_x.c[1] = 0.0 # A zero sending-end branch rating excludes this edge.
    report = SP.certify_path(fixed,v)
    @test report.status == :violated && report.limit.group == :state && report.limit.row == 1
end

function disconnected_nine_bus()
    # Section V-B uses the reversed control order (PG3, PG2) in variant 2.
    case = SP.load_case(casefile("case9mod"),[3,2])
    base = copy(case.qc_data.u0)
    n = case.qc_data.n
    base[n+1:n+3] = [.920,.935^2,.943^2]
    ts = collect(range(0.,1.;length=11))
    cert = Ref{Any}(nothing)
    _,beta,_,_,_,_ = SP.get_feasible_path(case,[.12,.16],[1.57,.24],ts,
        1e-3,1e-6,1e-8,100,20,.05,1e-6,base;certificate=cert)
    @test beta >= 1e-6
    @test isnothing(cert[]) || cert[].status != :certified
    println("9-bus variant 2: beta=",beta,", certificate=",
        isnothing(cert[]) ? "no nodally feasible candidate" : cert[].status)
end

function nine_bus()
    case = SP.load_case(casefile("case9dongchan"),2:3)
    a,b = [0.5,0.5],[1.5,1.3]
    ts = collect(range(0.,1.;length=11))
    f = SP.make_functions(case,1e-6)
    # Use the internal nodal stages to time identical candidates separately
    # from verification, including candidates rejected by the public API.
    function candidates()
        v,beta,_,_,data,_ = SP._nodal_feasible_path(case,a,b,ts,
            1e-3,1e-6,1e-8,100,20,0.0125)
        @test beta < 1e-6 && !isnothing(data)
        if length(data)>2
            for k in 1:length(ts)-2
                data[1][k] .-= 1e-6
            end
        end
        opt,flag,_,_,_ = SP._nodal_shortest_path(f,ts,v;μ=1e-5,path_data=data)
        @test flag == 1
        return v,opt
    end
    v,opt = candidates()
    for (label,path) in (("restored",v),("optimized",opt))
        proof = SP.certify_path(case,path)
        show_proof("9-bus "*label,proof)
        @test proof.status == :violated && proof.limit.lower > 0
        exact = SP.certify_path(case,path;arithmetic=:exact)
        @test (proof.status,proof.edge,proof.parameter,proof.limit.row) ==
            (exact.status,exact.edge,exact.parameter,exact.limit.row)
        @printf("9-bus %s certificate median: %.4f s\n",label,
            median([SP.certify_path(case,path).seconds for _ in 1:5]))
    end
    @printf("9-bus nodal solve median: %.4f s\n",median([@elapsed(candidates()) for _ in 1:5]))
    function gated()
        init,final = Ref{Any}(nothing),Ref{Any}(nothing)
        restored,beta,_,_,data,_ = SP.get_feasible_path(case,a,b,ts,
            1e-3,1e-6,1e-8,100,20,.0125;certificate=init)
        @test beta < 1e-6 && init[].status == :certified
        @test init[].previous.status == :violated
        @test !isnothing(data) && length(data) == 2
        opt,flag,_,_,_ = SP.get_shortest_path(f,ts,restored;μ=1e-5,path_data=data,certificate=final)
        @test isnothing(opt) ? flag == -3 && final[].status == :violated :
            final[].status == :certified
        return (;restored,init=init[],final=final[])
    end
    run = gated()
    show_proof("9-bus centered restoration",run.init)
    show_proof("9-bus final proposal",run.final)
    paired = Dict(:auto=>Float64[], :exact=>Float64[])
    for mode in keys(paired)
        @test SP.certify_path(case,run.restored;arithmetic=mode).status == :certified
    end
    for i in 1:7, mode in (isodd(i) ? (:auto,:exact) : (:exact,:auto))
        push!(paired[mode],@elapsed SP.certify_path(case,run.restored;arithmetic=mode))
    end
    @printf("9-bus identical path: auto %.3f ms, exact %.3f ms, speedup %.1fx\n",
        1000median(paired[:auto]),1000median(paired[:exact]),median(paired[:exact])/median(paired[:auto]))
    @printf("9-bus full feasible path certificate median: %.4f s\n",
        median([SP.certify_path(case,run.restored).seconds for _ in 1:5]))
    @printf("9-bus solver with all gates and retry median: %.4f s\n",
        median([@elapsed(gated()) for _ in 1:5]))
end

@testset "Binary64 enclosures against exact arithmetic" begin
    rng = MersenneTwister(17)
    function encloses(bound,xs)
        SP.TubeExact(bound.lo) <= minimum(xs) && maximum(xs) <= SP.TubeExact(bound.hi)
    end
    for _ in 1:100
        a = sort(randn(rng,2).*exp2(rand(rng,-450:450)))
        b = sort(randn(rng,2).*exp2(rand(rng,-450:450)))
        x,y = SP.TubeBound(a...),SP.TubeBound(b...)
        for op in (+,-,*,/)
            op == (/) && b[1] <= 0 <= b[2] && continue
            @test encloses(op(x,y),[op(SP.TubeExact(i),SP.TubeExact(j)) for i in a for j in b])
        end
    end
    tiny = nextfloat(0.)
    @test encloses(SP.TubeBound(tiny)/2,[SP.TubeExact(tiny)/2])
    @test_throws SP.TubePrecisionLoss SP.TubeBound(floatmax())*2
end

@testset "Movable and fixed waypoint counts" begin
    case = SP.load_case(casefile("case2_tube"),[2,4])
    ts = [0.,1/3,2/3,1.]
    _,v = SP.get_straight_line_path(case,[.4,1.],[1.6,1.],ts)
    p = SP.certify_path(case,v)
    @test p.mesh.action == :repair_edge && p.mesh.minimum_if_waypoints_fixed == 1
    @test p.mesh.estimated_additional == 1 && p.mesh.target_slack > 0
    @test SP.certify_path(case,v;max_boxes=0).mesh.estimated_additional === nothing
    free = SP.repair_path_mesh(case,v,ts;max_added_points=0)
    @test free.certified_additional == 0 && free.tvec == ts
    @test SP.certify_path(case,free.path;arithmetic=:exact).status == :certified
    short = SP.repair_path_mesh(case,v,ts;max_added_points=0,preserve_waypoints=true)
    @test short.reason == :point_budget && isnothing(short.path) && isnothing(short.certified_additional)
    fixed = SP.repair_path_mesh(case,v,ts;max_added_points=1,preserve_waypoints=true)
    @test fixed.certified_additional == 1 && fixed.tvec == [0.,1/3,.5,2/3,1.]
    @test fixed.minimum_proved && fixed.fixed_lower_bound == 1
    @test SP.certify_path(case,fixed.path;arithmetic=:exact).status == :certified
    @test reshape(fixed.path,6,:)[:,[1,2,4,5]] == reshape(v,6,:)
    @test all(>(0),diff(fixed.constant_speed_tvec))
    # The same two free controls embedded in three specified bus quantities.
    mapped = SP.load_case(casefile("case2_tube"),[2,3,4],[1. 0.;0. 0.;0. 1.],[0.,1.,0.])
    _, mapped_path = SP.get_straight_line_path(mapped,[-.6,1.],[.6,1.],ts)
    @test SP.repair_path_mesh(mapped,mapped_path,ts;max_added_points=0).certified_additional == 0
    for keep in (false,true)
        samples = [@elapsed SP.repair_path_mesh(case,v,ts;max_added_points=1,preserve_waypoints=keep) for _ in 1:5]
        @printf("two-bus repair including recertification, fixed waypoints=%s: %.3f ms\n",keep,1000median(samples))
    end
    knots = reshape(v,6,:)
    loop = vec(knots[:,[2,3,2]])
    two_edges = SP.repair_path_mesh(case,loop,[0.,.5,1.];preserve_waypoints=true,max_added_points=1)
    @test two_edges.reason == :point_budget && two_edges.fixed_lower_bound == 2 && two_edges.added == 0
    @test SP.repair_path_mesh(case,v,ts;deadline=time()-1).reason == :deadline
    # A limit violation at a prescribed endpoint persists on every refinement.
    _,bad = SP.get_straight_line_path(case,[1.,1.],[1.6,1.],ts)
    @test SP.certify_path(case,bad).mesh.action == :fixed_endpoint_violation
    @test SP.repair_path_mesh(case,bad,ts).added == 0
    scalar = SP.load_case(casefile("case2_tube"),[2])
    _,blocked = SP.get_straight_line_path(scalar,[.4],[1.6],ts)
    @test SP.certify_path(scalar,blocked).mesh.action == :scalar_control_obstruction
    stopped = SP.repair_path_mesh(scalar,blocked,ts)
    @test stopped.status == :infeasible && stopped.added == 0 && isnothing(stopped.path)
    # An active affine bound can be decided exactly when the intervals overlap zero.
    row = findfirst(i->case.opf_u.J[i,4]==1,eachindex(case.opf_u.c))
    case.opf_u.c[row] = -1.04
    _,active = SP.get_straight_line_path(case,[.8,1.04],[1.2,1.04],ts)
    result = SP.certify_path(case,active)
    @test result.status == :certified && result.arithmetic == :exact_fallback
end

@testset "Continuous path certificates" begin
    two_bus()
    nine_bus()
    disconnected_nine_bus()
end

@testset "Public solver reports a certified path" begin
    report = Ref{Any}(nothing)
    endpoints = (;u_start=[.4,1.,1.],u_end=[1.6,1.,1.],K=2,certificates=report)
    rejected = run_case(casefile("case2_tube");endpoints...)
    @test report[].selected == :none && isinf(rejected[2]) && isnan(rejected[4])
    for keep in (false,true)
        metrics = run_case(casefile("case2_tube");endpoints...,max_added_points=1,preserve_waypoints=keep)
        @test report[].selected == :repaired && isfinite(metrics[4])
        @test report[].repair.certified_additional == Int(keep) && report[].repair.minimum_proved
    end
    metrics = run_case(casefile("case9dongchan");certificates=report)
    @test report[].selected == :restored && report[].restoration.status == :certified
    @test report[].optimization.status == :violated && isfinite(metrics[4])
end
