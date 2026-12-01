# Pass a checkout of the OPF-only adaptive implementation as the sole argument.
using LinearAlgebra, Logging, Printf, Statistics
length(ARGS) == 1 || error("usage: compare_path_repair.jl BASELINE_CHECKOUT")
module Baseline
include(joinpath(abspath(ARGS[1]),"barrier_case_time_v2.jl"))
end
module Timed
include(joinpath(@__DIR__,"..","barrier_case_time_v2.jl"))
end
BLAS.set_num_threads(1)
const case_file = abspath(joinpath(@__DIR__,"..","MATPOWER","case9dongchan.m"))
function measured(implementation)
    reports = Ref{Any}(nothing)
    result = implementation.run_case(case_file;certificates=reports,max_added_points=0)
    isfinite(result[4]) || error("no accepted 9-bus result")
    if implementation === Timed
        @assert reports[].repair.certificate.opf.status == reports[].repair.speed.status == :certified
    end
    return 1000result[5]
end
samples = Dict(Baseline=>Float64[],Timed=>Float64[])
with_logger(NullLogger()) do
    redirect_stdout(devnull) do
        measured(Baseline)
        measured(Timed)
        for i in 1:7, implementation in (isodd(i) ? (Baseline,Timed) : (Timed,Baseline))
            push!(samples[implementation],measured(implementation))
        end
    end
end
@printf("9-bus adaptive, warm paired medians: previous %.3f ms, joint %.3f ms, paired difference %.3f ms\n",
        median(samples[Baseline]),median(samples[Timed]),median(samples[Timed].-samples[Baseline]))
