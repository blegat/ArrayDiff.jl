# Expose the AC-OPF objectives and equality residuals to NLPModels solvers.
const ACOPF_DIR = joinpath(@__DIR__, "..", "acopf")
include(joinpath(ACOPF_DIR, "ACOPF.jl"))
include("../arraydiff_nlp_model.jl")

function _acopf_nlp(problem, name)
    nlp = ArrayDiffNLPModel(
        problem.objective,
        [group.evaluator for group in problem.groups],
        n_variables(problem),
        problem.lb,
        problem.ub,
        problem.x0;
        name = name,
    )
    return nlp, problem.objective_offset
end

function build_rect_nlp(data::RectData; kwargs...)
    return _acopf_nlp(build_rect(data; kwargs...), "acopf-rect")
end

function build_polar_nlp(data::PolarData; kwargs...)
    return _acopf_nlp(build_polar(data; kwargs...), "acopf-polar")
end
