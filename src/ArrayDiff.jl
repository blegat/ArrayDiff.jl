# Copyright (c) 2017: Miles Lubin and contributors
# Copyright (c) 2017: Google Inc.
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module ArrayDiff

import ChainRulesCore
import ForwardDiff
import GenOpt
import LinearAlgebra
import MathOptInterface as MOI
const Nonlinear = MOI.Nonlinear
import SparseArrays
import SparseMatrixColorings as SMC
import OrderedCollections

"""
    Mode{S}([coloring_algorithm]) <: MOI.Nonlinear.AbstractAutomaticDifferentiation

Fork of `MOI.Nonlinear.SparseReverseMode` to add array support.

The type parameter `S` is the storage type used for the AD tape (forward,
partials, and reverse storage of each subexpression). It must satisfy
`S<:AbstractVector{<:Real}`. Defaults to `Vector{Float64}`. Pass a different
`S` (for example `Vector{Float32}` or `CuVector{Float64}`) to run AD in
another precision or keep the tape on a GPU.

The optional `coloring_algorithm` defaults to SMC's greedy coloring with
substitution decompression.

Select this mode explicitly with the `MOI.AutomaticDifferentiationBackend()`
attribute. With JuMP's `direct_model`, set the attribute before adding any
model data.
"""
struct Mode{S<:AbstractVector{<:Real},C<:SMC.GreedyColoringAlgorithm} <:
       MOI.Nonlinear.AbstractAutomaticDifferentiation
    coloring_algorithm::C
end

function Mode{S}(
    coloring_algorithm::SMC.GreedyColoringAlgorithm = SMC.GreedyColoringAlgorithm(;
        decompression = :substitution,
    ),
) where {S<:AbstractVector{<:Real}}
    return Mode{S,typeof(coloring_algorithm)}(coloring_algorithm)
end

function Mode(coloring_algorithm::SMC.GreedyColoringAlgorithm)
    return Mode{Vector{Float64}}(coloring_algorithm)
end

Mode() = Mode{Vector{Float64}}()

"""
    DifferentiationBackend(ad; hessian_backend = dense_ad(ad),
                           array_jacobian_backend = ad)
    DifferentiationBackend(forward, reverse; hessian_backend = forward,
                           coloring_algorithm = GreedyColoringAlgorithm(),
                           array_jacobian_backend = forward)

Use a DifferentiationInterface AD backend to evaluate GenOpt constraint groups
and lazy sums, as well as ArrayDiff array expressions. Array operations receive
whole Julia arrays. The selected AD engine determines which element types and
derivative rules an operator must support. Array expressions support objective
gradients, coordinate Jacobians, and forward and transpose Jacobian products.
A dense array Jacobian includes all distinct inputs of that expression.
Supply an `AutoSparse` with a global structural sparsity detector as
`array_jacobian_backend` to color and return just the structural entries.
The pattern must hold at every solver iterate. A detector supplied with a known
pattern uses the block's local columns in first-occurrence order. For example,

```julia
import DifferentiationInterface as DI
import ForwardDiff, SparseConnectivityTracer, SparseMatrixColorings

ad = DI.AutoForwardDiff()
jac = DI.AutoSparse(ad;
    sparsity_detector = SparseConnectivityTracer.TracerSparsityDetector(),
    coloring_algorithm = SparseMatrixColorings.GreedyColoringAlgorithm(),
)
mode = ArrayDiff.DifferentiationBackend(ad; array_jacobian_backend = jac)
```

Load DifferentiationInterface and the chosen AD package, then set
`MOI.AutomaticDifferentiationBackend()` before adding model data.
Set `hessian_backend = nothing` for first-order optimization.
With `AutoForwardDiff()`, each constraint template shares local derivative
directions across its instances. ArrayDiff assembles literal affine partials
directly and sends the remaining local inputs through ForwardDiff.

The two-backend form colors the Jacobian of each GenOpt constraint family
in both directions and uses the one with fewer
colors, choosing forward mode on ties. The default coloring algorithm is
`SparseMatrixColorings.GreedyColoringAlgorithm()`. Objective derivatives
and Hessians use the same local templates as the one-backend form.
"""
struct DifferentiationBackend{G,H,J,A} <:
       MOI.Nonlinear.AbstractAutomaticDifferentiation
    gradient::G
    hessian::H
    jacobian::J
    array_jacobian::A
end

# Override basic math functions to return NaN instead of throwing errors.
# This is what NLP solvers expect, and sometimes the results aren't needed
# anyway, because the code may compute derivatives wrt constants.
import NaNMath:
    sin,
    cos,
    tan,
    asin,
    acos,
    acosh,
    atanh,
    log,
    log2,
    log10,
    lgamma,
    log1p,
    pow,
    sqrt

include("coloring.jl")
include("graph_tools.jl")
include("sizes.jl")
include("univariate_expressions.jl")
include("operators.jl")
include("types.jl")
include("utils.jl")

include("first_order.jl")
include("reverse_mode.jl")
include("forward_mode.jl")
include("forward_over_reverse.jl")
include("mathoptinterface_api.jl")
include("model.jl")
include("parse.jl")
include("evaluator.jl")

include("array_nonlinear_function.jl")
include("parse_moi.jl")

"""
    from_onnx(model; inputs)

Translate an ONNX `ModelProto` into a Julia `Expr` (or `Dict{String,Expr}` for
multi-output graphs) suitable for `ArrayDiff.set_objective` or for composing
further with `sum`, `LinearAlgebra.norm`, etc.

`inputs` maps each ONNX graph-input name to the Julia value that should stand
in for it — typically a `Vector{MOI.VariableIndex}` or a
`Matrix{MOI.VariableIndex}` of the appropriate shape. Initializer tensors are
inlined as `Vector{Float64}` / `Matrix{Float64}` constants.

The implementation lives in the package extension `ArrayDiffONNXExt`, which is
loaded automatically once `ONNX` is imported alongside `ArrayDiff`.
"""
function from_onnx end

model(::Mode{S}) where {S} = Model{eltype(S)}()

# Hook so that solvers using `MOI.Nonlinear.model(backend)` (for example,
# NLopt and NLPModelsJuMP) receive an ArrayDiff model for an ArrayDiff mode.
# ArrayDiff handles scalar nonlinear functions. The outer layers own quadratic
# functions, decision variables, bounds, and vector nonlinear oracles.
function Nonlinear.model(mode::Mode)
    return Nonlinear.ModelWithQuad(Nonlinear.ModelWithOracles(model(mode)))
end

# Extend MOI.Nonlinear.set_objective so that solvers calling
# MOI.Nonlinear.set_objective(arraydiff_model, snf) dispatch here.
function Nonlinear.set_objective(model::Model, obj::MOI.ScalarNonlinearFunction)
    model.objective = parse_expression(model, obj)
    if model.objective_sense == MOI.FEASIBILITY_SENSE
        model.objective_sense = MOI.MIN_SENSE
    end
    return
end

function Nonlinear.set_objective(model::Model, ::Nothing)
    model.objective = nothing
    return
end

MOI.supports_incremental_interface(::Model) = true
MOI.supports(::Model, ::MOI.ObjectiveSense) = true
MOI.get(model::Model, ::MOI.ObjectiveSense) = model.objective_sense
function MOI.set(model::Model, ::MOI.ObjectiveSense, sense)
    model.objective_sense = sense
    return
end
function MOI.supports(
    ::Model,
    ::MOI.ObjectiveFunction{MOI.ScalarNonlinearFunction},
)
    return true
end
function MOI.set(
    model::Model,
    ::MOI.ObjectiveFunction{MOI.ScalarNonlinearFunction},
    f::MOI.ScalarNonlinearFunction,
)
    return Nonlinear.set_objective(model, f)
end

function MOI.supports_constraint(
    ::Model{T},
    ::Type{MOI.ScalarNonlinearFunction},
    ::Type{S},
) where {
    T,
    S<:Union{MOI.LessThan{T},MOI.GreaterThan{T},MOI.EqualTo{T},MOI.Interval{T}},
}
    return true
end
function MOI.add_constraint(
    model::Model{T},
    f::MOI.ScalarNonlinearFunction,
    s::S,
) where {
    T,
    S<:Union{MOI.LessThan{T},MOI.GreaterThan{T},MOI.EqualTo{T},MOI.Interval{T}},
}
    ci = add_constraint(model, f, s)
    return MOI.ConstraintIndex{typeof(f),S}(ci.value)
end
function MOI.is_valid(
    model::Model{T},
    ci::MOI.ConstraintIndex{MOI.ScalarNonlinearFunction,S},
) where {
    T,
    S<:Union{MOI.LessThan{T},MOI.GreaterThan{T},MOI.EqualTo{T},MOI.Interval{T}},
}
    return haskey(model.constraints, ConstraintIndex(ci.value))
end

function MOI.supports_constraint(
    ::Model,
    ::Type{<:ArrayNonlinearFunction},
    ::Type{<:_VectorSet},
)
    return true
end
function MOI.add_constraint(
    model::Model,
    f::ArrayNonlinearFunction,
    s::_VectorSet,
)
    if MOI.output_dimension(f) != MOI.dimension(s)
        throw(
            DimensionMismatch(
                "Function of output dimension $(MOI.output_dimension(f)) " *
                "does not match the dimension $(MOI.dimension(s)) of the set.",
            ),
        )
    end
    ci = add_constraint(model, f, s)
    return MOI.ConstraintIndex{typeof(f),typeof(s)}(ci.value)
end
function MOI.is_valid(
    model::Model,
    ci::MOI.ConstraintIndex{<:ArrayNonlinearFunction,<:_VectorSet},
)
    return haskey(model.constraints, ConstraintIndex(ci.value))
end

# Rows of the constraint `index`, in the order of `constraint_bounds`.
function _rows(model::Model, ci::MOI.ConstraintIndex)
    index = ConstraintIndex(ci.value)
    offset = 0
    for (key, constraint) in model.constraints
        dim = _dimension(constraint.set)
        if key == index
            return offset .+ (1:dim)
        end
        offset += dim
    end
    return throw(MOI.InvalidIndex(ci))
end
function MOI.Utilities.rows(
    model::Model,
    ci::MOI.ConstraintIndex{
        MOI.ScalarNonlinearFunction,
        <:MOI.AbstractScalarSet,
    },
)
    return only(_rows(model, ci))
end
function MOI.Utilities.rows(
    model::Model,
    ci::MOI.ConstraintIndex{<:ArrayNonlinearFunction,<:_VectorSet},
)
    return _rows(model, ci)
end
function MOI.Utilities.constraint_bounds(model::Model{T}) where {T}
    bounds = _row_bounds(model)
    return MOI.Utilities.Hyperrectangle(
        T[b.lower for b in bounds],
        T[b.upper for b in bounds],
    )
end
function Nonlinear.constraint_dual_starts(model::Model{T}) where {T}
    return fill(nothing, length(_row_bounds(model)))
end

# Create an ArrayDiff Evaluator from an ArrayDiff Model.
function Evaluator(
    model::ArrayDiff.Model,
    mode::Mode{S},
    ordered_variables::Vector{MOI.VariableIndex},
) where {S<:AbstractVector{<:Real}}
    return Evaluator(
        model,
        NLPEvaluator{eltype(S),S}(
            model,
            ordered_variables,
            mode.coloring_algorithm,
        ),
    )
end

# Called by solvers via MOI.Nonlinear.Evaluator(nlp_model, ad_backend, vars).
# When nlp_model is an ArrayDiff.Model (created by model(::Mode)),
# the model already has the parsed objective — just build the evaluator.
function Nonlinear.Evaluator(
    model::ArrayDiff.Model,
    mode::Mode,
    ordered_variables::Vector{MOI.VariableIndex},
)
    return Evaluator(model, mode, ordered_variables)
end

include("JuMP/JuMP.jl")

end  # module
