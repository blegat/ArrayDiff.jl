# Largely inspired by MathOptInterface/src/Nonlinear/model.jl
# Most functions have been copy-pasted and slightly modified to adapt to small changes in OperatorRegistry and Model.

function MOI.is_empty(model::Model)
    return model.objective === nothing &&
           model.residual === nothing &&
           isempty(model.expressions) &&
           isempty(model.constraints) &&
           isempty(model.parameters) &&
           isempty(model.operators.registered_univariate_operators) &&
           isempty(model.operators.registered_multivariate_operators) &&
           model.objective_sense == MOI.FEASIBILITY_SENSE &&
           model.last_constraint_index == 0
end

function MOI.empty!(model::Model)
    model.objective = nothing
    model.residual = nothing
    empty!(model.expressions)
    empty!(model.constraints)
    empty!(model.parameters)
    model.operators = OperatorRegistry()
    model.objective_sense = MOI.FEASIBILITY_SENSE
    model.last_constraint_index = 0
    return
end

function set_objective(model::Model, obj)
    model.objective = parse_expression(model, obj)
    if model.objective_sense == MOI.FEASIBILITY_SENSE
        model.objective_sense = MOI.MIN_SENSE
    end
    return
end

function set_residual!(model::Model, residual)
    model.residual = parse_expression(model, residual)
    return
end

function add_constraint(
    model::Model{T},
    func,
    set::Union{_ScalarSet{T},_VectorSet},
) where {T}
    f = parse_expression(model, func)
    model.last_constraint_index += 1
    index = ConstraintIndex(model.last_constraint_index)
    model.constraints[index] = Constraint(f, set)
    return index
end

function add_parameter(model::Model{T}, value::Real) where {T}
    push!(model.parameters, convert(T, value))
    return ParameterIndex(length(model.parameters))
end

function add_expression(model::Model, expr)
    push!(model.expressions, parse_expression(model, expr))
    return ExpressionIndex(length(model.expressions))
end

function Base.getindex(model::Model, index::ExpressionIndex)
    return model.expressions[index.value]
end

function register_operator(model::Model, op::Symbol, nargs::Int, f::Function...)
    return register_operator(model.operators, op, nargs, f...)
end

function register_operator(
    registry::OperatorRegistry,
    op::Symbol,
    nargs::Int,
    f::Function...,
)
    return _register_operator(registry, op, nargs) do
        if nargs == 1
            return _UnivariateOperator(op, f...)
        end
        return Nonlinear._MultivariateOperator{nargs}(op, f...)
    end
end

function _register_operator(make_operator, registry, name, arity)
    if arity < 1
        throw(ArgumentError("Operator $name must have positive arity."))
    end
    if haskey(registry.univariate_operator_to_id, name) ||
       haskey(registry.multivariate_operator_to_id, name)
        error("Operator $name is already registered.")
    end
    if arity == 1
        names = registry.univariate_operators
        ids = registry.univariate_operator_to_id
        operators = registry.registered_univariate_operators
    else
        names = registry.multivariate_operators
        ids = registry.multivariate_operator_to_id
        operators = registry.registered_multivariate_operators
    end
    push!(operators, make_operator())
    push!(names, name)
    ids[name] = length(names)
    return
end

"""
    register_chainrules_operator(registry::OperatorRegistry, op, f; arity)

Register `f` under `op` for calls with `arity` arguments. Ordinary calls use
`ChainRulesCore.rrule(f, args...)` on the whole arguments. Dotted calls use
the scalar rule elementwise and sum cotangents over broadcast dimensions.
Forward products use `ChainRulesCore.frule` when available. Unary dotted
calls fall back to ForwardDiff without a scalar rule.
"""
function register_chainrules_operator(
    registry::OperatorRegistry,
    op::Symbol,
    f::Function;
    arity::Int,
)
    return _register_operator(registry, op, arity) do
        return _ChainRulesOperator(f, arity)
    end
end

"""
    UserDefinedArrayOperator(name::Symbol; arity::Int) <: MOI.AbstractModelAttribute

Model-level attribute analogous to [`MOI.UserDefinedFunction`](@ref) used to
register a user-defined array operator whose reverse-mode derivative comes from
`ChainRulesCore.rrule`. Set it with the Julia function as the value, for
example `MOI.set(model, ArrayDiff.UserDefinedArrayOperator(:relu; arity = 1), relu)`.
"""
struct UserDefinedArrayOperator <: MOI.AbstractModelAttribute
    name::Symbol
    arity::Int
    UserDefinedArrayOperator(name::Symbol; arity::Int) = new(name, arity)
end

function MOI.set(model::Model, attr::UserDefinedArrayOperator, f::Function)
    register_chainrules_operator(
        model.operators,
        attr.name,
        f;
        arity = attr.arity,
    )
    return
end

MOI.supports(::Model, ::UserDefinedArrayOperator) = true

function MOI.get(model::Model, attr::UserDefinedArrayOperator)
    registry = model.operators
    if attr.arity == 1
        id = get(registry.univariate_operator_to_id, attr.name, 0)
        if id <= registry.univariate_user_operator_start
            return nothing
        end
        op = _registered_univariate(registry, id)
    else
        id = get(registry.multivariate_operator_to_id, attr.name, 0)
        if id <= registry.multivariate_user_operator_start
            return nothing
        end
        op = _registered_multivariate(registry, id)
    end
    return op isa _ChainRulesOperator && op.N == attr.arity ? op.f : nothing
end

function MOI.features_available(evaluator::Evaluator)
    features = Symbol[]
    if evaluator.backend !== nothing
        append!(features, MOI.features_available(evaluator.backend))
    end
    if !(:ExprGraph in features)
        push!(features, :ExprGraph)
    end
    return features
end
