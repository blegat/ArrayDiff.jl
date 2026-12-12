"""
    ArrayNonlinearFunction{N} <: MOI.AbstractVectorFunction

Represents an N-dimensional array-valued nonlinear function for MOI.

The `output_dimension` is `prod(size)`, the length of the vectorization of the
array, since `MOI.AbstractVectorFunction` cannot represent multidimensional
arrays. No actual vectorization node is added to the expression graph.

## Fields

  - `head::Symbol`: the operator (e.g., `:*`, `:tanh`)
  - `args::Vector{Any}`: arguments, which may be `ArrayNonlinearFunction`,
    `MOI.ScalarNonlinearFunction`, `MOI.VariableIndex`, a real scalar or array,
    or `GenOpt.ContiguousArrayOfVariables`
  - `size::NTuple{N,Int}`: the dimensions of the output array
  - `broadcasted::Bool`: whether this is a broadcasted operation
"""
struct ArrayNonlinearFunction{N} <: MOI.AbstractVectorFunction
    head::Symbol
    args::Vector{Any}
    size::NTuple{N,Int}
    broadcasted::Bool
end

function MOI.output_dimension(f::ArrayNonlinearFunction)
    return prod(f.size)
end

function Base.copy(f::ArrayNonlinearFunction{N}) where {N}
    return ArrayNonlinearFunction{N}(
        f.head,
        copy(f.args),
        f.size,
        f.broadcasted,
    )
end

# An `ArrayNonlinearFunction` is always in canonical form (there are no
# duplicate/zero terms to merge as there would be for an affine function), so
# `canonicalize!` — called by MOI when a constraint is added to a cache — is a
# no-op. Without this, adding an `ArrayNonlinearFunction`-in-set constraint to
# a model errors.
MOI.Utilities.canonicalize!(f::ArrayNonlinearFunction) = f

# map_indices: remap MOI.VariableIndex values during MOI.copy_to
function MOI.Utilities.map_indices(
    index_map::F,
    f::ArrayNonlinearFunction{N},
) where {F<:Function,N}
    new_args = Any[_map_indices_arg(index_map, a) for a in f.args]
    return ArrayNonlinearFunction{N}(f.head, new_args, f.size, f.broadcasted)
end

function _map_indices_arg(index_map::F, x::ArrayNonlinearFunction) where {F}
    return MOI.Utilities.map_indices(index_map, x)
end

function _map_indices_arg(::F, x::AbstractArray{<:Real}) where {F}
    return x
end

function _map_indices_arg(::F, x::Real) where {F}
    return x
end

function _map_indices_arg(index_map::F, x) where {F}
    return MOI.Utilities.map_indices(index_map, x)
end

const _SCALAR_OPERATORS = filter(
    op -> isdefined(MOI.Nonlinear, op),
    union(
        MOI.Nonlinear.DEFAULT_UNIVARIATE_OPERATORS,
        MOI.Nonlinear.DEFAULT_MULTIVARIATE_OPERATORS,
        [:<, :<=, :(==), :>=, :>],
    ),
)
function _builtin_array_operator(head)
    if head == :sum_dims
        return (a, dims) -> sum(a; dims = Tuple(Int.(dims)))
    elseif head == :row
        return hcat
    elseif head == :ifelse
        return (c, a, b) -> ifelse(Bool(c), a, b)
    elseif head in DEFAULT_MULTIVARIATE_OPERATORS
        return _default_op_function(head)
    elseif head in _SCALAR_OPERATORS
        return getfield(MOI.Nonlinear, head)
    end
    return nothing
end

_lower_array(a::Union{Real,AbstractArray{<:Real}}, slots, model) = x -> a
function _local_slot!(slots, v)
    return get!(slots, v, length(slots) + 1)
end
function _lower_array(v::MOI.VariableIndex, slots, model)
    i = _local_slot!(slots, v)
    return x -> x[i]
end
function _lower_array(v::AbstractArray{MOI.VariableIndex}, slots, model)
    indices = [_local_slot!(slots, var) for var in vec(v)]
    if !isempty(indices) && indices == first(indices):last(indices)
        return _variable_array(first(indices):last(indices), size(v))
    end
    return _variable_array(indices, size(v))
end
# Reshaping the complete input preserves its native array and tangent types.
function _variable_array(indices::UnitRange, shape)
    return function (x)
        if length(indices) == length(x)
            return reshape(x, shape)
        end
        return reshape(view(x, indices), shape)
    end
end
_variable_array(indices, shape) = x -> reshape(view(x, indices), shape)
function _lower_array(
    f::Union{MOI.ScalarAffineFunction,MOI.ScalarQuadraticFunction},
    slots,
    model,
)
    return _lower_array(convert(MOI.ScalarNonlinearFunction, f), slots, model)
end
function _lower_array(
    f::Union{ArrayNonlinearFunction,MOI.ScalarNonlinearFunction},
    slots,
    model,
)
    fs = Tuple(_lower_array(a, slots, model) for a in f.args)
    head = f.head
    dotted = f isa ArrayNonlinearFunction && f.broadcasted
    if startswith(string(head), ".")
        head = Symbol(string(head)[2:end])
        dotted = true
    end
    attr = UserDefinedArrayOperator(head; arity = length(fs))
    op = MOI.supports(model, attr) ? MOI.get(model, attr) : nothing
    if isnothing(op)
        op = _builtin_array_operator(head)
    end
    if isnothing(op)
        throw(MOI.UnsupportedNonlinearOperator(head))
    end
    return dotted ? _broadcast_array_call(op, fs) : _array_call(op, fs)
end
_broadcast_array_call(op, fs) = x -> broadcast(op, map(f -> f(x), fs)...)
_array_call(op, fs) = x -> op(map(f -> f(x), fs)...)

function MOI.Utilities.eval_variables(
    value_fn,
    model::MOI.ModelLike,
    f::ArrayNonlinearFunction,
)
    slots = Dict{MOI.VariableIndex,Int}()
    expr = _lower_array(f, slots, model)
    variables = sort!(collect(keys(slots)); by = v -> slots[v])
    return vec(expr(map(value_fn, variables)))
end
