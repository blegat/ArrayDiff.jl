# A block is evaluated on the distinct solver columns used by one expression.
# Only its input and its result at the MOI boundary are vectors.
mutable struct ArrayBlock{F}
    f::F
    columns::Vector{Int}
    x::Vector{Float64}
    input_direction::Vector{Float64}
    output_direction::Vector{Float64}
    gradient_prep::Any
    pushforward_prep::Any
    pullback_prep::Any
end

_uses_arrays(f, operators) = false
function _uses_arrays(
    ::Union{ArrayDiff.ArrayNonlinearFunction,AbstractArray},
    operators,
)
    return true
end
function _uses_arrays(f::MOI.ScalarNonlinearFunction, operators)
    return haskey(operators, (f.head, length(f.args))) ||
           any(a -> _uses_arrays(a, operators), f.args)
end

function _array_block(f, columns, operators; residual)
    slots = Dict{MOI.VariableIndex,Int}()
    expr = _lower(f, slots, operators)
    cols = zeros(Int, length(slots))
    for (v, i) in slots
        cols[i] = columns[v]
    end
    n = MOI.output_dimension(f)
    if residual
        expr =
            f isa MOI.AbstractVectorFunction ? _vectorize(expr) :
            _wrap_scalar(expr)
    end
    return ArrayBlock(
        expr,
        cols,
        zeros(length(cols)),
        zeros(length(cols)),
        zeros(n),
        nothing,
        nothing,
        nothing,
    )
end
_vectorize(f) = x -> vec(f(x))
_wrap_scalar(f) = x -> [f(x)]

_lower(a::Union{Real,AbstractArray{<:Real}}, slots, operators) = x -> a
function _local_slot!(slots, v)
    return get!(slots, v, length(slots) + 1)
end
function _lower(v::MOI.VariableIndex, slots, operators)
    i = _local_slot!(slots, v)
    return x -> x[i]
end
function _lower(v::AbstractArray{MOI.VariableIndex}, slots, operators)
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
function _lower(
    f::Union{MOI.ScalarAffineFunction,MOI.ScalarQuadraticFunction},
    slots,
    operators,
)
    return _lower(convert(MOI.ScalarNonlinearFunction, f), slots, operators)
end
function _lower(
    f::Union{ArrayDiff.ArrayNonlinearFunction,MOI.ScalarNonlinearFunction},
    slots,
    operators,
)
    fs = Tuple(_lower(a, slots, operators) for a in f.args)
    head = f.head
    dotted = f isa ArrayDiff.ArrayNonlinearFunction && f.broadcasted
    if startswith(string(head), ".")
        head = Symbol(string(head)[2:end])
        dotted = true
    end
    op = get(operators, (head, length(fs))) do
        if head == :sum_dims
            return (a, dims) -> sum(a; dims = Tuple(Int.(dims)))
        elseif head == :row
            return (args...) -> hcat(args...)
        elseif head in ArrayDiff.DEFAULT_MULTIVARIATE_OPERATORS &&
               head != :ifelse
            return ArrayDiff._default_op_function(head)
        end
        return _operator(head)
    end
    return dotted ? _broadcast(op, fs) : _call(op, fs)
end
_broadcast(op, fs) = x -> broadcast(op, map(f -> f(x), fs)...)
_call(op, fs) = x -> op(map(f -> f(x), fs)...)

function _gather_block!(dest, columns, x)
    for (i, col) in enumerate(columns)
        dest[i] = x[col]
    end
    return dest
end
function _scatter_add!(y, columns, v, scale = 1)
    for (i, col) in enumerate(columns)
        y[col] += scale * v[i]
    end
    return
end
function _array_gradient!(b, y, x, ad, scale)
    if isempty(b.columns)
        return
    end
    _gather_block!(b.x, b.columns, x)
    if isnothing(b.gradient_prep)
        b.gradient_prep = DI.prepare_gradient(b.f, ad, b.x)
    end
    DI.gradient!(b.f, b.input_direction, b.gradient_prep, ad, b.x)
    _scatter_add!(y, b.columns, b.input_direction, scale)
    return
end
function _pushforward!(b, y, x, w, ad)
    if isempty(b.columns) || isempty(y)
        fill!(y, 0)
        return
    end
    _gather_block!(b.x, b.columns, x)
    seed = (_gather_block!(b.input_direction, b.columns, w),)
    if isnothing(b.pushforward_prep)
        b.pushforward_prep = DI.prepare_pushforward(b.f, ad, b.x, seed)
    end
    DI.pushforward!(
        b.f,
        (b.output_direction,),
        b.pushforward_prep,
        ad,
        b.x,
        seed,
    )
    copyto!(y, b.output_direction)
    return
end
function _pullback!(b, y, x, w, ad)
    if isempty(b.columns) || isempty(w)
        return
    end
    _gather_block!(b.x, b.columns, x)
    seed = (copyto!(b.output_direction, w),)
    if isnothing(b.pullback_prep)
        b.pullback_prep = DI.prepare_pullback(b.f, ad, b.x, seed)
    end
    DI.pullback!(b.f, (b.input_direction,), b.pullback_prep, ad, b.x, seed)
    _scatter_add!(y, b.columns, b.input_direction)
    return
end
