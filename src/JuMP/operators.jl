function _matmul(::Type{V}, A, B) where {V}
    return GenericMatrixExpr{V}(:*, Any[A, B], (size(A, 1), size(B, 2)), false)
end

function Base.:(*)(A::AbstractJuMPMatrix, B::AbstractMatrix)
    return _matmul(JuMP.variable_ref_type(A), A, B)
end
function Base.:(*)(A::AbstractMatrix, B::AbstractJuMPMatrix)
    return _matmul(JuMP.variable_ref_type(B), A, B)
end
function Base.:(*)(A::AbstractJuMPMatrix, B::AbstractJuMPMatrix)
    return _matmul(JuMP.variable_ref_type(A), A, B)
end

# Matrix-vector products: output is a 1-D `GenericArrayExpr` of length
# `size(A, 1)`. Allows users to write `W * x` for a vector variable `x`.
function _matvec(::Type{V}, A, b) where {V}
    return GenericArrayExpr{V,1}(:*, Any[A, b], (size(A, 1),), false)
end

function Base.:(*)(A::AbstractJuMPMatrix, b::AbstractVector)
    return _matvec(JuMP.variable_ref_type(A), A, b)
end

function Base.:(*)(A::AbstractMatrix, b::AbstractJuMPVector{T}) where {T}
    return _matvec(JuMP.variable_ref_type(b), A, b)
end

# Disambiguate against `LinearAlgebra.:*(::Diagonal, ::AbstractVector)`.
function Base.:(*)(
    A::LinearAlgebra.Diagonal,
    b::AbstractJuMPVector{T},
) where {T}
    return _matvec(JuMP.variable_ref_type(b), A, b)
end

function Base.:(*)(A::AbstractJuMPMatrix, b::AbstractJuMPVector{T}) where {T}
    return _matvec(JuMP.variable_ref_type(A), A, b)
end

# The JuMP macros rewrite `A * x` into MutableArithmetics calls whose generic
# matrix-vector product would silently scalarize the (indexable)
# `ArrayOfVariables` into a `Vector{AffExpr}`, defeating the vectorization.
# Route it back to the whole-array product.
function JuMP._MA.operate(
    ::typeof(*),
    A::AbstractMatrix{<:Real},
    x::AbstractJuMPArray,
)
    return A * x
end

function __broadcast(
    ::Type{V},
    axes::NTuple{N,Base.OneTo{Int}},
    op::Function,
    args::Vector{Any},
) where {V,N}
    return GenericArrayExpr{V,N}(Symbol(op), args, length.(axes), true)
end

function _broadcast(::Type{V}, op::Function, args...) where {V}
    # The JuMP macros rewrite broadcasted `.+`/`.-` into MutableArithmetics'
    # fused `add_mul`/`sub_mul` (`op(a, b, c...) = a ± b * c * ...`). The AD
    # tape only knows the elementary operators, so normalize here:
    if op === JuMP._MA.add_mul || op === JuMP._MA.sub_mul
        base = args[1]
        rest = length(args) == 2 ? args[2] : _broadcast(V, *, args[2:end]...)
        return _broadcast(V, op === JuMP._MA.add_mul ? (+) : (-), base, rest)
    end
    return __broadcast(
        V,
        Broadcast.combine_axes(map(Base.broadcastable, args)...),
        op,
        Any[args...],
    )
end

function Base.broadcasted(op::Function, x::AbstractJuMPArray)
    return _broadcast(JuMP.variable_ref_type(x), op, x)
end

# `value.(x)` is a query, not an expression: return the solution values
# instead of building a `GenericArrayExpr`. (`collect` materializes the
# indexable `ArrayOfVariables` into a `Vector{VariableRef}` first.)
function Base.broadcasted(::typeof(JuMP.value), x::ArrayOfVariables)
    return JuMP.value.(collect(x))
end

function Base.broadcasted(op::Function, x::AbstractJuMPArray, y::AbstractArray)
    return _broadcast(JuMP.variable_ref_type(x), op, x, y)
end

function Base.broadcasted(op::Function, x::AbstractArray, y::AbstractJuMPArray)
    return _broadcast(JuMP.variable_ref_type(y), op, x, y)
end

function Base.broadcasted(
    op::Function,
    x::AbstractJuMPArray,
    y::AbstractJuMPArray,
)
    return _broadcast(JuMP.variable_ref_type(x), op, x, y)
end

function Base.broadcasted(
    op::Function,
    x::AbstractJuMPArray,
    y::Union{Number,JuMP.AbstractJuMPScalar},
)
    return _broadcast(JuMP.variable_ref_type(x), op, x, y)
end

function Base.broadcasted(
    op::Function,
    x::Union{Number,JuMP.AbstractJuMPScalar},
    y::AbstractJuMPArray,
)
    return _broadcast(JuMP.variable_ref_type(y), op, x, y)
end

function Base.broadcasted(
    ::typeof(Base.literal_pow),
    ::typeof(^),
    x::AbstractJuMPArray,
    ::Val{y},
) where {y}
    return Base.broadcasted(^, x, y)
end

function Base.sum(x::AbstractJuMPArray; dims = Colon())
    V = JuMP.variable_ref_type(x)
    if dims === Colon()
        return JuMP.GenericNonlinearExpr{V}(:sum, Any[x])
    end
    sz = ntuple(i -> i in dims ? 1 : size(x, i), ndims(x))
    dims_vec = JuMP.value_type(V)[d for d in dims]
    return GenericArrayExpr{V,ndims(x)}(:sum_dims, Any[x, dims_vec], sz, false)
end

import LinearAlgebra

function _array_norm(x::AbstractJuMPArray)
    V = JuMP.variable_ref_type(x)
    return JuMP.GenericNonlinearExpr{V}(:norm, Any[x])
end

# Define norm for each concrete AbstractJuMPArray subtype to avoid
# ambiguity with JuMP's error-throwing
#   LinearAlgebra.norm(::AbstractArray{<:AbstractJuMPScalar})
function LinearAlgebra.norm(x::GenericArrayExpr)
    return _array_norm(x)
end

function LinearAlgebra.norm(x::ArrayOfVariables)
    return _array_norm(x)
end

# Subtraction between array expressions and constant arrays
function Base.:(-)(
    x::AbstractJuMPArray{T,N},
    y::AbstractArray{S,N},
) where {S,T,N}
    V = JuMP.variable_ref_type(x)
    @assert size(x) == size(y)
    return GenericArrayExpr{V,N}(:-, Any[x, y], size(x), false)
end

function Base.:(-)(
    x::AbstractArray{S,N},
    y::AbstractJuMPArray{T,N},
) where {S,T,N}
    V = JuMP.variable_ref_type(y)
    @assert size(x) == size(y)
    return GenericArrayExpr{V,N}(:-, Any[x, y], size(y), false)
end

function Base.:(-)(
    x::AbstractJuMPArray{T,N},
    y::AbstractJuMPArray{S,N},
) where {T,S,N}
    V = JuMP.variable_ref_type(x)
    @assert JuMP.variable_ref_type(y) == V
    @assert size(x) == size(y)
    return GenericArrayExpr{V,N}(:-, Any[x, y], size(x), false)
end

# Addition between array expressions and constant arrays
function Base.:(+)(
    x::AbstractJuMPArray{T,N},
    y::AbstractArray{S,N},
) where {S,T,N}
    V = JuMP.variable_ref_type(x)
    @assert size(x) == size(y)
    return GenericArrayExpr{V,N}(:+, Any[x, y], size(x), false)
end

function Base.:(+)(
    x::AbstractArray{S,N},
    y::AbstractJuMPArray{T,N},
) where {S,T,N}
    V = JuMP.variable_ref_type(y)
    @assert size(x) == size(y)
    return GenericArrayExpr{V,N}(:+, Any[x, y], size(y), false)
end

function Base.:(+)(
    x::AbstractJuMPArray{T,N},
    y::AbstractJuMPArray{S,N},
) where {T,S,N}
    V = JuMP.variable_ref_type(x)
    @assert JuMP.variable_ref_type(y) == V
    @assert size(x) == size(y)
    return GenericArrayExpr{V,N}(:+, Any[x, y], size(x), false)
end

# ── Evaluator helper ─────────────────────────────────────────────────────────

"""
    evaluator(f::Function, input_dim::Int; mode = Mode(), features = [:Grad, :Jac, :JacVec])

Compile a vector-valued Julia function `f` whose output is built with the
JuMP/ArrayDiff array operators into an [`Evaluator`](@ref) ready for
`eval_residual!` / `eval_residual_jtprod!`. The function is called once with a
fresh length-`input_dim` `ArrayOfVariables`, the resulting array expression
becomes the residual, and the evaluator is initialised with `features`.
"""
function evaluator(
    f::Function,
    input_dim::Int;
    mode = Mode(),
    features::Vector{Symbol} = Symbol[:Grad, :Jac, :JacVec],
)
    model = JuMP.Model()
    JuMP.@variable(model, x[1:input_dim], container = ArrayOfVariables,)
    residual_expr = f(x)
    ad_model = Model()
    set_residual!(ad_model, JuMP.moi_function(residual_expr))
    eval = Evaluator(ad_model, mode, JuMP.index.(JuMP.all_variables(model)))
    MOI.initialize(eval, features)
    return eval
end

# ── User-defined array operators ─────────────────────────────────────────────

"""
    add_operator(model::Model, arity::Int, f::Function; name::Symbol = Symbol(f))

Register `f` as a user-defined array operator on `model` and return a
`JuMP.NonlinearOperator` wrapping it. Mirrors `JuMP.add_nonlinear_operator`:
the call internally does `MOI.set(model, UserDefinedArrayOperator(name; arity), f)`.
Use `op(x, y)` to apply the rule to whole arguments or `op.(x, y)` to
broadcast the scalar rule. The output shape of an ordinary call is determined
by [`infer_sizes`](@ref). Define `ChainRulesCore.frule` to compute a
Jacobian-vector product directly. With only an `rrule`, ArrayDiff applies the
pullback once per output component of that operator. Unary dotted calls also
support a ForwardDiff fallback.
"""
function add_operator(
    model::Model,
    arity::Int,
    f::Function;
    name::Symbol = Symbol(f),
)
    MOI.set(model, UserDefinedArrayOperator(name; arity), f)
    return JuMP.NonlinearOperator(_ChainRulesOperator(f, arity), name)
end

function (op::_ChainRulesOperator)(args...)
    return _operator_function(op, length(args))(args...)
end

function _build_user_op_expr(op, V, args; broadcasted = false)
    f = _operator_function(op.func, length(args))
    shapes = map(x -> size(Base.broadcastable(x)), args)
    out_sz =
        broadcasted ? infer_sizes(Base.broadcasted, f, shapes...) :
        infer_sizes(f, shapes...)
    if isempty(out_sz)
        head = broadcasted ? Symbol(".", op.head) : op.head
        return JuMP.GenericNonlinearExpr{V}(head, Any[args...])
    end
    return GenericArrayExpr{V,length(out_sz)}(
        op.head,
        Any[args...],
        Tuple(out_sz),
        broadcasted,
    )
end

function (op::JuMP.NonlinearOperator)(x::AbstractJuMPArray, args...)
    return _build_user_op_expr(op, JuMP.variable_ref_type(x), (x, args...))
end

const _ConstantOrScalar =
    Union{Real,AbstractArray{<:Real},JuMP.AbstractJuMPScalar}

function (op::JuMP.NonlinearOperator)(
    x::_ConstantOrScalar,
    y::AbstractJuMPArray,
    args...,
)
    return _build_user_op_expr(op, JuMP.variable_ref_type(y), (x, y, args...))
end

const _RegisteredJuMPOperator = JuMP.NonlinearOperator{<:_ChainRulesOperator}

function _registered_call(op, args, broadcasted)
    i = findfirst(
        x -> x isa Union{AbstractJuMPArray,JuMP.AbstractJuMPScalar},
        args,
    )
    if i === nothing
        if broadcasted
            return Base.broadcasted((xs...) -> op(xs...), args...)
        end
        return op.func(args...)
    end
    return _build_user_op_expr(
        op,
        JuMP.variable_ref_type(args[i]),
        args;
        broadcasted,
    )
end

function (op::_RegisteredJuMPOperator)(x::_ConstantOrScalar)
    return _registered_call(op, (x,), false)
end

function (op::_RegisteredJuMPOperator)(
    x::_ConstantOrScalar,
    y::_ConstantOrScalar,
    args...,
)
    return _registered_call(op, (x, y, args...), false)
end

function Base.broadcasted(op::_RegisteredJuMPOperator, args...)
    return _registered_call(op, args, true)
end
