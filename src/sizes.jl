"""
    struct Sizes
        ndims::Vector{Int}
        size_offset::Vector{Int}
        size::Vector{Int}
        storage_offset::Vector{Int}
    end

The node at index `k` is an array of `ndims[k]` dimensions and size `sizes[size_offset[k] .+ (1:ndims[k])]`.
Note that `size_offset` is a nonincreasing vector so that `sizes` can be filled in a forward pass,
which goes through the nodes in decreasing index order.
"""
struct Sizes
    ndims::Vector{Int}
    size_offset::Vector{Int}
    size::Vector{Int}
    storage_offset::Vector{Int}
end

function _size(sizes::Sizes, k::Int, dim::Int)
    return sizes.size[sizes.size_offset[k]+dim]
end

function _size(sizes::Sizes, k::Int)
    return view(sizes.size, sizes.size_offset[k] .+ Base.OneTo(sizes.ndims[k]))
end

function _length(sizes::Sizes, k::Int)
    if sizes.ndims[k] == 0
        return 1
    else
        return prod(_size(sizes, k))
    end
end

_eachindex(sizes::Sizes, k) = Base.OneTo(_length(sizes, k))

_length(sizes::Sizes) = sizes.storage_offset[end]

function _storage_range(sizes::Sizes, k::Int)
    return (sizes.storage_offset[k]+1):sizes.storage_offset[k+1]
end

"""
    _scalar_pos(sizes, k) -> Int

Tape index of node `k`'s single scalar slot. Useful when callers want to build
a 1-element view onto `forward_storage`/`reverse_storage` to do a
broadcast-style read or write that's safe on a GPU array.
"""
@inline _scalar_pos(sizes::Sizes, k::Int) = sizes.storage_offset[k] + 1

_is_object(f, k) = f.nodes[k].type == NODE_VALUE_BLOCK

function _getindex(storage::AbstractVector{T}, f, k::Int, j) where {T}
    if _is_object(f, k)
        if storage !== f.forward_storage
            return zero(T)
        end
        c = f.primals[k]
        if c isa Vector{T} || c isa Matrix{T}
            return c[j]
        end
        return convert(T, c[j])::T
    end
    return storage[f.sizes.storage_offset[k]+j]
end

function _setindex!(storage, value, f, k::Int, j)
    if !_is_object(f, k)
        storage[f.sizes.storage_offset[k]+j] = value
    end
    return value
end

function _setscalar!(storage::Vector, value, f, k::Int)
    if !_is_object(f, k)
        storage[_scalar_pos(f.sizes, k)] = value
    end
    return value
end

function _setscalar!(storage, value, f, k::Int)
    if !_is_object(f, k)
        _view_scalar(storage, f.sizes, k) .= value
    end
    return value
end

function _view_scalar(storage::AbstractVector, sizes::Sizes, k::Int)
    pos = _scalar_pos(sizes, k)
    return view(storage, reshape(pos:pos, ()))
end

"""
    _view_linear(storage, sizes, k) -> SubArray

Return a flat 1-D view of the slice of `storage` that holds node `k`'s array
value. The view aliases the underlying `storage` (no copy), so mutating it
writes back into the tape. For a scalar (`ndims[k] == 0`) node this returns
a length-1 vector view.

Use this for elementwise (broadcasted) operations and reductions that don't
need the array's natural shape — keeping the return type-stable
(`SubArray{T,1,...}`) avoids the heap-boxing that a multi-shape return type
would force.
"""
function _view_linear(storage::AbstractVector, sizes::Sizes, k::Int)
    offset = sizes.storage_offset[k]
    N = _length(sizes, k)
    return view(storage, (offset+1):(offset+N))
end

"""
    _view_matrix(storage, sizes, k) -> ReshapedArray

Return a 2-D view of the slice of `storage` that holds node `k`'s array
value. A 1-D node is treated as a column vector `(n, 1)` and a 0-D node as
`(1, 1)`. Always returns a 2-D `Base.ReshapedArray`, which is what callers
like `LinearAlgebra.mul!` need; keeping the return type-stable avoids
heap-boxing.
"""
function _view_matrix(storage::AbstractVector, sizes::Sizes, k::Int)
    @assert sizes.ndims[k] == 2
    offset = sizes.storage_offset[k]
    size_off = sizes.size_offset[k]
    m = sizes.size[size_off+1]
    n = sizes.size[size_off+2]
    v = view(storage, (offset+1):(offset+m*n))
    return reshape(v, (m, n))
end

# Array kernels consume shaped views of the tape or the original constant.
function _operand_views(storage, sizes, nodes, constants)
    return map!(Vector{Any}(undef, length(nodes)), eachindex(nodes)) do k
        if nodes[k].type == NODE_VALUE_BLOCK
            if constants === nothing
                return nothing
            end
            return _adapt_constant(storage, constants[nodes[k].index])
        elseif sizes.ndims[k] == 0
            return _view_scalar(storage, sizes, k)
        elseif sizes.ndims[k] == 1
            return _view_linear(storage, sizes, k)
        elseif sizes.ndims[k] == 2
            return _view_matrix(storage, sizes, k)
        end
        return reshape(_view_linear(storage, sizes, k), Tuple(_size(sizes, k)))
    end
end

"""
    @s(storage[node]) -> _getindex(storage, f, node, 1)
    @s(storage[node] = value) -> _setscalar!(storage, value, f, node)

This "at scalar" converts `getindex` and `setindex!` calls to access the
scalar in a vector corresponding to a node.
"""
macro s(expr)
    if Meta.isexpr(expr, :(=)) && length(expr.args) == 2
        lhs, rhs = expr.args
        @assert Meta.isexpr(lhs, :ref)
        @assert length(expr.args) == 2
        return Expr(
            :call,
            :_setscalar!,
            esc(lhs.args[1]),
            esc(rhs),
            esc(:f),
            esc(lhs.args[2]),
        )
    elseif Meta.isexpr(expr, :ref) && length(expr.args) == 2
        arr, idx = expr.args
        return Expr(:call, :_getindex, esc(arr), esc(:f), esc(idx), 1)
    else
        error("Unsupported expression `$expr`")
    end
end

"""
    @j(storage[node]) -> _getindex(storage, f, node, j)
    @j(storage[node] = value) -> _setindex!(storage, value, f, node, j)

This "at `j`" converts `getindex` and `setindex!` calls to access
the sub-array in a vector corresponding to a node at its `j`th index.
"""
macro j(expr)
    if Meta.isexpr(expr, :(=)) && length(expr.args) == 2
        lhs, rhs = expr.args
        @assert Meta.isexpr(lhs, :ref)
        @assert length(expr.args) == 2
        return Expr(
            :call,
            :_setindex!,
            esc(lhs.args[1]),
            esc(rhs),
            esc(:f),
            esc(lhs.args[2]),
            esc(:j),
        )
    elseif Meta.isexpr(expr, :ref) && length(expr.args) == 2
        arr, idx = expr.args
        return Expr(:call, :_getindex, esc(arr), esc(:f), esc(idx), esc(:j))
    else
        error("Unsupported expression `$expr`")
    end
end

# /!\ Can only be called in decreasing `k` order
function _add_size!(sizes::Sizes, k::Int, size)
    sizes.ndims[k] = length(size)
    sizes.size_offset[k] = length(sizes.size)
    append!(sizes.size, size)
    return
end

function _copy_size!(sizes::Sizes, k::Int, child::Int)
    sizes.ndims[k] = sizes.ndims[child]
    sizes.size_offset[k] = length(sizes.size)
    for i in (sizes.size_offset[child] .+ Base.OneTo(sizes.ndims[child]))
        push!(sizes.size, sizes.size[i])
    end
    return
end

function _assert_scalar_children(sizes, children_arr, children_indices, op)
    for c_idx in children_indices
        @inbounds ix = children_arr[c_idx]
        # We don't support nested vectors of vectors,
        # we only support real numbers and array of real numbers
        @assert sizes.ndims[ix] == 0 "Array argument when expected scalar argument for operator `$op`"
    end
end

"""
    infer_sizes(op, child_sizes...) -> shape

Return the output shape of applying `op` to arguments of shapes `child_sizes`.
Each `child_sizes[i]` is empty if argument `i` is a scalar (`()` or `Int[]`),
or any indexable container of positive integers if it is an array. The
returned shape is empty for a scalar output.

Inputs may be tuples (JuMP-side, from `size()`) or `AbstractVector{Int}`
(tape-side — typically views into a `Sizes` buffer). The returned shape can
likewise be a tuple or an `AbstractVector{Int}` (including a view): pick
whichever makes the method type-stable. `_infer_sizes` and
`_build_user_op_expr` accept either.

The default implementation constructs dummy arguments with `zeros(sz)`
(or `0.0` for scalars) and calls `op(args...)`. Specialise on `op`'s
`typeof` to avoid the allocation, to support operators that error on zero
inputs, or to compute the output shape symbolically.

The tape uses the same Julia function for shape inference and evaluation.
Broadcasted calls use `infer_sizes(Base.broadcasted, op, shapes...)`.

## Example

For multiplication, `infer_sizes` can be implemented as follows
```julia
function infer_sizes(::typeof(*), lhs, rhs)
    if isempty(lhs)
        return rhs
    end
    if isempty(rhs)
        return lhs
    end
    return (lhs[1:end-1]..., rhs[2:end]...)
end
```
"""
function infer_sizes(op, child_sizes...)
    args = map(child_sizes) do sz
        return isempty(sz) ? 0.0 : zeros(sz...)
    end
    y = op(args...)
    return y isa AbstractArray ? size(y) : ()
end

# ── Built-in tape operators: non-broadcasted ────────────────────────────────
# These methods are written generically over indexable shape containers
# (tuple or `AbstractVector`), so the same definition serves both the
# JuMP-side (tuples from `size()`) and the tape-side (views into `Sizes`).

# Pure scalar reductions
infer_sizes(::typeof(sum), shapes...) = ()
infer_sizes(::typeof(LinearAlgebra.norm), shapes...) = ()
infer_sizes(::typeof(LinearAlgebra.dot), shapes...) = ()

# vect: N scalar children → 1-D vector of length N
function infer_sizes(::typeof(Base.vect), shapes...)
    @assert all(isempty, shapes) "`vect` expects scalar children"
    return (length(shapes),)
end

# +, - : non-broadcasted; all children share the same shape, output = first
infer_sizes(::typeof(+), shape, more...) = shape
infer_sizes(::typeof(-), shape, more...) = shape

function infer_sizes(::typeof(ifelse), cond, lhs, rhs)
    @assert lhs == rhs
    return lhs
end

# hcat: rows from first arg, total cols summed across children
function infer_sizes(::typeof(hcat), shapes...)
    total_cols = sum(s -> length(s) <= 1 ? 1 : s[2], shapes)
    if isempty(shapes[1])
        return (1, total_cols)
    end
    @assert length(shapes[1]) <= 2 "hcat with ndims > 2 is not supported yet"
    return (shapes[1][1], total_cols)
end

# vcat: cols from first arg, total rows summed across children
function infer_sizes(::typeof(vcat), shapes...)
    total_rows = sum(s -> length(s) <= 1 ? 1 : s[1], shapes)
    if isempty(shapes[1])
        return (total_rows, 1)
    end
    @assert length(shapes[1]) <= 2 "vcat with ndims > 2 is not supported yet"
    return (total_rows, shapes[1][2])
end

# *: matmul-like inner-dim reduction; scalar children are ignored. Returns a
# `Vector{Int}` so the accumulator is type-stable across the loop (a tuple
# accumulator would change type each iteration as the length varies).
function infer_sizes(::typeof(*), shapes...)
    out = Int[]
    for s in shapes
        if isempty(s)
            continue
        end
        if isempty(out)
            append!(out, s)
        else
            @assert length(out) > 1
            @assert s[1] == out[end]
            pop!(out)
            for j in 2:length(s)
                push!(out, s[j])
            end
        end
    end
    return out
end

# ^ and / (non-broadcasted): first arg's shape, second must be scalar
function infer_sizes(::typeof(^), base, exp)
    @assert isempty(exp) "`^` expects scalar exponent"
    return base
end
function infer_sizes(::typeof(/), num, den)
    @assert isempty(den) "`/` expects scalar denominator"
    return num
end

# ── Built-in tape operators: broadcasted ────────────────────────────────────
# A broadcasted call lowers to `Base.broadcasted(op, args...)`; we use the
# same shape — dispatching on `(typeof(broadcasted), typeof(op))` instead of
# defining a parallel marker type.

function infer_sizes(::typeof(Base.broadcasted), op, shapes...)
    return Broadcast.broadcast_shape((), map(Tuple, shapes)...)
end

# Broadcasted ^: scalar exponent, base shape preserved
function infer_sizes(::typeof(Base.broadcasted), ::typeof(^), base, exp)
    @assert isempty(exp) "broadcasted `^` expects scalar exponent"
    return base
end

# These tape primitives represent a matrix literal row and sum(x; dims).
# Their positional argument lists differ from ordinary Julia calls.
function _row_op end
function _sum_dims_op end

function infer_sizes(::typeof(_row_op), shapes...)
    @assert all(isempty, shapes) "`row` expects scalar children"
    return (1, length(shapes))
end

# transpose: vector (n,) → row matrix (1, n); matrix (m, n) → (n, m).
function infer_sizes(::typeof(transpose), shape)
    if length(shape) == 1
        return (1, shape[1])
    end
    @assert length(shape) == 2 "`transpose` only supports 1-D and 2-D inputs"
    return (shape[2], shape[1])
end

# Map a built-in operator symbol to its Julia function so `infer_sizes` can
# dispatch on the same function as the first-order evaluator.
function _default_op_function(sym::Symbol)
    if sym === :sum_dims
        return _sum_dims_op
    end
    if sym === :row
        return _row_op
    end
    if sym === :dot || sym === :norm
        return getfield(LinearAlgebra, sym)
    end
    return getfield(Base, sym)
end

# `:sum_dims` is the one tape op whose shape depends on data outside the
# child-shape tuple (the constant dims vector), so it can't fit the generic
# `infer_sizes(op, shapes...)` signature. Handled inline by `_infer_sizes`.
function _sum_dims_shape(
    sizes,
    nodes,
    children_arr,
    children_indices,
    constants,
)
    @assert length(children_indices) == 2 "`sum_dims` expects (array, dims_vector)"
    arr_id = children_arr[first(children_indices)]
    dims_id = children_arr[first(children_indices)+1]
    @assert nodes[dims_id].type == NODE_VALUE_BLOCK "`sum_dims` requires constant dims (NODE_VALUE_BLOCK)"
    dims_vec = constants[nodes[dims_id].index]
    in_ndims = sizes.ndims[arr_id]
    return map(1:in_ndims) do d
        return d in dims_vec ? 1 : _size(sizes, arr_id, d)
    end
end

# Built-in unary shapes are handled separately below.
function _shape_op(node, registry, nargs)
    if node.type != NODE_CALL_UNIVARIATE &&
       node.index in eachindex(DEFAULT_MULTIVARIATE_OPERATORS)
        return _default_op_function(DEFAULT_MULTIVARIATE_OPERATORS[node.index])
    elseif registry === nothing
        return nothing
    end
    op = if node.type == NODE_CALL_UNIVARIATE
        _registered_univariate(registry, node.index)
    else
        _registered_multivariate(registry, node.index)
    end
    # Legacy scalar callbacks always produce a scalar.
    return op isa _ChainRulesOperator ? _operator_function(op, nargs) : nothing
end

function _infer_sizes(
    nodes::Vector{Node},
    adj::SparseArrays.SparseMatrixCSC{Bool,Int},
    block_shapes::Dict{Int,Vector{Int}},
    constants::Vector{Any},
    operators,
)
    sizes = Sizes(
        zeros(Int, length(nodes)),
        zeros(Int, length(nodes)),
        Int[],
        zeros(Int, length(nodes) + 1),
    )
    children_arr = SparseArrays.rowvals(adj)
    for k in length(nodes):-1:1
        node = nodes[k]
        if node.type == NODE_VALUE_BLOCK
            _add_size!(sizes, k, size(constants[node.index]))
            continue
        elseif node.type == NODE_VARIABLE_BLOCK ||
               node.type == NODE_MOI_VARIABLE_BLOCK
            _add_size!(sizes, k, block_shapes[k])
            continue
        end
        children_indices = SparseArrays.nzrange(adj, k)
        N = length(children_indices)
        if node.type == NODE_CALL_UNIVARIATE_BROADCASTED
            @assert N == 1
            _copy_size!(sizes, k, children_arr[first(children_indices)])
            continue
        elseif node.type == NODE_CALL_UNIVARIATE &&
               node.index in eachindex(Nonlinear.DEFAULT_UNIVARIATE_OPERATORS)
            @assert N == 1
            name = Nonlinear.DEFAULT_UNIVARIATE_OPERATORS[node.index]
            if name in (:+, :-)
                _copy_size!(sizes, k, children_arr[first(children_indices)])
            else
                _assert_scalar_children(
                    sizes,
                    children_arr,
                    children_indices,
                    name,
                )
            end
            continue
        elseif !(
            node.type in (
                NODE_CALL_UNIVARIATE,
                NODE_CALL_MULTIVARIATE,
                NODE_CALL_MULTIVARIATE_BROADCASTED,
            )
        )
            continue
        end
        op = _shape_op(node, operators, N)
        if op === nothing
            continue
        end
        if op === _sum_dims_op
            out_sz = _sum_dims_shape(
                sizes,
                nodes,
                children_arr,
                children_indices,
                constants,
            )
        else
            # Pass shape views directly — no Tuple/Vector conversion. The
            # `infer_sizes` methods are generic over indexable containers.
            child_shapes =
                ntuple(i -> _size(sizes, children_arr[children_indices[i]]), N)
            out_sz = if node.type == NODE_CALL_MULTIVARIATE_BROADCASTED
                infer_sizes(Base.broadcasted, op, child_shapes...)
            else
                infer_sizes(op, child_shapes...)
            end
        end
        _add_size!(sizes, k, out_sz)
    end
    for k in eachindex(nodes)
        sizes.storage_offset[k+1] =
            sizes.storage_offset[k] +
            (nodes[k].type == NODE_VALUE_BLOCK ? 0 : _length(sizes, k))
    end
    return sizes
end

struct _SubexpressionStorage{T<:Real,S<:AbstractVector{T}}
    nodes::Vector{Node}
    adj::SparseArrays.SparseMatrixCSC{Bool,Int}
    sizes::Sizes
    const_values::Vector{T}
    forward_storage::S
    partials_storage::S
    reverse_storage::S
    # Shaped operands for array kernels. Constants appear only in primals.
    primals::Vector{Any}
    adjoints::Vector{Any}
    partials_storage_ϵ::Vector{Float64}
    linearity::Linearity
    # ChainRules pullbacks captured during the forward pass, keyed by node
    # index. Lazily populated by `_forward_eval` for nodes whose operator was
    # registered via `register_chainrules_operator`. Read back by
    # `_reverse_eval` to propagate cotangents to the children.
    chainrules_pullbacks::Dict{Int,Any}

    function _SubexpressionStorage(
        nodes::Vector{Node},
        adj::SparseArrays.SparseMatrixCSC{Bool,Int},
        const_values::Vector{T},
        constants::Vector{Any},
        block_shapes::Dict{Int,Vector{Int}},
        partials_storage_ϵ::Vector{Float64},
        linearity::Linearity,
        operators = nothing,
        ::Type{S} = Vector{T},
    ) where {T<:Real,S<:AbstractVector{T}}
        sizes = _infer_sizes(nodes, adj, block_shapes, constants, operators)
        N = _length(sizes)
        # Upload scalar coefficients together when the tape is on a device.
        cpu_buffer = zeros(T, N)
        for k in 1:length(nodes)
            node = nodes[k]
            if node.type == NODE_VALUE
                cpu_buffer[sizes.storage_offset[k]+1] = const_values[node.index]
            end
        end
        forward_storage = convert(S, cpu_buffer)
        reverse_storage = fill!(S(undef, N), zero(T))
        return new{T,S}(
            nodes,
            adj,
            sizes,
            const_values,
            forward_storage,
            fill!(S(undef, N), zero(T)),  # partials_storage,
            reverse_storage,
            _operand_views(forward_storage, sizes, nodes, constants),
            _operand_views(reverse_storage, sizes, nodes, nothing),
            partials_storage_ϵ,
            linearity,
            Dict{Int,Any}(),
        )
    end
end

_adapt_constant(storage, c) = c
_adapt_constant(::Vector{T}, c::Array{T}) where {T} = c
function _adapt_constant(storage::AbstractVector{T}, c::Array) where {T}
    return copyto!(similar(storage, T, size(c)), c)
end
