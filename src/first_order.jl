# Copyright (c) 2017: Miles Lubin and contributors
# Copyright (c) 2017: Google Inc.
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

# A forward rule writes the primal value and any local partials needed by
# its reverse rule. Unary calls pass the child node ID. Multivariate calls
# pass a view of the child IDs in argument order.

# Specialize on the forwarded function so Julia can infer the derivative tuple.
function _forward!(op::F, f, k, child::Int) where {F}
    x = @s f.forward_storage[child]
    y, dy, _ = value_deriv_and_second(op, x)
    @s f.forward_storage[k] = y
    @s f.partials_storage[child] = dy
    return
end

function _forward!(op::Union{typeof(+),typeof(-)}, f, k, child::Int)
    for j in _eachindex(f.sizes, k)
        x = @j f.forward_storage[child]
        @j f.forward_storage[k] = op(x)
        @j f.partials_storage[child] = op(one(x))
    end
    return
end

function _forward!(
    ::typeof(Base.broadcasted),
    op::F,
    f,
    k,
    child::Int,
) where {F}
    for j in _eachindex(f.sizes, k)
        x = @j f.forward_storage[child]
        y, dy, _ = value_deriv_and_second(op, x)
        @j f.forward_storage[k] = y
        @j f.partials_storage[child] = dy
    end
    return
end

function _forward!(
    ::typeof(Base.broadcasted),
    op::Union{
        typeof(tanh),
        typeof(sin),
        typeof(cos),
        typeof(exp),
        typeof(sqrt),
        typeof(log),
    },
    f,
    k,
    child::Int,
)
    out = _view_linear(f.forward_storage, f.sizes, k)
    if _is_object(f, child)
        out .= op.(vec(f.primals[child]))
        return
    end
    inp = _view_linear(f.forward_storage, f.sizes, child)
    partials = _view_linear(f.partials_storage, f.sizes, child)
    out .= op.(inp)
    if op === tanh
        partials .= one(eltype(out)) .- out .* out
    elseif op === sin
        partials .= cos.(inp)
    elseif op === cos
        partials .= .-sin.(inp)
    elseif op === exp
        partials .= out
    elseif op === sqrt
        partials .= inv.(2 .* out)
    else
        partials .= inv.(inp)
    end
    return
end

# Scalar and elementwise operators store the diagonal of each local
# Jacobian in partials_storage. A zero adjoint masks a nonfinite partial.
function _reverse_diagonal!(f, k, children)
    if f.reverse_storage isa Vector && f.sizes.ndims[k] == 0
        rev_parent = @s f.reverse_storage[k]
        for child in children
            if _is_object(f, child)
                continue
            end
            @assert f.sizes.ndims[child] == 0
            partial = @s f.partials_storage[child]
            @s f.reverse_storage[child] = ifelse(
                rev_parent == 0 && !isfinite(partial),
                rev_parent,
                rev_parent * partial,
            )
        end
        return
    end
    rev_parent = _view_linear(f.reverse_storage, f.sizes, k)
    for child in children
        if _is_object(f, child)
            continue
        end
        @assert _size(f.sizes, k) == _size(f.sizes, child)
        rev_child = _view_linear(f.reverse_storage, f.sizes, child)
        partial = _view_linear(f.partials_storage, f.sizes, child)
        rev_child .= ifelse.(
            (rev_parent .== 0) .& .!isfinite.(partial),
            rev_parent,
            rev_parent .* partial,
        )
    end
    return
end

function _reverse!(op, f, k, children::AbstractVector)
    return _reverse_diagonal!(f, k, children)
end

function _reverse!(op, f, k, child::Int)
    return _reverse_diagonal!(f, k, (child,))
end

function _reverse!(::typeof(Base.broadcasted), op, f, k, child::Int)
    return _reverse!(op, f, k, child)
end

function _forward!(::typeof(+), f, k, children::AbstractVector)
    T = eltype(f.forward_storage)
    for j in _eachindex(f.sizes, k)
        tmp_sum = zero(T)
        for ix in children
            @j f.partials_storage[ix] = one(T)
            tmp_sum += @j f.forward_storage[ix]
        end
        @j f.forward_storage[k] = tmp_sum
    end
    return
end

function _forward!(::typeof(-), f, k, children::AbstractVector)
    T = eltype(f.forward_storage)
    @assert length(children) == 2
    ix1, ix2 = children
    for j in _eachindex(f.sizes, k)
        tmp_sub = @j f.forward_storage[ix1]
        tmp_sub -= @j f.forward_storage[ix2]
        @j f.partials_storage[ix1] = one(T)
        @j f.partials_storage[ix2] = -one(T)
        @j f.forward_storage[k] = tmp_sub
    end
    return
end

# Function barriers specialize the kernels on the concrete operands.
function _mul!(out, a, b)
    LinearAlgebra.mul!(out, a, b)
    return
end

function _broadcast!(op::F, out, a, b) where {F}
    broadcast!(op, out, a, b)
    return
end

function _sum!(out, a)
    sum!(out, a)
    return
end

function _sum!(op::F, out, a) where {F}
    sum!(op, out, a)
    return
end

function _forward!(::typeof(*), f, k, children::AbstractVector)
    T = eltype(f.forward_storage)
    if f.sizes.ndims[k] != 0
        @assert length(children) == 2
        ix1, ix2 = children
        _mul!(f.primals[k], f.primals[ix1], f.primals[ix2])
    elseif length(children) == 2
        lhs, rhs = children
        a, b = (@s f.forward_storage[lhs]), (@s f.forward_storage[rhs])
        @s f.forward_storage[k] = a * b
        @s f.partials_storage[lhs] = b
        @s f.partials_storage[rhs] = a
    else
        tmp_prod = one(T)
        for ix in children
            tmp_prod *= @s f.forward_storage[ix]
        end
        if tmp_prod == zero(T) || length(children) <= 1
            for ix in children
                prod_others = one(T)
                for other in children
                    if other != ix
                        prod_others *= @s f.forward_storage[other]
                    end
                end
                @s f.partials_storage[ix] = prod_others
            end
        else
            # Compute all-minus-one partial derivatives by dividing from
            # the total product.
            for ix in children
                @s f.partials_storage[ix] =
                    tmp_prod / (@s f.forward_storage[ix])
            end
        end
        @s f.forward_storage[k] = tmp_prod
    end
    return
end

function _reverse!(::typeof(*), f, k, children::AbstractVector)
    if f.sizes.ndims[k] == 0
        return _reverse_diagonal!(f, k, children)
    end
    ix1, ix2 = children
    if !_is_object(f, ix1)
        _matmul_reverse!(true, f.primals[ix2], f.adjoints[ix1], f.adjoints[k])
    end
    if !_is_object(f, ix2)
        _matmul_reverse!(false, f.primals[ix1], f.adjoints[ix2], f.adjoints[k])
    end
    return
end

function _matmul_reverse!(lhs::Bool, v, rev_v, rev_parent)
    if lhs
        LinearAlgebra.mul!(rev_v, rev_parent, transpose(v))
    else
        LinearAlgebra.mul!(rev_v, transpose(v), rev_parent)
    end
    return
end

function _forward!(::typeof(^), f, k, children::AbstractVector)
    @assert length(children) == 2
    ix1, ix2 = children
    base = @s f.forward_storage[ix1]
    exponent = @s f.forward_storage[ix2]
    if exponent == 2
        @s f.forward_storage[k] = base * base
        @s f.partials_storage[ix1] = 2 * base
    elseif exponent == 1
        @s f.forward_storage[k] = base
        @s f.partials_storage[ix1] = 1.0
    else
        @s f.forward_storage[k] = pow(base, exponent)
        @s f.partials_storage[ix1] = exponent * pow(base, exponent - 1)
    end
    @s f.partials_storage[ix2] = (@s f.forward_storage[k]) * log(base)
    return
end

function _forward!(::typeof(/), f, k, children::AbstractVector)
    @assert length(children) == 2
    ix1, ix2 = children
    numerator = @s f.forward_storage[ix1]
    denominator = @s f.forward_storage[ix2]
    recip_denominator = 1 / denominator
    @s f.partials_storage[ix1] = recip_denominator
    @s f.partials_storage[ix2] =
        -numerator * recip_denominator * recip_denominator
    @s f.forward_storage[k] = numerator * recip_denominator
    return
end

function _forward!(::typeof(ifelse), f, k, children::AbstractVector)
    @assert length(children) == 3
    cond, lhs, rhs = children
    test = (@s f.forward_storage[cond]) == 1
    @s f.partials_storage[lhs] = test
    @s f.partials_storage[rhs] = !test
    x = @s f.forward_storage[lhs]
    y = @s f.forward_storage[rhs]
    @s f.forward_storage[k] = ifelse(test, x, y)
    return
end

function _forward!(::typeof(atan), f, k, children::AbstractVector)
    @assert length(children) == 2
    lhs, rhs = children
    y = @s f.forward_storage[lhs]
    x = @s f.forward_storage[rhs]
    base = y^2 + x^2
    @s f.forward_storage[k] = atan(y, x)
    @s f.partials_storage[lhs] = x / base
    @s f.partials_storage[rhs] = -y / base
    return
end

function _forward!(
    op::Union{typeof(min),typeof(max)},
    f,
    k,
    children::AbstractVector,
)
    # At a tie, the first extremum gets the derivative.
    findextreme = op === min ? findmin : findmax
    value, index = findextreme(children) do child
        return @s f.forward_storage[child]
    end
    @s f.forward_storage[k] = value
    child = children[index]
    @s f.partials_storage[child] = one(value)
    return
end

function _forward!(
    ::Union{typeof(Base.vect),typeof(_row_op)},
    f,
    k,
    children::AbstractVector,
    storage = f.forward_storage,
)
    T = eltype(storage)
    for j in _eachindex(f.sizes, k)
        ix = children[j]
        @s f.partials_storage[ix] = one(T)
        val = @s storage[ix]
        @j storage[k] = val
    end
    return
end

function _reverse!(
    ::Union{typeof(Base.vect),typeof(_row_op)},
    f,
    k,
    children::AbstractVector,
)
    for j in _eachindex(f.sizes, k)
        ix = children[j]
        rev_parent_j = @j f.reverse_storage[k]
        @s f.reverse_storage[ix] = rev_parent_j
    end
    return
end

function _forward!(::typeof(LinearAlgebra.dot), f, k, children::AbstractVector)
    T = eltype(f.forward_storage)
    ix1, ix2 = children
    tmp_dot = zero(T)
    for j in _eachindex(f.sizes, ix1)
        v1 = @j f.forward_storage[ix1]
        v2 = @j f.forward_storage[ix2]
        @j f.partials_storage[ix1] = v2
        @j f.partials_storage[ix2] = v1
        tmp_dot += v1 * v2
    end
    @s f.forward_storage[k] = tmp_dot
    return
end

function _forward!(
    ::typeof(hcat),
    f,
    k,
    children::AbstractVector,
    storage = f.forward_storage,
)
    T = eltype(storage)
    ix1, ix2 = children
    nb_cols1 = f.sizes.ndims[ix1] <= 1 ? 1 : _size(f.sizes, ix1, 2)
    col_size = f.sizes.ndims[ix1] == 0 ? 1 : _size(f.sizes, k, 1)
    for j in _eachindex(f.sizes, ix1)
        @j f.partials_storage[ix1] = one(T)
        val = @j storage[ix1]
        @j storage[k] = val
    end
    for j in _eachindex(f.sizes, ix2)
        @j f.partials_storage[ix2] = one(T)
        val = @j storage[ix2]
        _setindex!(storage, val, f, k, j + nb_cols1 * col_size)
    end
    return
end

function _reverse!(::typeof(hcat), f, k, children::AbstractVector)
    ix1, ix2 = children
    nb_cols1 = f.sizes.ndims[ix1] <= 1 ? 1 : _size(f.sizes, ix1, 2)
    col_size = f.sizes.ndims[ix1] == 0 ? 1 : _size(f.sizes, k, 1)
    for j in _eachindex(f.sizes, ix1)
        val = @j f.reverse_storage[k]
        @j f.reverse_storage[ix1] = val
    end
    for j in _eachindex(f.sizes, ix2)
        pos = j + nb_cols1 * col_size
        @j f.reverse_storage[ix2] = _getindex(f.reverse_storage, f, k, pos)
    end
    return
end

function _forward!(
    ::typeof(vcat),
    f,
    k,
    children::AbstractVector,
    storage = f.forward_storage,
)
    T = eltype(storage)
    ix1, ix2 = children
    nb_rows1 = f.sizes.ndims[ix1] <= 1 ? 1 : _size(f.sizes, ix1, 1)
    nb_rows2 = f.sizes.ndims[ix2] <= 1 ? 1 : _size(f.sizes, ix2, 1)
    nb_rows = nb_rows1 + nb_rows2
    for j in _eachindex(f.sizes, ix1)
        @j f.partials_storage[ix1] = one(T)
        val = @j storage[ix1]
        _setindex!(
            storage,
            val,
            f,
            k,
            div(j-1, nb_rows1) * nb_rows + 1 + (j-1) % nb_rows1,
        )
    end
    for j in _eachindex(f.sizes, ix2)
        @j f.partials_storage[ix2] = one(T)
        val = @j storage[ix2]
        _setindex!(
            storage,
            val,
            f,
            k,
            div(j-1, nb_rows1) * nb_rows + 1 + (j-1) % nb_rows1 + nb_rows1,
        )
    end
    return
end

function _reverse!(::typeof(vcat), f, k, children::AbstractVector)
    ix1, ix2 = children
    nb_rows1 = f.sizes.ndims[ix1] <= 1 ? 1 : _size(f.sizes, ix1, 1)
    nb_rows2 = f.sizes.ndims[ix2] <= 1 ? 1 : _size(f.sizes, ix2, 1)
    nb_rows = nb_rows1 + nb_rows2
    for j in _eachindex(f.sizes, ix1)
        pos = div(j-1, nb_rows1) * nb_rows + 1 + (j-1) % nb_rows1
        @j f.reverse_storage[ix1] = _getindex(f.reverse_storage, f, k, pos)
    end
    for j in _eachindex(f.sizes, ix2)
        pos = div(j-1, nb_rows1) * nb_rows + 1 + (j-1) % nb_rows1 + nb_rows1
        @j f.reverse_storage[ix2] = _getindex(f.reverse_storage, f, k, pos)
    end
    return
end

function _forward!(::typeof(LinearAlgebra.norm), f, k, children::AbstractVector)
    T = eltype(f.forward_storage)
    ix = first(children)
    tmp_norm_squared = zero(T)
    for j in _eachindex(f.sizes, ix)
        v = @j f.forward_storage[ix]
        tmp_norm_squared += v * v
    end
    @s f.forward_storage[k] = sqrt(tmp_norm_squared)
    for j in _eachindex(f.sizes, ix)
        v = @j f.forward_storage[ix]
        if tmp_norm_squared == 0
            @j f.partials_storage[ix] = zero(T)
        else
            @j f.partials_storage[ix] = v / @s f.forward_storage[k]
        end
    end
    return
end

function _reverse!(
    ::Union{typeof(LinearAlgebra.norm),typeof(LinearAlgebra.dot)},
    f,
    k,
    children::AbstractVector,
)
    rev_parent = @s f.reverse_storage[k]
    for child in children
        for j in _eachindex(f.sizes, child)
            partial = @j f.partials_storage[child]
            @j f.reverse_storage[child] = ifelse(
                rev_parent == 0 && !isfinite(partial),
                rev_parent,
                rev_parent * partial,
            )
        end
    end
    return
end

function _forward!(
    ::typeof(sum),
    f,
    k,
    children::AbstractVector,
    storage = f.forward_storage,
)
    T = eltype(storage)
    ix = only(children)
    if _is_object(f, ix)
        @s storage[k] =
            storage === f.forward_storage ? sum(f.primals[ix]) : zero(T)
        return
    end
    inp = _view_linear(storage, f.sizes, ix)
    fill!(_view_linear(f.partials_storage, f.sizes, ix), one(T))
    @s storage[k] = sum(inp)
    return
end

function _reverse!(::typeof(sum), f, k, children::AbstractVector)
    ix = only(children)
    if _is_object(f, ix)
        return
    end
    # Broadcasting a zero-dimensional view avoids a GPU scalar read.
    _view_linear(f.reverse_storage, f.sizes, ix) .=
        _view_scalar(f.reverse_storage, f.sizes, k)
    return
end

function _copy_transpose!(dest, src)
    LinearAlgebra.transpose!(dest, src)
    return
end

function _forward!(
    ::typeof(transpose),
    f,
    k,
    children::AbstractVector,
    storage = f.forward_storage,
)
    ix = only(children)
    if storage === f.forward_storage
        _copy_transpose!(f.primals[k], f.primals[ix])
    elseif !_is_object(f, ix)
        _copy_transpose!(f.adjoints[k], f.adjoints[ix])
    end
    return
end

function _reverse!(::typeof(transpose), f, k, children::AbstractVector)
    ix = only(children)
    if !_is_object(f, ix)
        _copy_transpose!(f.adjoints[ix], f.adjoints[k])
    end
    return
end

function _forward!(
    ::typeof(_sum_dims_op),
    f,
    k,
    children::AbstractVector,
    storage = f.forward_storage,
)
    @assert length(children) == 2 "`sum_dims` expects (array, dims_vector)"
    arr_ix, dims_ix = children
    @assert _is_object(f, dims_ix)
    if storage === f.forward_storage || !_is_object(f, arr_ix)
        views = storage === f.forward_storage ? f.primals : f.adjoints
        _sum!(views[k], views[arr_ix])
    end
    return
end

function _reverse!(::typeof(_sum_dims_op), f, k, children::AbstractVector)
    @assert length(children) == 2 "`sum_dims` expects (array, dims_vector)"
    arr_ix, dims_ix = children
    @assert _is_object(f, dims_ix)
    if !_is_object(f, arr_ix)
        _reverse_sum_dims!(f.adjoints[arr_ix], f.adjoints[k])
    end
    return
end

# Reverse for `:sum_dims`. `y = sum(x; dims=d)` collapses one axis, so
# ∂y[i…]/∂x[j…] is 1 iff `j` matches `i` on every non-reduced axis (any
# `j` along the reduced axis maps to the same `y` slot). Broadcasting the
# (m,1) or (1,n) parent adjoint across the full child shape produces
# exactly that pattern.
function _reverse_sum_dims!(rev_arr, rev_parent)
    rev_arr .= rev_parent
    return
end

function _forward!(
    ::typeof(Base.broadcasted),
    op::Union{typeof(+),typeof(-),typeof(*),typeof(/)},
    f,
    k,
    children::AbstractVector,
)
    @assert length(children) == 2
    lhs, rhs = children
    _broadcast!(op, f.primals[k], f.primals[lhs], f.primals[rhs])
    return
end

function _forward!(
    ::typeof(Base.broadcasted),
    ::typeof(^),
    f,
    k,
    children::AbstractVector,
)
    @assert length(children) == 2
    ix1, ix2 = children
    @assert f.sizes.ndims[ix2] == 0 "Broadcasted ^ requires scalar exponent"
    # Reading the constant exponent here avoids a GPU-to-CPU copy.
    @assert f.nodes[ix2].type == NODE_VALUE
    exponent = f.const_values[f.nodes[ix2].index]
    out = _view_linear(f.forward_storage, f.sizes, k)
    if _is_object(f, ix1)
        out .= pow.(vec(f.primals[ix1]), exponent)
        return
    end
    inp = _view_linear(f.forward_storage, f.sizes, ix1)
    if exponent == 2
        out .= inp .* inp
    elseif exponent == 1
        out .= inp
    else
        out .= pow.(inp, exponent)
        partials = _view_linear(f.partials_storage, f.sizes, ix1)
        partials .= exponent .* pow.(inp, exponent - 1)
    end
    return
end

function _forward!(
    ::typeof(Base.broadcasted),
    op,
    f,
    k,
    children::AbstractVector,
)
    return throw(MOI.UnsupportedNonlinearOperator(Symbol(".", nameof(op))))
end

function _reverse!(
    ::typeof(Base.broadcasted),
    op::Union{typeof(+),typeof(-)},
    f,
    k,
    children::AbstractVector,
)
    @assert length(children) == 2
    lhs, rhs = children
    if !_is_object(f, lhs)
        _sum!(f.adjoints[lhs], f.adjoints[k])
    end
    if !_is_object(f, rhs)
        _sum!(op, f.adjoints[rhs], f.adjoints[k])
    end
    return
end

function _reverse!(
    ::typeof(Base.broadcasted),
    op::Union{typeof(*),typeof(/)},
    f,
    k,
    children::AbstractVector,
)
    @assert length(children) == 2
    lhs, rhs = children
    _reverse_broadcasted!(
        op,
        f.adjoints[k],
        f.adjoints[lhs],
        f.adjoints[rhs],
        f.primals[lhs],
        f.primals[rhs],
    )
    return
end

# Sum over broadcast axes into the active operand's adjoint.
function _reduce_adjoint!(dest, op::F, args...) where {F}
    if dest !== nothing
        fill!(dest, zero(eltype(dest)))
        bc = Broadcast.instantiate(Broadcast.broadcasted(op, args...))
        Base.mapreducedim!(identity, Base.add_sum, dest, bc)
    end
    return
end

function _reverse_broadcasted!(::typeof(*), dout, dlhs, drhs, lhs, rhs)
    _reduce_adjoint!(dlhs, *, dout, rhs)
    _reduce_adjoint!(drhs, *, lhs, dout)
    return
end

function _reverse_broadcasted!(::typeof(/), dout, dlhs, drhs, lhs, rhs)
    _reduce_adjoint!(dlhs, /, dout, rhs)
    _reduce_adjoint!(drhs, (d, l, r) -> -d * l / (r * r), dout, lhs, rhs)
    return
end

function _reverse!(
    ::typeof(Base.broadcasted),
    ::typeof(^),
    f,
    k,
    children::AbstractVector,
)
    lhs, rhs = children
    if _is_object(f, lhs)
        return
    end
    parent = _view_linear(f.reverse_storage, f.sizes, k)
    child = _view_linear(f.reverse_storage, f.sizes, lhs)
    return _apply_power_derivative!(child, parent, f, lhs, rhs)
end

# The elementwise power has the same diagonal Jacobian in both directions.
function _apply_power_derivative!(out, seed, f, lhs, rhs)
    exponent = f.const_values[f.nodes[rhs].index]
    if exponent == 2
        child = _view_linear(f.forward_storage, f.sizes, lhs)
        out .= 2 .* child .* seed
    elseif exponent == 1
        out .= seed
    else
        partial = _view_linear(f.partials_storage, f.sizes, lhs)
        out .=
            ifelse.((seed .== 0) .& .!isfinite.(partial), seed, seed .* partial)
    end
    return
end

# Logic and comparison children have zero partials (cleared by _forward_eval).
function _forward!(
    op::Union{typeof(&),typeof(|)},
    f,
    k,
    children::AbstractVector,
)
    lhs, rhs = children
    x = (@s f.forward_storage[lhs]) == 1
    y = (@s f.forward_storage[rhs]) == 1
    @s f.forward_storage[k] = op(x, y)
    return
end

function _forward!(
    op::Union{typeof(<=),typeof(==),typeof(>=),typeof(<),typeof(>)},
    f,
    k,
    children::AbstractVector,
)
    result = true
    lhs = first(children)
    for i in 2:length(children)
        rhs = children[i]
        x = @s f.forward_storage[lhs]
        y = @s f.forward_storage[rhs]
        result &= op(x, y)
        lhs = rhs
    end
    @s f.forward_storage[k] = result
    return
end
