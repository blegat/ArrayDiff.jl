# Push a single direction through the tape alongside the primal values.
# reverse_storage holds the node tangents during this sweep.
function _forward_jvp!(op::F, f, k, children) where {F}
    _forward!(op, f, k, children)
    return _pushforward!(op, f, k, children)
end

function _forward_jvp!(
    ::typeof(Base.broadcasted),
    op::F,
    f,
    k,
    children,
) where {F}
    _forward!(Base.broadcasted, op, f, k, children)
    return _pushforward!(Base.broadcasted, op, f, k, children)
end

# Ignore singular partials in inactive directions and inactive branches.
function _directional_term(partial, dx)
    return iszero(dx) || iszero(partial) ? zero(dx) : partial * dx
end

function _pushforward_diagonal!(f, k, children)
    out = _view_linear(f.reverse_storage, f.sizes, k)
    for child in children
        partial = _view_linear(f.partials_storage, f.sizes, child)
        dx = _view_linear(f.reverse_storage, f.sizes, child)
        out .+= _directional_term.(partial, dx)
    end
    return
end

_pushforward!(op, f, k, children) = _pushforward_diagonal!(f, k, children)
function _pushforward!(::typeof(Base.broadcasted), op, f, k, child::Int)
    return _pushforward_diagonal!(f, k, (child,))
end

function _pushforward!(
    op::Union{
        typeof(Base.vect),
        typeof(_row_op),
        typeof(hcat),
        typeof(vcat),
        typeof(sum),
        typeof(_sum_dims_op),
    },
    f,
    k,
    children,
)
    # These are linear maps, so the same kernel acts on the tangents.
    return _forward!(op, f, k, children, f.reverse_storage)
end

function _pushforward!(
    ::Union{typeof(LinearAlgebra.dot),typeof(LinearAlgebra.norm)},
    f,
    k,
    children,
)
    dy = zero(eltype(f.reverse_storage))
    for child in children
        partial = _view_linear(f.partials_storage, f.sizes, child)
        dx = _view_linear(f.reverse_storage, f.sizes, child)
        dy += mapreduce(_directional_term, +, partial, dx; init = zero(dy))
    end
    @s f.reverse_storage[k] = dy
    return
end

function _pushforward!(::typeof(*), f, k, children)
    if f.sizes.ndims[k] == 0
        return _pushforward_diagonal!(f, k, children)
    end
    lhs, rhs = children
    return _reshape_call(
        f.reverse_storage,
        f.sizes,
        (k, lhs, rhs),
        _matmul_pushforward!,
        (f, lhs, rhs),
    )
end

function _matmul_pushforward!(f, lhs, rhs, out, da, db)
    if f.nodes[lhs].type != NODE_VALUE_BLOCK
        b = reshape(_view_linear(f.forward_storage, f.sizes, rhs), size(db))
        LinearAlgebra.mul!(out, da, b)
    end
    if f.nodes[rhs].type != NODE_VALUE_BLOCK
        a = reshape(_view_linear(f.forward_storage, f.sizes, lhs), size(da))
        LinearAlgebra.mul!(out, a, db, true, true)
    end
    return
end

function _pushforward!(
    ::typeof(Base.broadcasted),
    op::Union{typeof(+),typeof(-)},
    f,
    k,
    children,
)
    return _forward!(Base.broadcasted, op, f, k, children, f.reverse_storage)
end

function _pushforward!(
    ::typeof(Base.broadcasted),
    op::Union{typeof(*),typeof(/)},
    f,
    k,
    children,
)
    lhs, rhs = children
    return _reshape_call(
        f.reverse_storage,
        f.sizes,
        (k, lhs, rhs),
        _broadcast_pushforward!,
        (op, f, lhs, rhs),
    )
end

function _broadcast_pushforward!(op::F, f, lhs, rhs, out, da, db) where {F}
    a = reshape(_view_linear(f.forward_storage, f.sizes, lhs), size(da))
    b = reshape(_view_linear(f.forward_storage, f.sizes, rhs), size(db))
    if op === (*)
        @. out = _directional_term(b, da) + _directional_term(a, db)
    else
        @. out =
            _directional_term(inv(b), da) + _directional_term(-(a / b) / b, db)
    end
    return
end

function _pushforward!(::typeof(Base.broadcasted), ::typeof(^), f, k, children)
    lhs, rhs = children
    out = _view_linear(f.reverse_storage, f.sizes, k)
    dx = _view_linear(f.reverse_storage, f.sizes, lhs)
    return _apply_power_derivative!(out, dx, f, lhs, rhs)
end

function _forward_jvp!(
    op::Union{_UnivariateOperator,Nonlinear._MultivariateOperator},
    f,
    d,
    k,
    children,
    dotted,
)
    _forward!(op, f, d, k, children, dotted)
    return _pushforward_diagonal!(f, k, children)
end

function _forward_jvp!(op::_ChainRulesOperator, tape, d, k, children, dotted)
    out = _node_view(tape.forward_storage, tape.sizes, k)
    dout = _node_view(tape.reverse_storage, tape.sizes, k)
    args = _rule_arguments(tape.forward_storage, tape.sizes, children)
    tangents = _rule_arguments(tape.reverse_storage, tape.sizes, children)
    if dotted && ndims(out) > 0
        # Broadcast each input and its tangent together over the output axes.
        paired = map((x, dx) -> Base.broadcasted(tuple, x, dx), args, tangents)
        rules = broadcast(paired...) do pairs...
            return _registered_frule(
                op.f,
                map(first, pairs),
                map(last, pairs),
                true,
            )
        end
        out .= first.(rules)
        dout .= last.(rules)
    else
        y, dy = _registered_frule(op.f, args, tangents, dotted)
        _write_primal!(out, op.f, y)
        dout .= dy
    end
    return
end

function _registered_frule(f, args, tangents, dotted)
    rule = ChainRulesCore.frule(
        (ChainRulesCore.NoTangent(), tangents...),
        f,
        args...,
    )
    if rule !== nothing
        y, dy = rule
        return y, _tangent_value(dy, eltype(y))
    end
    # Preserve rrule-only registrations by transposing the local pullback.
    y, back =
        dotted ? _scalar_rrule(f, args...) :
        _require_rrule(f, args, ChainRulesCore.rrule(f, args...))
    if y isa Real
        return y, _contract_pullback(back, one(y), tangents)
    end
    dy = similar(y)
    seed = fill!(similar(y), zero(eltype(y)))
    for i in eachindex(IndexLinear(), y)
        view(seed, i:i) .= one(eltype(y))
        view(dy, i:i) .= _contract_pullback(back, seed, tangents)
        view(seed, i:i) .= zero(eltype(y))
    end
    return y, dy
end

function _contract_pullback(back, seed, tangents)
    cots = Base.tail(back(seed))
    dy = zero(eltype(seed))
    for (i, dx) in enumerate(tangents)
        value = ChainRulesCore.unthunk(cots[i])
        if value isa ChainRulesCore.AbstractZero
            continue
        elseif dx isa Real
            dy += _directional_term(value, dx)
        else
            dy += mapreduce(_directional_term, +, value, dx; init = zero(dy))
        end
    end
    return dy
end
