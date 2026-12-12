# Copyright (c) 2017: Miles Lubin and contributors
# Copyright (c) 2017: Google Inc.
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

"""
    _reverse_mode(d::NLPEvaluator, x)

Run reverse-mode automatic differentiation on `d` given the primal solution `x`.

This function updates many of the data-structures inside `d` in-place.

At a high level, reverse-mode AD has two phases:

In Phase I, we evaluate the problem in `d` at the primal solution `x`, and
stores the primal solution of each expression in the tree and the first-order
partial derivative information for each node with respect to its arguments.

Because the nodes in our data structure are topologically sorted, we can make a
single pass through the tree by iterating backwards through the vector of stored
nodes.

In Phase II, we propagate the partial derivative information back down the tree
to find the derivative of each function with respect to the input.

Because the nodes in our data structure are topologically sorted, we can make a
single pass through the tree by iterating forwards through the vector of stored
nodes.
"""
function _reverse_mode(d::NLPEvaluator, x)
    # Because the operators are checked with `Int` and not `Symbol`
    # if we get a model that didn't add our new operators but had user-defined
    # operators, we will think that these are one of our new operators
    @assert :vect in d.data.operators.multivariate_operators
    if d.reverse_cache_valid && d.last_x == x
        # Fail fast if the primal solution has not changed since last call.
        return
    end
    d.reverse_cache_valid = false
    # Phase I
    _forward_subexpressions!(d, d.subexpression_order, x)
    if d.objective !== nothing
        _forward_eval(something(d.objective).expr, d, x)
    end
    for con in d.constraints
        _forward_eval(con.expr, d, x)
    end
    # Phase II
    for k in d.subexpression_order
        _reverse_eval(d.subexpressions[k])
    end
    if d.objective !== nothing
        _reverse_eval(something(d.objective).expr)
    end
    for (i, con) in enumerate(d.constraints)
        # Vector constraints have no seed, `J' * w` seeds them with `w`.
        if !d.is_vector_constraint[i]
            _reverse_eval(con.expr)
        end
    end
    # If a JuMP model uses the legacy nonlinear interface, then JuMP constructs
    # a NLPEvaluator at the start of a call to `JuMP.optimize!` and it passes in
    # the list of variables in the JuMP model to `.ordered_variables`.
    #
    # During `MOI.initialize`, the length of `.last_x` matches the number
    # of variables in the JuMP model.
    #
    # However, if the model includes a bridge that adds new decision variables
    # then the total number of variables in the optimizer (in `x`) will be
    # larger than the cache in `last_x`.
    #
    # It is safe to resize `last_x` because only the variables in
    # `ordered_variables` can appear in the NLPBlock.
    #
    # I don't think we need any other fixes because callers to things like
    # `eval_objective` can pass in a longer input `x` vector without fear
    # because the excess elements won't be used.
    if length(d.last_x) < length(x)
        resize!(d.last_x, length(x))
    end
    copyto!(d.last_x, x)
    d.reverse_cache_valid = true
    return
end

function _forward_subexpressions!(d, order, x, direction = nothing)
    for k in order
        f = d.subexpressions[k]
        _forward_eval(f, d, x, direction)
        d.subexpression_forward_values[k] = f.forward_storage[1]
    end
    return
end

"""
    _forward_eval(
        f::_SubexpressionStorage,
        d::NLPEvaluator,
        x::AbstractVector{T},
    ) where {T}

Forward-mode evaluation of an expression tree given in `f`.

 * This function assumes that the values of all sub-expressions have already
   been computed and are stored in `d.subexpression_forward_values`.
 * `f.partials_storage[k]` is the partial derivative of `nodes[k].parent` with
   respect to the value of node `k`. It's efficient to compute this at the same
   time as the value of the parent because we use it in reverse mode and in dual
   forward mode. Note that `partials_storage`` makes a subtle assumption that we
   have a tree instead of a general DAG. If we have a DAG, then need to
   associate storage with each edge of the DAG.
"""
function _forward_eval(
    f::_SubexpressionStorage,
    d::NLPEvaluator,
    x::AbstractVector{T},
    direction = nothing,
) where {T}
    @assert length(f.forward_storage) >= _length(f.sizes)
    @assert length(f.partials_storage) >= _length(f.sizes)
    operators = d.data.operators
    # f.nodes is already in order such that parents always appear before
    # children, so a backwards pass through f.nodes is a forward pass through
    # the tree.
    children_arr = SparseArrays.rowvals(f.adj)
    fill!(f.partials_storage, zero(T))
    # A JVP can reuse the adjoint buffer for tangents throughout this sweep.
    apply! = direction === nothing ? _forward! : _forward_jvp!
    if direction !== nothing
        fill!(f.reverse_storage, zero(T))
    end
    for k in length(f.nodes):-1:1
        node = f.nodes[k]
        children = @inbounds view(children_arr, SparseArrays.nzrange(f.adj, k))
        # Storage index if scalar
        j = last(_storage_range(f.sizes, k))
        if node.type == NODE_VARIABLE
            f.forward_storage[j] = x[node.index]
            if direction !== nothing
                f.reverse_storage[j] = direction[node.index]
            end
            # This should never happen, because we will have replaced these by now.
            # elseif node.type == Nonlinear.NODE_MOI_VARIABLE
            #     f.forward_storage[k] = x[node.index]
        elseif node.type == NODE_VALUE
            # Pre-loaded into `forward_storage` at construction.
        elseif node.type == NODE_VARIABLE_BLOCK
            # Contiguous-to-contiguous copy from `x` into the tape: on CPU a
            # `copyto!`, on GPU a single `cudaMemcpy`. This is the fast path
            # for matrix variables from `GenOpt.ContiguousArrayOfVariables{2}`.
            tape_range = _storage_range(f.sizes, k)
            len = length(tape_range)
            input_range = node.index:(node.index+len-1)
            copyto!(view(f.forward_storage, tape_range), view(x, input_range))
            if direction !== nothing
                copyto!(
                    view(f.reverse_storage, tape_range),
                    view(direction, input_range),
                )
            end
        elseif node.type == NODE_VALUE_BLOCK
            # Read directly from the constant pool.
        elseif node.type == NODE_SUBEXPRESSION
            f.forward_storage[j] = d.subexpression_forward_values[node.index]
            if direction !== nothing
                f.reverse_storage[j] =
                    d.subexpressions[node.index].reverse_storage[1]
            end
        elseif node.type == NODE_PARAMETER
            f.forward_storage[j] = d.data.parameters[node.index]
        elseif node.type == NODE_CALL_MULTIVARIATE
            if node.index <= operators.multivariate_user_operator_start
                _dispatch_multivariate(node.index) do op
                    return apply!(op, f, k, children)
                end
            else
                op = _registered_multivariate(operators, node.index)
                apply!(op, f, d, k, children, false)
            end
        elseif node.type == NODE_CALL_MULTIVARIATE_BROADCASTED
            if node.index <= operators.multivariate_user_operator_start
                _dispatch_multivariate(node.index) do op
                    return apply!(Base.broadcasted, op, f, k, children)
                end
            else
                op = _registered_multivariate(operators, node.index)
                apply!(op, f, d, k, children, true)
            end
        elseif node.type == NODE_CALL_UNIVARIATE ||
               node.type == NODE_CALL_UNIVARIATE_BROADCASTED
            child = children_arr[f.adj.colptr[k]]
            dotted = node.type == NODE_CALL_UNIVARIATE_BROADCASTED
            if node.index <= operators.univariate_user_operator_start
                _dispatch_univariate(node.index) do op
                    if dotted
                        return apply!(Base.broadcasted, op, f, k, child)
                    end
                    return apply!(op, f, k, child)
                end
            else
                op = _registered_univariate(operators, node.index)
                apply!(op, f, d, k, children, dotted)
            end
        elseif node.type == NODE_COMPARISON
            _dispatch_comparison(node.index) do op
                return _forward!(op, f, k, children)
            end
        elseif node.type == NODE_LOGIC
            if node.index == 1 # &&
                _forward!(&, f, k, children)
            else
                @assert node.index == 2 # ||
                _forward!(|, f, k, children)
            end
        end
    end
    return
end

function _forward!(
    operator::Nonlinear._MultivariateOperator,
    f,
    d,
    k,
    children,
    dotted,
)
    if dotted
        error(
            "Broadcasting a multivariate operator requires a UserDefinedArrayOperator.",
        )
    end
    n = length(children)
    @assert n == operator.N
    x = _UnsafeVectorView(d.jac_storage, n)
    g = _UnsafeVectorView(d.user_output_buffer, n)
    for (i, child) in enumerate(children)
        x[i] = @s f.forward_storage[child]
        g[i] = 0
    end
    value = operator.f(x)
    MOI.Nonlinear.check_return_type(eltype(x), value)
    @s f.forward_storage[k] = value
    operator.∇f(g, x)
    for (i, child) in enumerate(children)
        @s f.partials_storage[child] = g[i]
    end
    return
end

function _forward!(operator::_UnivariateOperator, f, d, k, children, dotted)
    child = only(children)
    for j in _eachindex(f.sizes, k)
        x = @j f.forward_storage[child]
        y, dy = eval_univariate_function_and_gradient(operator, x)
        @j f.forward_storage[k] = y
        @j f.partials_storage[child] = dy
    end
    return
end

# User rules receive Julia scalars and arrays in their original shapes.
_rule_argument(x) = x
# Copy the single value to the host for rules taking a scalar on a device tape.
_rule_argument(x::AbstractArray{T,0}) where {T} = Array(x)[]

function _rule_arguments(tape, children)
    return map(Tuple(children)) do child
        arg = tape.primals[child]
        return _is_object(tape, child) ? arg : _rule_argument(arg)
    end
end

function _forward!(operator::_ChainRulesOperator, tape, d, k, children, dotted)
    out = tape.primals[k]
    args = _rule_arguments(tape, children)
    tape.chainrules_pullbacks[k] = if dotted
        _forward_rrule!(Base.broadcasted, operator.f, out, args...)
    else
        _forward_rrule!(operator.f, out, args...)
    end
    return
end

function _require_rrule(f, args, rule)
    if rule === nothing
        types = typeof.(args)
        throw(
            ArgumentError(
                "No ChainRulesCore.rrule for $f with argument types $types.",
            ),
        )
    end
    return rule
end

function _write_primal!(out, f, y)
    if size(y) != size(out)
        throw(
            DimensionMismatch(
                "Operator $f returned size $(size(y)), expected $(size(out)).",
            ),
        )
    end
    out .= y
    return
end

function _forward_rrule!(f, out, args...)
    y, pullback = _require_rrule(f, args, ChainRulesCore.rrule(f, args...))
    _write_primal!(out, f, y)
    return pullback
end

function _scalar_rrule(f, args...)
    rule = ChainRulesCore.rrule(f, args...)
    if rule === nothing && length(args) == 1
        x = only(args)
        dy = ForwardDiff.derivative(f, x)
        function pullback(Δ)
            dx = iszero(Δ) && !isfinite(dy) ? Δ : Δ * dy
            return ChainRulesCore.NoTangent(), dx
        end
        return f(x), pullback
    end
    return _require_rrule(f, args, rule)
end

struct _BroadcastPullback{P}
    pullbacks::P
end

function _forward_rrule!(::typeof(Base.broadcasted), f, out, args...)
    if ndims(out) == 0
        y, pullback = _scalar_rrule(f, args...)
        out .= y
        return pullback
    end
    rules = broadcast(_scalar_rrule, Ref(f), args...)
    out .= first.(rules)
    return _BroadcastPullback(last.(rules))
end

function _tangent_value(cotangent, ::Type{T}) where {T}
    value = ChainRulesCore.unthunk(cotangent)
    return value isa ChainRulesCore.AbstractZero ? zero(T) : value
end

function _write_cotangents!(pullback, seed, destinations)
    cots = Base.tail(pullback(_rule_argument(seed)))
    for (i, dest) in enumerate(destinations)
        if dest === nothing
            continue
        end
        dest .= _tangent_value(cots[i], eltype(dest))
    end
    return
end

function _write_cotangents!(rule::_BroadcastPullback, seed, destinations)
    cots = map(rule.pullbacks, seed) do pullback, Δ
        return Base.tail(pullback(Δ))
    end
    for (i, dest) in enumerate(destinations)
        if dest === nothing
            continue
        end
        fill!(dest, zero(eltype(dest)))
        # Sum the contributions from all output indices sharing this input.
        Base.mapreducedim!(
            c -> _tangent_value(c[i], eltype(dest)),
            Base.add_sum,
            dest,
            cots,
        )
    end
    return
end

function _reverse_registered!(tape, k, children)
    pullback = get(tape.chainrules_pullbacks, k, nothing)
    if pullback === nothing
        return _reverse_diagonal!(tape, k, children)
    end
    seed = tape.adjoints[k]
    destinations = map(child -> tape.adjoints[child], Tuple(children))
    return _write_cotangents!(pullback, seed, destinations)
end

"""
    _reverse_eval(f::_SubexpressionStorage)

Reverse-mode evaluation of an expression tree given in `f`.

 * This function assumes `f.partials_storage` is already updated.
 * The root is seeded with ones unless a seed vector is supplied.
"""
function _reverse_eval(
    f::_SubexpressionStorage{T},
    seed::Union{Nothing,AbstractVector{T}} = nothing,
) where {T}
    @assert length(f.reverse_storage) >= _length(f.sizes)
    @assert length(f.partials_storage) >= _length(f.sizes)
    # f.nodes is already in order such that parents always appear before
    # children so a forward pass through nodes is a backwards pass through the
    # tree.
    children_arr = SparseArrays.rowvals(f.adj)
    if _is_object(f, 1)
        @assert seed === nothing || length(seed) == _length(f.sizes, 1)
        return
    end
    root_range = _storage_range(f.sizes, 1)
    if seed === nothing
        f.reverse_storage[root_range] .= one(T)
    else
        @assert length(seed) == length(root_range)
        f.reverse_storage[root_range] .= seed
    end
    for k in 1:length(f.nodes)
        node = f.nodes[k]
        children = view(children_arr, SparseArrays.nzrange(f.adj, k))
        if node.type == NODE_CALL_MULTIVARIATE
            if node.index in eachindex(DEFAULT_MULTIVARIATE_OPERATORS)
                _dispatch_multivariate(node.index) do op
                    return _reverse!(op, f, k, children)
                end
            else
                _reverse_registered!(f, k, children)
            end
        elseif node.type == NODE_CALL_MULTIVARIATE_BROADCASTED
            if node.index in eachindex(DEFAULT_MULTIVARIATE_OPERATORS)
                _dispatch_multivariate(node.index) do op
                    return _reverse!(Base.broadcasted, op, f, k, children)
                end
            else
                _reverse_registered!(f, k, children)
            end
        elseif node.type == NODE_CALL_UNIVARIATE ||
               node.type == NODE_CALL_UNIVARIATE_BROADCASTED
            if node.index in eachindex(Nonlinear.DEFAULT_UNIVARIATE_OPERATORS)
                child = only(children)
                _dispatch_univariate(node.index) do op
                    if node.type == NODE_CALL_UNIVARIATE_BROADCASTED
                        return _reverse!(Base.broadcasted, op, f, k, child)
                    end
                    return _reverse!(op, f, k, child)
                end
            else
                _reverse_registered!(f, k, children)
            end
        elseif node.type == NODE_COMPARISON || node.type == NODE_LOGIC
            # A preceding JVP may have left input tangents in these slots.
            for child in children
                if !_is_object(f, child)
                    fill!(
                        _view_linear(f.reverse_storage, f.sizes, child),
                        zero(T),
                    )
                end
            end
        end
    end
    return
end

"""
    _extract_reverse_pass(
        g::AbstractVector{T},
        d::NLPEvaluator,
        f::_FunctionStorage,
    ) where {T}

Fill the gradient vector `g` with the values from the reverse pass. Assumes you
have already called `_reverse_eval_all(d, x)`.
"""
function _extract_reverse_pass(
    g::AbstractVector{T},
    d::NLPEvaluator,
    f::_FunctionStorage,
) where {T}
    for i in f.dependent_subexpressions
        d.subexpression_reverse_values[i] = zero(T)
    end
    _extract_reverse_pass_inner(g, f, d.subexpression_reverse_values, one(T))
    for i in length(f.dependent_subexpressions):-1:1
        k = f.dependent_subexpressions[i]
        _extract_reverse_pass_inner(
            g,
            d.subexpressions[k],
            d.subexpression_reverse_values,
            d.subexpression_reverse_values[k],
        )
    end
    return
end

function _extract_reverse_pass_inner(
    output::AbstractVector{T},
    f::_FunctionStorage,
    subexpressions::AbstractVector{T},
    scale::T,
) where {T}
    return _extract_reverse_pass_inner(output, f.expr, subexpressions, scale)
end

function _extract_reverse_pass_inner(
    output::AbstractVector{T},
    f::_SubexpressionStorage,
    subexpressions::AbstractVector{T},
    scale::T,
) where {T}
    @assert length(f.reverse_storage) >= _length(f.sizes)
    for (k, node) in enumerate(f.nodes)
        if node.type == NODE_VARIABLE_BLOCK
            tape_range = _storage_range(f.sizes, k)
            len = length(tape_range)
            x_range = (node.index):(node.index+len-1)
            view(output, x_range) .+=
                scale .* view(f.reverse_storage, tape_range)
        elseif node.type == NODE_VARIABLE
            # Per-leaf scalar — rare, so the per-leaf `cudaMemcpy` is fine.
            output[node.index] += scale * @s f.reverse_storage[k]
        elseif node.type == NODE_SUBEXPRESSION
            subexpressions[node.index] += scale * @s f.reverse_storage[k]
        end
    end
    return
end
