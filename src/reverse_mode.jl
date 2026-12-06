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
    if d.last_x == x
        # Fail fast if the primal solution has not changed since last call.
        return
    end
    # Phase I
    for k in d.subexpression_order
        _forward_eval(d.subexpressions[k], d, x)
        # FIXME this assumes scalar output
        d.subexpression_forward_values[k] =
            d.subexpressions[k].forward_storage[1]
    end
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
    for con in d.constraints
        _reverse_eval(con.expr)
    end
    # If a JuMP model uses the legacy nonlinear interface, then JuMP constructs
    # a NLPEvaluator at the start of a call to `JuMP.optimize!` and it passes in
    # the list of variables in the JuMP model to `.ordered_variables`.
    #
    # During `MOI.initialize`, `.last_x` gets filled with `NaN` to match the
    # length of `ordered_variables`, that is, the number of variables in the
    # JuMP model.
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
) where {T}
    @assert length(f.forward_storage) >= length(f.nodes)
    @assert length(f.partials_storage) >= length(f.nodes)
    operators = d.data.operators
    # f.nodes is already in order such that parents always appear before
    # children, so a backwards pass through f.nodes is a forward pass through
    # the tree.
    children_arr = SparseArrays.rowvals(f.adj)
    fill!(f.partials_storage, zero(T))
    for k in length(f.nodes):-1:1
        node = f.nodes[k]
        children = view(children_arr, SparseArrays.nzrange(f.adj, k))
        # Storage index if scalar
        j = last(_storage_range(f.sizes, k))
        if node.type == NODE_VARIABLE
            f.forward_storage[j] = x[node.index]
            # This should never happen, because we will have replaced these by now.
            # elseif node.type == Nonlinear.NODE_MOI_VARIABLE
            #     f.forward_storage[k] = x[node.index]
        elseif node.type == NODE_VALUE
            # Pre-loaded into `forward_storage` at construction.
        elseif node.type == NODE_VARIABLE_BLOCK
            # Contiguous-to-contiguous copy from `x` into the tape: on CPU a
            # `copyto!`, on GPU a single `cudaMemcpy`. This is the fast path
            # for matrix variables from `ArrayOfContiguousVariables{2}`.
            tape_range = _storage_range(f.sizes, k)
            len = length(tape_range)
            copyto!(
                view(f.forward_storage, tape_range),
                view(x, (node.index):(node.index+len-1)),
            )
        elseif node.type == NODE_VALUE_BLOCK
            # Pre-loaded into `forward_storage` at construction.
        elseif node.type == NODE_SUBEXPRESSION
            f.forward_storage[j] = d.subexpression_forward_values[node.index]
        elseif node.type == NODE_PARAMETER
            f.forward_storage[j] = d.data.parameters[node.index]
        elseif node.type == NODE_CALL_MULTIVARIATE
            if node.index <= operators.multivariate_user_operator_start
                _dispatch_multivariate(node.index) do op
                    return _forward!(op, f, k, children)
                end
            else
                _forward_registered!(f, d, k, node.index, children)
            end
        elseif node.type == NODE_CALL_MULTIVARIATE_BROADCASTED
            if node.index <= operators.multivariate_user_operator_start
                _dispatch_multivariate(node.index) do op
                    return _forward!(Base.broadcasted, op, f, k, children)
                end
            end
        elseif node.type == NODE_CALL_UNIVARIATE ||
               node.type == NODE_CALL_UNIVARIATE_BROADCASTED
            child = children_arr[f.adj.colptr[k]]
            dotted = node.type == NODE_CALL_UNIVARIATE_BROADCASTED
            if node.index <= operators.univariate_user_operator_start
                _dispatch_univariate(node.index) do op
                    if dotted
                        return _forward!(Base.broadcasted, op, f, k, child)
                    end
                    return _forward!(op, f, k, child)
                end
            else
                _forward_registered_univariate!(
                    operators,
                    node.index,
                    dotted,
                    f,
                    k,
                    child,
                )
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

function _forward_registered!(f, d, k, id, children)
    registry = d.data.operators
    name = registry.multivariate_operators[id]
    if haskey(registry.chainrules_operators, name)
        user_f = registry.chainrules_operators[name]
        return _forward_chainrules_multivariate!(
            f,
            k,
            collect(children),
            user_f,
        )
    end
    offset = id - registry.multivariate_user_operator_start
    operator = registry.registered_multivariate_operators[offset]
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

function _forward_registered_univariate!(registry, id, dotted, f, k, child)
    name = registry.univariate_operators[id]
    if dotted && haskey(registry.chainrules_operators, name)
        user_f = registry.chainrules_operators[name]
        out = _view_linear(f.forward_storage, f.sizes, k)
        inp = _view_linear(f.forward_storage, f.sizes, child)
        partials = _view_linear(f.partials_storage, f.sizes, child)
        out .= user_f.(inp)
        partials .= ForwardDiff.derivative.(user_f, inp)
        return
    end
    offset = id - registry.univariate_user_operator_start
    operator = registry.registered_univariate_operators[offset]
    for j in _eachindex(f.sizes, k)
        x = @j f.forward_storage[child]
        y, dy = eval_univariate_function_and_gradient(operator, x)
        @j f.forward_storage[k] = y
        @j f.partials_storage[child] = dy
    end
    return
end

"""
    _chainrules_forward_kernel!(pullback_ref, user_f, out, args...)

`_reshape_call`-style kernel for the forward pass of a chain-rules operator.
`out` is the natural-shape view (0-D / 1-D linear / 2-D `ReshapedArray`) of
node `k` in `forward_storage`, and `args` are the natural-shape views of the
children. We call `ChainRulesCore.rrule(user_f, args...)` so the user's
function sees the same matrix / vector / scalar shapes it would see outside
the AD tape, stash the pullback for the reverse pass, and write the value
into `out` via a shape-preserving broadcast.
"""
function _chainrules_forward_kernel!(
    pullback_ref::Base.RefValue{Any},
    user_f::F,
    out,
    args::Vararg{Any,N},
) where {F,N}
    y, pullback = ChainRulesCore.rrule(user_f, args...)
    pullback_ref[] = pullback
    out .= y
    return
end

"""
    _chainrules_reverse_kernel!(pullback, parent_cot, child_cots...)

`_reshape_call`-style kernel for the reverse pass. `parent_cot` is the
natural-shape view of node `k` in `reverse_storage` (which holds the
incoming cotangent of the operator's output), and `child_cots[i]` is the
natural-shape view of the `i`-th child in `reverse_storage`. We call the
pullback with `parent_cot` (matching the shape it returned in forward)
and write each input cotangent back into the child's view, again via a
shape-preserving broadcast.
"""
function _chainrules_reverse_kernel!(
    pullback,
    parent_cot,
    child_cots::Vararg{Any,N},
) where {N}
    cots = pullback(parent_cot)
    # `cots[1]` is the cotangent of `user_f` itself, usually `NoTangent()`.
    for i in 1:N
        cot = cots[i+1]
        cview = child_cots[i]
        if cot isa ChainRulesCore.AbstractZero
            fill!(cview, zero(eltype(cview)))
        else
            cview .= cot
        end
    end
    return
end

# Build the `(k, children...)` `NTuple{N+1,Int}` that `_reshape_call`
# expects. The result is type-unstable in `N`, but the chain-rules path is
# the slow path so we accept the dispatch cost.
@inline _chainrules_nodes(k::Int, children::Vector{Int}) =
    (k, Tuple(children)...)

function _forward_chainrules_multivariate!(
    f::_SubexpressionStorage,
    k::Int,
    children::Vector{Int},
    user_f,
)
    pullback_ref = Ref{Any}(nothing)
    _reshape_call(
        f.forward_storage,
        f.sizes,
        _chainrules_nodes(k, children),
        _chainrules_forward_kernel!,
        (pullback_ref, user_f),
    )
    f.chainrules_pullbacks[k] = pullback_ref[]
    return
end

function _reverse_chainrules_multivariate!(
    f::_SubexpressionStorage,
    k::Int,
    children::Vector{Int},
)
    pullback = f.chainrules_pullbacks[k]
    _reshape_call(
        f.reverse_storage,
        f.sizes,
        _chainrules_nodes(k, children),
        _chainrules_reverse_kernel!,
        (pullback,),
    )
    return
end

"""
    _reverse_eval(f::_SubexpressionStorage)

Reverse-mode evaluation of an expression tree given in `f`.

 * This function assumes `f.partials_storage` is already updated.
 * This function assumes that `f.reverse_storage` has been initialized with 0.0.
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
            elseif haskey(f.chainrules_pullbacks, k)
                _reverse_chainrules_multivariate!(f, k, collect(children))
            else
                _reverse_diagonal!(f, k, children)
            end
        elseif node.type == NODE_CALL_MULTIVARIATE_BROADCASTED
            if node.index in eachindex(DEFAULT_MULTIVARIATE_OPERATORS)
                _dispatch_multivariate(node.index) do op
                    return _reverse!(Base.broadcasted, op, f, k, children)
                end
            else
                _reverse_diagonal!(f, k, children)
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
                _reverse_diagonal!(f, k, children)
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
