# Copyright (c) 2017: Miles Lubin and contributors
# Copyright (c) 2017: Google Inc.
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

_no_hessian(::_ChainRulesOperator) = true
_no_hessian(op::_UnivariateOperator) = op.f′′ === nothing
_no_hessian(op::MOI.Nonlinear._MultivariateOperator) = op.∇²f === nothing

function _has_array_nodes(expr::Expression)
    if !isempty(expr.block_shapes)
        return true
    end
    return any(expr.nodes) do node
        return node.type in (
            NODE_CALL_UNIVARIATE_BROADCASTED,
            NODE_CALL_MULTIVARIATE_BROADCASTED,
            NODE_CALL_REDUCE,
        )
    end
end

function MOI.features_available(d::NLPEvaluator)
    # Check if we are missing any hessians for user-defined operators, in which
    # case we need to disable :Hess and :HessVec.
    d.disable_2ndorder =
        any(_no_hessian, d.data.operators.registered_univariate_operators) ||
        any(_no_hessian, d.data.operators.registered_multivariate_operators)
    model = d.data
    # The Jacobian of vector constraints is only available through products.
    if any(c -> c.set isa _VectorSet, values(model.constraints))
        return [:Grad, :JacVec]
    end
    if d.disable_2ndorder
        return [:Grad, :Jac, :JacVec]
    end
    # Array nodes are supported by the first-order evaluator.
    if (model.objective !== nothing && _has_array_nodes(model.objective)) ||
       (model.residual !== nothing && _has_array_nodes(model.residual)) ||
       any(_has_array_nodes, model.expressions) ||
       any(c -> _has_array_nodes(c.expression), values(model.constraints))
        return [:Grad, :Jac, :JacVec]
    end
    return [:Grad, :Jac, :JacVec, :Hess, :HessVec]
end

function MOI.initialize(
    d::NLPEvaluator{T,S,R},
    requested_features::Vector{Symbol},
) where {T<:Real,S<:AbstractVector{T},R}
    # Check that we support the features requested by the user.
    available_features = MOI.features_available(d)
    for feature in requested_features
        if !(feature in available_features)
            error("Unsupported feature $feature")
        end
    end
    moi_index_to_consecutive_index =
        Dict(x => i for (i, x) in enumerate(d.ordered_variables))
    N = length(moi_index_to_consecutive_index)
    #
    largest_user_input_dimension = 1
    for op in d.data.operators.registered_multivariate_operators
        largest_user_input_dimension = max(largest_user_input_dimension, op.N)
    end
    d.objective = nothing
    d.residual = nothing
    d.user_output_buffer = zeros(T, largest_user_input_dimension)
    d.jac_storage = zeros(T, max(N, largest_user_input_dimension))
    d.constraints = _FunctionStorage{T,S,R}[]
    d.constraint_offsets = Int[]
    d.is_vector_constraint = BitVector()
    offset = 0
    for constraint in values(d.data.constraints)
        push!(d.constraint_offsets, offset)
        push!(d.is_vector_constraint, constraint.set isa _VectorSet)
        offset += _dimension(constraint.set)
    end
    # Keep the cached input on the same device as the tape.
    d.last_x = S(undef, N)
    d.reverse_cache_valid = false
    d.want_hess = :Hess in requested_features
    want_hess_storage = (:HessVec in requested_features) || d.want_hess
    coloring_storage = MOI.Nonlinear.ReverseAD.Coloring.IndexedSet(N)
    max_expr_length = 0
    max_expr_with_sub_length = 0
    #
    main_expressions = [c.expression.nodes for (_, c) in d.data.constraints]
    if d.data.residual !== nothing
        pushfirst!(main_expressions, something(d.data.residual).nodes)
    end
    if d.data.objective !== nothing
        pushfirst!(main_expressions, something(d.data.objective).nodes)
    end
    d.subexpression_order, individual_order = _order_subexpressions(
        main_expressions,
        [expr.nodes for expr in d.data.expressions],
    )
    num_subexpressions = length(d.data.expressions)
    d.subexpression_linearity = Vector{Linearity}(undef, num_subexpressions)
    subexpression_variables = Vector{Vector{Int}}(undef, num_subexpressions)
    subexpression_edgelist =
        Vector{Set{Tuple{Int,Int}}}(undef, num_subexpressions)
    d.subexpressions =
        Vector{_SubexpressionStorage{T,S}}(undef, num_subexpressions)
    d.subexpression_forward_values = zeros(T, num_subexpressions)
    d.subexpression_reverse_values = zeros(T, num_subexpressions)
    for k in d.subexpression_order
        # Only load expressions which actually are used
        d.subexpression_forward_values[k] = NaN
        expr = d.data.expressions[k]
        subex, _ = _subexpression_and_linearity(
            expr,
            moi_index_to_consecutive_index,
            Float64[],
            d,
            S,
        )
        d.subexpressions[k] = subex
        d.subexpression_linearity[k] = subex.linearity
        max_expr_with_sub_length =
            max(max_expr_with_sub_length, length(subex.nodes))
        if d.want_hess
            empty!(coloring_storage)
            _compute_gradient_sparsity!(coloring_storage, subex)
            # union with all dependent expressions
            for idx in _list_subexpressions(subex.nodes)
                union!(coloring_storage, subexpression_variables[idx])
            end
            subexpression_variables[k] = collect(coloring_storage)
            empty!(coloring_storage)
            linearity = _classify_linearity(
                subex.nodes,
                subex.adj,
                d.subexpression_linearity,
            )
            edgelist = _compute_hessian_sparsity(
                subex.nodes,
                subex.adj,
                linearity,
                subexpression_edgelist,
                subexpression_variables,
            )
            subexpression_edgelist[k] = edgelist
        end
    end
    max_chunk = 1
    shared_partials_storage_ϵ = Float64[]
    main_offset = 0
    if d.data.objective !== nothing
        main_offset += 1
        expr = something(d.data.objective)
        subexpr, linearity = _subexpression_and_linearity(
            expr,
            moi_index_to_consecutive_index,
            shared_partials_storage_ϵ,
            d,
            S,
        )
        objective = _FunctionStorage{T,S,R}(
            subexpr,
            N,
            coloring_storage,
            d.want_hess ? d.coloring_algorithm : nothing,
            d.subexpressions,
            individual_order[main_offset],
            subexpression_edgelist,
            subexpression_variables,
            linearity,
        )
        max_expr_length = max(max_expr_length, length(expr.nodes))
        max_chunk = max(max_chunk, size(objective.seed_matrix, 2))
        d.objective = objective
    end
    if d.data.residual !== nothing
        main_offset += 1
        expr = something(d.data.residual)
        subexpr, linearity = _subexpression_and_linearity(
            expr,
            moi_index_to_consecutive_index,
            shared_partials_storage_ϵ,
            d,
            S,
        )
        residual = _FunctionStorage{T,S,R}(
            subexpr,
            N,
            coloring_storage,
            d.want_hess ? d.coloring_algorithm : nothing,
            d.subexpressions,
            individual_order[main_offset],
            subexpression_edgelist,
            subexpression_variables,
            linearity,
        )
        max_expr_length = max(max_expr_length, length(expr.nodes))
        max_chunk = max(max_chunk, size(residual.seed_matrix, 2))
        d.residual = residual
    end
    for (k, (_, constraint)) in enumerate(d.data.constraints)
        idx = main_offset + k
        expr = constraint.expression
        subexpr, linearity = _subexpression_and_linearity(
            expr,
            moi_index_to_consecutive_index,
            shared_partials_storage_ϵ,
            d,
            S,
        )
        push!(
            d.constraints,
            _FunctionStorage{T,S,R}(
                subexpr,
                N,
                coloring_storage,
                d.want_hess ? d.coloring_algorithm : nothing,
                d.subexpressions,
                individual_order[idx],
                subexpression_edgelist,
                subexpression_variables,
                linearity,
            ),
        )
        max_expr_length = max(max_expr_length, length(expr.nodes))
        max_chunk = max(max_chunk, size(d.constraints[end].seed_matrix, 2))
    end
    constraint_dependencies = BitSet()
    for con in d.constraints
        union!(constraint_dependencies, con.dependent_subexpressions)
    end
    d.constraint_subexpression_order =
        filter(in(constraint_dependencies), d.subexpression_order)
    max_chunk = min(max_chunk, MAX_CHUNK)
    max_expr_with_sub_length = max(max_expr_with_sub_length, max_expr_length)
    if d.want_hess || want_hess_storage
        d.input_ϵ = zeros(max_chunk * N)
        d.output_ϵ = zeros(max_chunk * N)
        #
        resize!(shared_partials_storage_ϵ, max_chunk * max_expr_length)
        fill!(shared_partials_storage_ϵ, 0.0)
        d.storage_ϵ = zeros(max_chunk * max_expr_with_sub_length)
        #
        len = max_chunk * length(d.subexpressions)
        d.subexpression_forward_values_ϵ = zeros(len)
        d.subexpression_reverse_values_ϵ = zeros(len)
        #
        for k in d.subexpression_order
            len = max_chunk * length(d.subexpressions[k].nodes)
            resize!(d.subexpressions[k].partials_storage_ϵ, len)
            fill!(d.subexpressions[k].partials_storage_ϵ, 0.0)
        end
        d.max_chunk = max_chunk
        if d.want_hess
            d.hessian_sparsity = Tuple{Int64,Int64}[]
            obj = d.objective
            if obj !== nothing
                append!(d.hessian_sparsity, zip(obj.hess_I, obj.hess_J))
            end
            for c in d.constraints
                append!(d.hessian_sparsity, zip(c.hess_I, c.hess_J))
            end
        end
    end
    return
end

# Read a single leading element without scalar indexing so this also works
# when the tape lives on a GPU array (GPUArrays disallows scalar `getindex`
# by default outside the REPL).
_get_first(v::Vector) = v[1]
_get_first(v::AbstractVector) = first(Vector(view(v, 1:1)))

function MOI.eval_objective(d::NLPEvaluator, x)
    if d.objective === nothing
        error("No nonlinear objective.")
    end
    _reverse_mode(d, x)
    return _get_first(something(d.objective).expr.forward_storage)
end

function MOI.eval_objective_gradient(d::NLPEvaluator, g, x)
    if d.objective === nothing
        error("No nonlinear objective.")
    end
    _reverse_mode(d, x)
    fill!(g, zero(eltype(g)))
    _extract_reverse_pass(g, d, something(d.objective))
    return
end

function MOI.eval_constraint(d::NLPEvaluator, g, x)
    _reverse_mode(d, x)
    for (i, con) in enumerate(d.constraints)
        if d.is_vector_constraint[i]
            _read_value!(view(g, _vector_rows(d, i)), con.expr)
        else
            g[d.constraint_offsets[i]+1] = con.expr.forward_storage[1]
        end
    end
    return
end

# Rows of the vector constraint `i`.
function _vector_rows(d::NLPEvaluator, i)
    return d.constraint_offsets[i] .+
           (1:_length(d.constraints[i].expr.sizes, 1))
end

# Write the value of the array root of `f` into `out`.
function _read_value!(out, f::_SubexpressionStorage)
    if _is_object(f, 1)
        @assert length(out) == length(f.primals[1])
        return copyto!(out, vec(f.primals[1]))
    end
    return _read_residual!(out, f.forward_storage, f.sizes)
end

# Write the tangent of the array root of `f`, computed by a forward pass with
# a direction, into `out`.
function _read_tangent!(out, f::_SubexpressionStorage)
    if _is_object(f, 1)
        @assert length(out) == _length(f.sizes, 1)
        return fill!(out, zero(eltype(out)))
    end
    return _read_residual!(out, f.reverse_storage, f.sizes)
end

# Forward-evaluate subexpressions and the residual at `x`.
function _forward_pass_residual!(d::NLPEvaluator, x, direction = nothing)
    res = something(d.residual)
    if !isempty(res.dependent_subexpressions)
        d.reverse_cache_valid = false
    end
    _forward_subexpressions!(d, res.dependent_subexpressions, x, direction)
    _forward_eval(res.expr, d, x, direction)
    return res
end

function _read_residual!(out, storage, sizes)
    range = _storage_range(sizes, 1)
    @assert length(out) == length(range)
    copyto!(view(out, eachindex(range)), view(storage, range))
    return out
end

"""
    eval_residual!(d::NLPEvaluator, F, x)

Forward-evaluate the residual at `x` and write the values into `F`.
"""
function eval_residual!(d::NLPEvaluator, F::AbstractVector, x::AbstractVector)
    @assert !isnothing(d.residual)
    return _read_value!(F, _forward_pass_residual!(d, x).expr)
end

"""
    eval_residual_jtprod!(d::NLPEvaluator, Jtv, x, v)

Compute `J(x)' * v` for the residual `F`, writing the result into `Jtv`.
This is one reverse-mode pass with `v` as the seed at the residual root.
"""
function eval_residual_jtprod!(
    d::NLPEvaluator,
    Jtv::AbstractVector,
    x::AbstractVector,
    v::AbstractVector,
)
    @assert !isnothing(d.residual)
    res = _forward_pass_residual!(d, x)
    for k in res.dependent_subexpressions
        _reverse_eval(d.subexpressions[k])
    end
    _reverse_eval(res.expr, v)
    fill!(Jtv, 0.0)
    _extract_reverse_pass(Jtv, d, res)
    return Jtv
end

"""
    residual_dimension(d::NLPEvaluator) -> Int

Number of residual components (i.e. the length of the residual vector).
"""
function residual_dimension(d::NLPEvaluator)
    return _length(something(d.residual).expr.sizes, 1)
end

"""
    eval_residual_jprod!(d::NLPEvaluator, Jv, x, v)

Compute `J(x) * v` in one forward sweep of the residual tape. Registered
operators may supply their directional derivative with `ChainRulesCore.frule`.
"""
function eval_residual_jprod!(
    d::NLPEvaluator,
    Jv::AbstractVector,
    x::AbstractVector,
    v::AbstractVector,
)
    return _read_tangent!(Jv, _forward_pass_residual!(d, x, v).expr)
end

function _throw_if_vector_constraints(d::NLPEvaluator)
    if any(d.is_vector_constraint)
        error(
            "The Jacobian of vector constraints is not supported, use " *
            "Jacobian products instead.",
        )
    end
    return
end

function MOI.jacobian_structure(d::NLPEvaluator)
    _throw_if_vector_constraints(d)
    J = Tuple{Int64,Int64}[]
    for (row, constraint) in enumerate(d.constraints)
        for col in constraint.grad_sparsity
            push!(J, (row, col))
        end
    end
    return J
end

function MOI.constraint_gradient_structure(d::NLPEvaluator, i)
    return copy(d.constraints[i].grad_sparsity)
end

function MOI.eval_constraint_gradient(d::NLPEvaluator, ∇g, x, i)
    _reverse_mode(d, x)
    for k in d.constraints[i].grad_sparsity
        d.jac_storage[k] = 0.0
    end
    _extract_reverse_pass(d.jac_storage, d, d.constraints[i])
    for (j, k) in enumerate(d.constraints[i].grad_sparsity)
        ∇g[j] = d.jac_storage[k]
    end
    return
end

function MOI.eval_constraint_jacobian(d::NLPEvaluator, J, x)
    _throw_if_vector_constraints(d)
    _reverse_mode(d, x)
    fill!(J, 0.0)
    offset = 0
    for ex in d.constraints
        for i in ex.grad_sparsity
            d.jac_storage[i] = 0.0
        end
        _extract_reverse_pass(d.jac_storage, d, ex)
        for (k, idx) in enumerate(ex.grad_sparsity)
            J[offset+k] = d.jac_storage[idx]
        end
        offset += length(ex.grad_sparsity)
    end
    return
end

function MOI.eval_constraint_jacobian_product(d::NLPEvaluator, y, x, w)
    d.reverse_cache_valid = false
    _forward_subexpressions!(d, d.constraint_subexpression_order, x, w)
    for (i, con) in enumerate(d.constraints)
        _forward_eval(con.expr, d, x, w)
        if d.is_vector_constraint[i]
            _read_tangent!(view(y, _vector_rows(d, i)), con.expr)
        else
            y[d.constraint_offsets[i]+1] = con.expr.reverse_storage[1]
        end
    end
    return
end

function MOI.eval_constraint_jacobian_transpose_product(
    d::NLPEvaluator,
    y::AbstractVector{Float64},
    x::AbstractVector{Float64},
    w::AbstractVector{Float64},
)
    _reverse_mode(d, x)
    fill!(y, 0.0)
    for (i, expr) in enumerate(d.constraints)
        for col in expr.grad_sparsity
            d.jac_storage[col] = 0.0
        end
        if d.is_vector_constraint[i]
            # `_reverse_mode` only seeds scalar constraints. Seed the array
            # root with the multipliers of its rows.
            _reverse_eval(expr.expr, view(w, _vector_rows(d, i)))
            _extract_reverse_pass(d.jac_storage, d, expr)
            for col in expr.grad_sparsity
                y[col] += d.jac_storage[col]
            end
        else
            _extract_reverse_pass(d.jac_storage, d, expr)
            for col in expr.grad_sparsity
                y[col] += d.jac_storage[col] * w[d.constraint_offsets[i]+1]
            end
        end
    end
    return
end

function MOI.hessian_objective_structure(d::NLPEvaluator)
    @assert d.want_hess
    ret = Tuple{Int64,Int64}[]
    obj = d.objective
    if obj !== nothing
        for (i, j) in zip(obj.hess_I, obj.hess_J)
            push!(ret, (i, j))
        end
    end
    return ret
end

function MOI.hessian_constraint_structure(d::NLPEvaluator, c::Integer)
    @assert d.want_hess
    con = d.constraints[c]
    return Tuple{Int64,Int64}[(i, j) for (i, j) in zip(con.hess_I, con.hess_J)]
end

function MOI.hessian_lagrangian_structure(d::NLPEvaluator)
    @assert d.want_hess
    return d.hessian_sparsity
end

function MOI.eval_hessian_objective(d::NLPEvaluator, H, x)
    @assert d.want_hess
    _reverse_mode(d, x)
    fill!(d.input_ϵ, 0.0)
    if d.objective !== nothing
        _eval_hessian(d, something(d.objective), H, 1.0, 0)
    end
    return
end

function MOI.eval_hessian_constraint(d::NLPEvaluator, H, x, i)
    @assert d.want_hess
    _reverse_mode(d, x)
    fill!(d.input_ϵ, 0.0)
    _eval_hessian(d, d.constraints[i], H, 1.0, 0)
    return
end

function MOI.eval_hessian_lagrangian(d::NLPEvaluator, H, x, σ, μ)
    @assert d.want_hess
    _reverse_mode(d, x)
    fill!(d.input_ϵ, 0.0)
    offset = 0
    if d.objective !== nothing
        offset += _eval_hessian(d, something(d.objective), H, σ, offset)::Int
    end
    for (i, ex) in enumerate(d.constraints)
        offset += _eval_hessian(d, ex, H, μ[i], offset)::Int
    end
    return
end

function MOI.eval_hessian_lagrangian_product(d::NLPEvaluator, h, x, v, σ, μ)
    _reverse_mode(d, x)
    fill!(h, 0.0)
    T = ForwardDiff.Partials{1,Float64}
    input_ϵ = reinterpret(T, d.input_ϵ)
    output_ϵ = reinterpret(T, d.output_ϵ)
    for i in 1:length(x)
        input_ϵ[i] = ForwardDiff.Partials((v[i],))
    end
    # forward evaluate all subexpressions once
    subexpr_forward_values_ϵ = reinterpret(T, d.subexpression_forward_values_ϵ)
    for i in d.subexpression_order
        subexpr = d.subexpressions[i]
        subexpr_forward_values_ϵ[i] = _forward_eval_ϵ(d, subexpr, T)
    end
    # we only need to do one reverse pass through the subexpressions as well
    subexpr_reverse_values_ϵ = reinterpret(T, d.subexpression_reverse_values_ϵ)
    fill!(subexpr_reverse_values_ϵ, zero(T))
    fill!(d.subexpression_reverse_values, 0.0)
    fill!(d.storage_ϵ, 0.0)
    fill!(output_ϵ, zero(T))
    if d.objective !== nothing
        _forward_eval_ϵ(d, something(d.objective).expr, T)
        _reverse_eval_ϵ(
            output_ϵ,
            something(d.objective).expr,
            _reinterpret_unsafe(T, d.storage_ϵ),
            d.subexpression_reverse_values,
            subexpr_reverse_values_ϵ,
            σ,
            zero(T),
        )
    end
    for (i, con) in enumerate(d.constraints)
        _forward_eval_ϵ(d, con.expr, T)
        _reverse_eval_ϵ(
            output_ϵ,
            con.expr,
            reinterpret(T, d.storage_ϵ),
            d.subexpression_reverse_values,
            subexpr_reverse_values_ϵ,
            μ[i],
            zero(T),
        )
    end
    for i in length(d.subexpression_order):-1:1
        j = d.subexpression_order[i]
        subexpr = d.subexpressions[j]
        _reverse_eval_ϵ(
            output_ϵ,
            subexpr,
            reinterpret(T, d.storage_ϵ),
            d.subexpression_reverse_values,
            subexpr_reverse_values_ϵ,
            d.subexpression_reverse_values[j],
            subexpr_reverse_values_ϵ[j],
        )
    end
    for i in 1:length(x)
        h[i] += output_ϵ[i].values[1]
    end
    return
end
