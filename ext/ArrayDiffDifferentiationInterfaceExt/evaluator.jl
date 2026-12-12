# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

struct Evaluator{M} <: MOI.AbstractNLPEvaluator
    mode::M
    model::Model
    columns::Dict{MOI.VariableIndex,Int}
    array_objective::Union{Nothing,ArrayBlock}
    array_constraints::Vector{Tuple{UnitRange{Int},ArrayBlock}}
    objective::Vector{Kernel}
    constraints::Vector{Kernel}
    groups::Vector{Function}
    array_jacobians::Vector{ArrayJacobian}
    jacobian::Vector{Coordinate}
    hessian::Vector{Coordinate}
end

function MOI.Nonlinear.Evaluator(
    m::Model,
    mode::ArrayDiff.DifferentiationBackend,
    vars::Vector{MOI.VariableIndex},
)
    columns = Dict(v => i for (i, v) in enumerate(vars))
    array_objective = if _uses_arrays(m.objective, m.operators)
        _array_block(m.objective, columns, m; residual = false)
    end
    arrays = Tuple{UnitRange{Int},ArrayBlock}[]
    for (f, _, rows) in m.constraints
        if _uses_arrays(f, m.operators)
            push!(arrays, (rows, _array_block(f, columns, m; residual = true)))
        end
    end
    return Evaluator(
        mode,
        m,
        columns,
        array_objective,
        arrays,
        Kernel[],
        Kernel[],
        Function[],
        ArrayJacobian[],
        Coordinate[],
        Coordinate[],
    )
end

function _objective_sign(d)
    return d.model.sense == MOI.MAX_SENSE ? -1 :
           Int(d.model.sense == MOI.MIN_SENSE)
end

function _build_kernels!(d, features)
    empty!(d.objective)
    empty!(d.constraints)
    empty!(d.groups)
    empty!(d.jacobian)
    empty!(d.array_jacobians)
    slots = Dict{Coordinate,Int}()
    config = (;
        columns = d.columns,
        second_order = :Hess in features,
        shared = :Jac in features && d.mode.jacobian isa SharedSeeds,
    )
    if d.model.objective !== nothing && isnothing(d.array_objective)
        _kernels!(
            d.objective,
            d.model.objective,
            GenOpt.Iterator[],
            [()],
            [0],
            config,
        )
    end
    for (f, _, rows) in d.model.constraints
        if _uses_arrays(f, d.model.operators)
            continue
        end
        start = length(d.constraints) + 1
        if f isa GenOpt.FunctionGenerator
            _kernels!(
                d.constraints,
                f.func,
                f.iterators,
                _data(f.iterators),
                collect(rows),
                config,
            )
        else
            _kernels!(
                d.constraints,
                f,
                GenOpt.Iterator[],
                [()],
                collect(rows),
                config,
            )
        end
        if :Jac in features
            kernels = view(d.constraints, start:length(d.constraints))
            _prepare_family_jacobian!(d, kernels, rows, slots)
        end
    end
    if :Jac in features
        for (rows, b) in d.array_constraints
            jac = _array_jacobian!(d.jacobian, b, rows, d.mode.array_jacobian)
            push!(d.array_jacobians, jac)
        end
    end
    return
end

function MOI.features_available(d::Evaluator)
    features = [:Grad, :JacVec, :Jac]
    if isempty(d.array_constraints) &&
       isnothing(d.array_objective) &&
       !isnothing(d.mode.hessian)
        push!(features, :Hess)
    end
    return features
end

function _slot!(coordinates, slots, key)
    return get!(slots, key) do
        push!(coordinates, key)
        return length(coordinates)
    end
end

function _jacobian_slots!(k, coords, slots)
    k.jac_slots = similar(k.columns)
    for r in eachindex(k.rows), i in axes(k.columns, 1)
        k.jac_slots[i, r] = _slot!(coords, slots, (k.rows[r], k.columns[i, r]))
    end
    return
end

function _prepare_family_jacobian!(d, kernels, rows, slots)
    first_slot = length(d.jacobian) + 1
    for k in kernels
        _jacobian_slots!(k, d.jacobian, slots)
    end
    range = first_slot:length(d.jacobian)
    if d.mode.jacobian !== nothing && !isempty(range)
        group = d.mode.jacobian(kernels, rows, d.jacobian, range)
        push!(d.groups, group)
    end
    return
end

function _hessian_slots!(k, coords, slots)
    k.hess_slots = zeros(Int, length(k.curvature), length(k.rows))
    if !isempty(k.curvature)
        k.hessian = zeros(length(k.x), length(k.x))
    end
    for r in eachindex(k.rows), (t, (i, j)) in enumerate(k.curvature)
        a, b = k.columns[i, r], k.columns[j, r]
        k.hess_slots[t, r] = _slot!(coords, slots, (max(a, b), min(a, b)))
    end
    return
end

function MOI.initialize(d::Evaluator, features::Vector{Symbol})
    if !issubset(features, MOI.features_available(d))
        throw(ArgumentError("Unsupported evaluator features: $features"))
    end
    _build_kernels!(d, features)
    empty!(d.hessian)
    if :Hess in features
        slots = Dict{Coordinate,Int}()
        for k in Iterators.flatten((d.objective, d.constraints))
            _hessian_slots!(k, d.hessian, slots)
        end
    end
    return
end
MOI.jacobian_structure(d::Evaluator) = d.jacobian
MOI.hessian_lagrangian_structure(d::Evaluator) = d.hessian

function _gather!(k, x, r)
    for i in eachindex(k.x)
        k.x[i] = x[k.columns[i, r]]
    end
    return k.x
end

function _values!(k, values, x)
    result = 0.0
    for (r, row) in enumerate(k.rows)
        value = k.f(_gather!(k, x, r), k.params[r])
        if values === nothing
            result += value
        else
            values[row] += value
        end
    end
    return result
end
function MOI.eval_objective(d::Evaluator, x)
    b = d.array_objective
    if !isnothing(b)
        return _objective_sign(d) * b.f(_gather_block!(b.x, b.columns, x))
    end
    return _objective_sign(d) *
           sum(k -> _values!(k, nothing, x), d.objective; init = 0.0)
end
function MOI.eval_constraint(d::Evaluator, values, x)
    fill!(values, 0)
    for (rows, b) in d.array_constraints
        copyto!(view(values, rows), b.f(_gather_block!(b.x, b.columns, x)))
    end
    for k in d.constraints
        _values!(k, values, x)
    end
    return
end

# Some AD engines execute the primal while preparing. The solver's first
# evaluation supplies an actual point in the domain of the function.
function _each_gradient(action, k, x, ad)
    if isempty(k.x)
        return
    elseif k.gradient_prep === nothing
        k.gradient_prep = DI.prepare_gradient(
            k.f,
            ad,
            _gather!(k, x, 1),
            DI.Constant(first(k.params)),
        )
    end
    _each_gradient(action, k, x, ad, k.gradient_prep)
    return
end
function _each_gradient(action, k, x, ad, prep)
    for r in eachindex(k.rows)
        DI.gradient!(
            k.f,
            k.gradient,
            prep,
            ad,
            _gather!(k, x, r),
            DI.Constant(k.params[r]),
        )
        action(k.gradient, r)
    end
    return
end
function _gradient!(k, out, x, ad, slots, scale)
    _each_gradient(k, x, ad) do grad, r
        return _scatter_add!(out, view(slots, :, r), grad, scale)
    end
    return
end
function MOI.eval_objective_gradient(d::Evaluator, g, x)
    fill!(g, 0)
    if !isnothing(d.array_objective)
        _array_gradient!(
            d.array_objective,
            g,
            x,
            d.mode.gradient,
            _objective_sign(d),
        )
    end
    for k in d.objective
        _gradient!(k, g, x, d.mode.gradient, k.columns, _objective_sign(d))
    end
    return
end
function MOI.eval_constraint_jacobian(d::Evaluator, J, x)
    if d.mode.jacobian === nothing
        fill!(J, 0)
        for k in d.constraints
            _gradient!(k, J, x, d.mode.gradient, k.jac_slots, 1)
        end
    else
        for group in d.groups
            group(J, x)
        end
    end
    for jac in d.array_jacobians
        _eval_array_jacobian!(J, jac, x)
    end
    return
end

function _hessian!(k, H, x, ad, weights)
    if isempty(k.curvature)
        return
    elseif k.hessian_prep === nothing
        r = weights isa Number ? 1 : findfirst(i -> !iszero(weights[i]), k.rows)
        if r === nothing
            return
        end
        k.hessian_prep = DI.prepare_hessian(
            k.f,
            ad,
            _gather!(k, x, r),
            DI.Constant(k.params[r]),
        )
    end
    _hessian!(k, H, x, ad, weights, k.hessian_prep)
    return
end
function _hessian!(k, H, x, ad, weights, prep)
    for (r, row) in enumerate(k.rows)
        weight = weights isa Number ? weights : weights[row]
        if iszero(weight)
            continue
        end
        DI.hessian!(
            k.f,
            k.hessian,
            prep,
            ad,
            _gather!(k, x, r),
            DI.Constant(k.params[r]),
        )
        for (t, (i, j)) in enumerate(k.curvature)
            slot = k.hess_slots[t, r]
            v = weight*k.hessian[i, j]
            # When local slots alias, both symmetric off-diagonal entries
            # contribute to the global diagonal.
            if i != j && k.columns[i, r] == k.columns[j, r]
                v *= 2
            end
            H[slot] += v
        end
    end
    return
end
function MOI.eval_hessian_lagrangian(d::Evaluator, H, x, σ, μ)
    fill!(H, 0)
    if !iszero(σ)
        for k in d.objective
            _hessian!(k, H, x, d.mode.hessian, σ*_objective_sign(d))
        end
    end
    for k in d.constraints
        _hessian!(k, H, x, d.mode.hessian, μ)
    end
    return
end

function MOI.constraint_gradient_structure(d::Evaluator, i::Int)
    return [col for (row, col) in d.jacobian if row == i]
end
function MOI.eval_constraint_gradient(d::Evaluator, g, x, i::Int)
    vals = zeros(length(d.jacobian))
    MOI.eval_constraint_jacobian(d, vals, x)
    copyto!(g, (v for ((row, _), v) in zip(d.jacobian, vals) if row == i))
    return
end

function MOI.eval_constraint_jacobian_product(d::Evaluator, y, x, w)
    fill!(y, 0)
    for k in d.constraints
        _each_gradient(k, x, d.mode.gradient) do grad, r
            for i in eachindex(grad)
                y[k.rows[r]] += grad[i] * w[k.columns[i, r]]
            end
        end
    end
    for (rows, b) in d.array_constraints
        _pushforward!(b, view(y, rows), x, w, d.mode.gradient)
    end
    return
end
function MOI.eval_constraint_jacobian_transpose_product(d::Evaluator, y, x, w)
    fill!(y, 0)
    for k in d.constraints
        _each_gradient(k, x, d.mode.gradient) do grad, r
            return _scatter_add!(y, view(k.columns, :, r), grad, w[k.rows[r]])
        end
    end
    for (rows, b) in d.array_constraints
        _pullback!(b, y, x, view(w, rows), d.mode.gradient)
    end
    return
end
