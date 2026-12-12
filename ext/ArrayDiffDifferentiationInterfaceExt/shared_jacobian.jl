# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

struct SharedSeeds{A}
    backend::A
end

struct ShiftedRow{D}
    values::Matrix{Float64}
    row::Int
    seeds::Vector{Int}
    delta::D
end

@inline function Base.getindex(z::ShiftedRow, i::Int)
    return _shift(z.values[i, z.row], z.delta, z.seeds[i])
end

@inline function _shift(v, delta, seed)
    return iszero(seed) ? convert(eltype(delta), v) : v + delta[seed]
end

@inline function _shifted_row(values, r, seeds::Vector{Int}, delta)
    return ShiftedRow(values, r, seeds, delta)
end

@inline function _shifted_row(values, r, ::Val{S}, delta) where {S}
    return ntuple(i -> _shift(values[i, r], delta, S[i]), Val(length(S)))
end

function _shared_residual(f, params, values, seeds)
    return function (y, delta)
        @inbounds @simd for r in eachindex(y)
            y[r] = f(_shifted_row(values, r, seeds, delta), params[r])
        end
        return
    end
end

function _prepared_jacobian(f!, y, ad, delta, partials)
    prep = DI.prepare_jacobian(f!, y, ad, delta)
    return () -> DI.jacobian!(f!, y, partials, prep, ad, delta)
end

# Output r is one term instance. Its derivative in direction j is the
# derivative with respect to the j-th active local slot of that instance.
function _shared_callback(k, backend, active)
    seeds = zeros(Int, length(k.x))
    for (j, i) in enumerate(active)
        seeds[i] = j
    end
    values = similar(k.columns, Float64)
    # Specialize small templates without compiling a tuple for every slot
    # in an arbitrarily wide expression.
    pattern = length(seeds) <= 16 ? Val(Tuple(seeds)) : seeds
    residual! = _shared_residual(k.f, k.params, values, pattern)
    delta, y = zeros(length(active)), zeros(length(k.rows))
    ad = DI.threshold_batchsize(backend, length(delta))
    partials = zeros(length(y), length(delta))
    evaluate! = Ref{Union{Nothing,Function}}(nothing)
    return function (J, x)
        for i in eachindex(values)
            values[i] = x[k.columns[i]]
        end
        if evaluate![] === nothing
            evaluate![] = _prepared_jacobian(residual!, y, ad, delta, partials)
        end
        evaluate![]()
        for (j, i) in enumerate(active), r in eachindex(y)
            J[k.jac_slots[i, r]] += partials[r, j]
        end
        return
    end
end

function (strategy::SharedSeeds)(kernels, rows, coordinates, range)
    base = zeros(length(range))
    offset = first(range) - 1
    callbacks = Function[]
    for k in kernels
        active = findall(isnothing, k.affine)
        for (i, coefficient) in enumerate(k.affine)
            if coefficient !== nothing
                for slot in view(k.jac_slots, i, :)
                    base[slot-offset] += coefficient
                end
            end
        end
        if !isempty(active)
            push!(callbacks, _shared_callback(k, strategy.backend, active))
        end
    end
    return function (J, x)
        copyto!(J, first(range), base, 1, length(base))
        for callback in callbacks
            callback(J, x)
        end
        return
    end
end
