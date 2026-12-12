# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

import ADTypes
import SparseArrays
import SparseMatrixColorings as SMC

struct ColoringStrategy{F,R,A}
    forward::F
    reverse::R
    algorithm::A
end

function ArrayDiff.DifferentiationBackend(
    forward::DI.AbstractADType,
    reverse::DI.AbstractADType;
    hessian_backend = forward,
    array_jacobian_backend = forward,
    coloring_algorithm = SMC.GreedyColoringAlgorithm(),
)
    if !Bool(DI.pushforward_performance(forward)) ||
       Bool(DI.pushforward_performance(reverse))
        throw(
            ArgumentError(
                "Expected a forward backend followed by a reverse backend",
            ),
        )
    end
    if !DI.check_inplace(forward) || !DI.check_inplace(reverse)
        throw(
            ArgumentError(
                "Colored Jacobians require in-place residual support",
            ),
        )
    end
    strategy = ColoringStrategy(forward, reverse, coloring_algorithm)
    return ArrayDiff.DifferentiationBackend(
        forward,
        hessian_backend,
        strategy,
        array_jacobian_backend,
    )
end

# Index local variables directly in the family's active input vector.
struct RowVariables{V}
    x::V
    columns::Matrix{Int}
    row::Int
end

function Base.getindex(v::RowVariables, i::Int)
    return v.x[v.columns[i, v.row]]
end

function _add_term!(y, x, term)
    for (i, row) in enumerate(term.rows)
        local_x = RowVariables(x, term.columns, i)
        y[row] += term.f(local_x, term.params[i])
    end
    return
end

struct FamilyResidual{T}
    terms::T
end

function (residual!::FamilyResidual)(y, x)
    fill!(y, zero(eltype(y)))
    for term in residual!.terms
        _add_term!(y, x, term)
    end
    return
end

mutable struct FamilyJacobian{F,B} <: Function
    residual!::F
    backend::B
    columns::Vector{Int}
    slots::Vector{Int}
    x::Vector{Float64}
    y::Vector{Float64}
    jacobian::SparseArrays.SparseMatrixCSC{Float64,Int}
    prep::Any
end

function (strategy::ColoringStrategy)(kernels, rows, coordinates, range)
    coords = view(coordinates, range)
    columns = sort!(unique(last.(coords)))
    index = Dict(c => i for (i, c) in enumerate(columns))
    offset = first(rows) - 1
    # The CSC values map decompressed entries back to MOI's ordering.
    slots = SparseArrays.sparse(
        [r - offset for (r, _) in coords],
        [index[c] for (_, c) in coords],
        collect(range),
        length(rows),
        length(columns),
    )
    col_colors = ADTypes.column_coloring(slots, strategy.algorithm)
    row_colors = ADTypes.row_coloring(slots, strategy.algorithm)
    if maximum(col_colors) <= maximum(row_colors)
        dense = strategy.forward
        coloring = SMC.ConstantColoringAlgorithm{:column}(
            slots,
            convert(Vector{Int}, col_colors),
        )
    else
        dense = strategy.reverse
        coloring = SMC.ConstantColoringAlgorithm{:row}(
            slots,
            convert(Vector{Int}, row_colors),
        )
    end
    backend = DI.AutoSparse(
        dense;
        sparsity_detector = ADTypes.KnownJacobianSparsityDetector(slots),
        coloring_algorithm = coloring,
    )
    terms = map(kernels) do k
        return (;
            k.f,
            k.params,
            rows = k.rows .- offset,
            columns = map(c -> index[c], k.columns),
        )
    end
    return FamilyJacobian(
        FamilyResidual(terms),
        backend,
        columns,
        SparseArrays.nonzeros(slots),
        zeros(length(columns)),
        zeros(length(rows)),
        similar(slots, Float64),
        nothing,
    )
end

function (g::FamilyJacobian)(J, x)
    for (i, col) in enumerate(g.columns)
        g.x[i] = x[col]
    end
    if isnothing(g.prep)
        g.prep = DI.prepare_jacobian(g.residual!, g.y, g.backend, g.x)
    end
    DI.jacobian!(g.residual!, g.y, g.jacobian, g.prep, g.backend, g.x)
    for (i, slot) in enumerate(g.slots)
        J[slot] = SparseArrays.nonzeros(g.jacobian)[i]
    end
    return
end
