mutable struct ArrayJacobian{B,A,M}
    block::B
    backend::A
    values::M
    slots::UnitRange{Int}
    prep::Any
end

function _array_jacobian!(coordinates, b, rows, ad)
    first_slot = length(coordinates) + 1
    for col in b.columns, row in rows
        push!(coordinates, (row, col))
    end
    values = zeros(length(rows), length(b.columns))
    return ArrayJacobian(b, ad, values, first_slot:length(coordinates), nothing)
end

function _array_jacobian!(coordinates, b, rows, ad::DI.AutoSparse)
    first_slot = length(coordinates) + 1
    detector = ADTypes.sparsity_detector(ad)
    pattern = if isempty(rows) || isempty(b.x)
        SparseArrays.spzeros(Bool, length(rows), length(b.x))
    else
        # Known patterns can check the output shape without evaluating the
        # primal at zero, which may be outside the operator's domain.
        residual!(y, x) = copyto!(y, b.f(x))
        SparseArrays.sparse(
            ADTypes.jacobian_sparsity(
                residual!,
                b.output_direction,
                b.x,
                detector,
            ),
        )
    end
    if size(pattern) != (length(rows), length(b.x))
        throw(
            DimensionMismatch(
                "Jacobian sparsity does not match the array block",
            ),
        )
    end
    # Keep one structural pattern for both MOI coordinates and DI decompression.
    pattern = SparseArrays.dropzeros!(copy(pattern))
    for j in axes(pattern, 2), k in SparseArrays.nzrange(pattern, j)
        i = SparseArrays.rowvals(pattern)[k]
        push!(coordinates, (rows[i], b.columns[j]))
    end
    backend = DI.AutoSparse(
        ADTypes.dense_ad(ad);
        sparsity_detector = ADTypes.KnownJacobianSparsityDetector(pattern),
        coloring_algorithm = ADTypes.coloring_algorithm(ad),
    )
    return ArrayJacobian(
        b,
        backend,
        similar(pattern, Float64),
        first_slot:length(coordinates),
        nothing,
    )
end

_entries(A::Matrix) = vec(A)
_entries(A::SparseArrays.SparseMatrixCSC) = SparseArrays.nonzeros(A)

function _eval_array_jacobian!(J, jac, x)
    if isempty(jac.slots)
        return
    end
    b = jac.block
    _gather_block!(b.x, b.columns, x)
    if isnothing(jac.prep)
        jac.prep = DI.prepare_jacobian(b.f, jac.backend, b.x)
    end
    DI.jacobian!(b.f, jac.values, jac.prep, jac.backend, b.x)
    copyto!(view(J, jac.slots), _entries(jac.values))
    return
end
