module TestDIArrays

using JuMP
using Test
import ArrayDiff
import DifferentiationInterface as DI
import ForwardDiff
import GenOpt
import LinearAlgebra
import ReverseDiff

# Only defined on matrices, including matrices with dual-valued elements.
_square(X::AbstractMatrix) = X .^ 2

@testset "Whole-array derivatives in solver column order" begin
    src = Model()
    @variable(src, X[1:2, 1:2], container = ArrayDiff.ArrayOfVariables)
    A = [2.0 0.1; -0.5 1.5]
    R = A * X .+ X .^ 2
    @objective(src, Max, sum(R))
    src_model = backend(src)
    attr =
        MOI.ObjectiveFunction{MOI.get(src_model, MOI.ObjectiveFunctionType())}()
    obj = MOI.get(src_model, attr)
    residual = JuMP.moi_function(R)
    first_column = [X[i, 1] for i in 1:2]
    family = @constraint(
        src,
        [i in 1:2],
        first_column[i]^2 <= 0,
        container = GenOpt.ConstraintGroup
    )
    idx = index(family.constraint)
    for ad in (DI.AutoForwardDiff(), DI.AutoReverseDiff())
        mode = ArrayDiff.DifferentiationBackend(ad)
        m = MOI.Nonlinear.model(mode)
        vars = MOI.add_variables(m, 4)
        MOI.set(m, MOI.ObjectiveSense(), MOI.MAX_SENSE)
        MOI.set(m, attr, obj)
        MOI.add_constraint(m, residual, MOI.Zeros(4))
        op = ArrayDiff.UserDefinedArrayOperator(:square_matrix; arity = 1)
        @test MOI.supports(m, op)
        MOI.set(m, op, _square)
        sq = ArrayDiff.ArrayNonlinearFunction{2}(
            :square_matrix,
            Any[JuMP.moi_function(X)],
            (2, 2),
            false,
        )
        MOI.add_constraint(
            m,
            MOI.ScalarNonlinearFunction(:sum, Any[sq]),
            MOI.GreaterThan(0.0),
        )
        # Mix a scalar group into the same evaluator.
        MOI.add_constraint(
            m,
            MOI.get(src_model, MOI.ConstraintFunction(), idx),
            MOI.Nonpositives(2),
        )
        e = MOI.Nonlinear.Evaluator(m, mode, reverse(vars))
        @test :Hess ∉ MOI.features_available(e)
        MOI.initialize(e, [:Grad, :JacVec])
        for x in ([0.0, 0.5, -1.0, -0.5], [1.0, -2.0, 3.0, -4.0])
            z = reverse(x)
            Z = reshape(z, 2, 2)
            r = A * Z .+ Z .^ 2
            D =
                kron(Matrix{Float64}(LinearAlgebra.I, 2, 2), A) +
                LinearAlgebra.Diagonal(2 .* z)
            J = reverse(
                vcat(D, transpose(2 .* z), [2z[1] 0 0 0; 0 2z[2] 0 0]);
                dims = 2,
            )
            values = fill(NaN, 7)
            MOI.eval_constraint(e, values, x)
            @test values ≈ vcat(vec(r), sum(abs2, Z), z[1:2] .^ 2)
            @test MOI.eval_objective(e, x) ≈ -sum(r)
            g = fill(NaN, 4)
            MOI.eval_objective_gradient(e, g, x)
            @test g ≈ -reverse(D' * ones(4))
            v = [3.0, -2.0, 4.0, 1.0]
            w = collect(1.0:7.0)
            MOI.eval_constraint_jacobian_product(e, values, x, v)
            @test values ≈ J * v
            MOI.eval_constraint_jacobian_transpose_product(e, g, x, w)
            @test g ≈ J' * w
        end
    end
end

@testset "A full matrix block preserves its native storage" begin
    mode = ArrayDiff.DifferentiationBackend(DI.AutoForwardDiff())
    m = MOI.Nonlinear.model(mode)
    vars = MOI.add_variables(m, 4)
    matrix_loss(X::Matrix) = sum(abs2, X)
    attr = ArrayDiff.UserDefinedArrayOperator(:matrix_loss; arity = 1)
    MOI.set(m, attr, matrix_loss)
    obj = MOI.ScalarNonlinearFunction(:matrix_loss, Any[reshape(vars, 2, 2)])
    MOI.set(m, MOI.ObjectiveFunction{typeof(obj)}(), obj)
    MOI.set(m, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    e = MOI.Nonlinear.Evaluator(m, mode, vars)
    MOI.initialize(e, [:Grad])
    x = [0.2, -3.0, 7.0, 1.5]
    g = zeros(4)
    MOI.eval_objective_gradient(e, g, x)
    @test g ≈ 2 .* x
end

@testset "Constant, empty and dimension-reduced array outputs" begin
    mode = ArrayDiff.DifferentiationBackend(DI.AutoForwardDiff())
    m = MOI.Nonlinear.model(mode)
    vars = MOI.add_variables(m, 2)
    array(head, args, shape) =
        ArrayDiff.ArrayNonlinearFunction(head, Any[args...], shape, false)
    # A variable may occur in multiple positions of one variable array.
    X = reshape(vars[[2, 1, 2, 1]], 2, 2)
    reduced = array(:sum_dims, (X, [2.0]), (2, 1))
    MOI.add_constraint(m, reduced, MOI.Zeros(2))
    MOI.add_constraint(m, array(:vcat, ([3.0],), (1,)), MOI.Zeros(1))
    MOI.add_constraint(m, array(:vcat, (Float64[],), (0,)), MOI.Zeros(0))
    obj = MOI.ScalarNonlinearFunction(:sum, Any[[7.0]])
    MOI.set(m, MOI.ObjectiveFunction{typeof(obj)}(), obj)
    MOI.set(m, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    e = MOI.Nonlinear.Evaluator(m, mode, vars)
    MOI.initialize(e, [:Grad, :JacVec])
    x, g, y = [2.0, -3.0], fill(NaN, 2), fill(NaN, 3)
    MOI.eval_constraint(e, y, x)
    @test y == [-6, 4, 3]
    @test MOI.eval_objective(e, x) == 7
    MOI.eval_objective_gradient(e, g, x)
    @test g == [0, 0]
    MOI.eval_constraint_jacobian_product(e, y, x, [5.0, 7.0])
    @test y == [14, 10, 0]
    MOI.eval_constraint_jacobian_transpose_product(e, g, x, [1.0, 3.0, 9.0])
    @test g == [6, 2]
end

end
