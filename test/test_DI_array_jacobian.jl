module TestDIArrayJacobian

using JuMP
using Test
import ADTypes
import ArrayDiff
import DifferentiationInterface as DI
import ForwardDiff
import Ipopt
import LinearAlgebra
import NLopt
import SparseArrays
import SparseConnectivityTracer
import SparseMatrixColorings as SMC

@testset "Coordinate Jacobians use fixed block patterns" begin
    src = Model()
    @variable(src, unused)
    @variable(src, X[1:2, 1:2], container = ArrayDiff.ArrayOfVariables)
    A = SparseArrays.sparse([0.0 0.0; 2.0 0.0])
    f = JuMP.moi_function(A * X .+ X .^ 2)
    I2 = Matrix{Float64}(LinearAlgebra.I, 2, 2)
    P = SparseArrays.sparse(kron(I2, [1 0; 1 1]) .!= 0)
    sparse_ad = DI.AutoSparse(
        DI.AutoForwardDiff();
        sparsity_detector = ADTypes.KnownJacobianSparsityDetector(P),
        coloring_algorithm = SMC.GreedyColoringAlgorithm(),
    )
    traced_ad = DI.AutoSparse(
        DI.AutoForwardDiff();
        sparsity_detector = SparseConnectivityTracer.TracerSparsityDetector(),
        coloring_algorithm = SMC.GreedyColoringAlgorithm(),
    )
    for ad in (DI.AutoForwardDiff(), sparse_ad, traced_ad)
        mode = ArrayDiff.DifferentiationBackend(ad)
        m = MOI.Nonlinear.model(mode)
        vars = MOI.add_variables(m, 5)
        MOI.add_constraint(
            m,
            MOI.ScalarNonlinearFunction(:sin, Any[first(vars)]),
            MOI.EqualTo(0.0),
        )
        MOI.add_constraint(m, f, MOI.Zeros(4))
        e = MOI.Nonlinear.Evaluator(m, mode, reverse(vars))
        MOI.initialize(e, [:Jac])
        coords = copy(MOI.jacobian_structure(e))
        @test length(coords) == (ad isa DI.AutoSparse ? 7 : 17)
        @test length(unique(coords)) == length(coords)
        @test (1, 5) in coords
        vals = fill(NaN, length(coords))
        for x in (zeros(5), [3.0, 1.0, -2.0, 4.0, 7.0])
            MOI.eval_constraint_jacobian(e, vals, x)
            J = zeros(5, 5)
            for ((i, j), v) in zip(coords, vals)
                J[i, j] = v
            end
            D = kron(I2, A) + LinearAlgebra.Diagonal(2 .* reverse(x[1:4]))
            @test J[2:5, 1:4] ≈ reverse(D; dims = 2)
            @test J[1, :] ≈ [0, 0, 0, 0, cos(x[5])]
            @test iszero(J[2:5, 5])
        end
        MOI.initialize(e, [:JacVec])
        MOI.initialize(e, [:Jac])
        @test MOI.jacobian_structure(e) == coords
    end
end

@testset "A known pattern can be initialized before a feasible point exists" begin
    pattern = SparseArrays.spdiagm(0 => trues(2))
    ad = DI.AutoSparse(
        DI.AutoForwardDiff();
        sparsity_detector = ADTypes.KnownJacobianSparsityDetector(pattern),
        coloring_algorithm = SMC.GreedyColoringAlgorithm(),
    )
    mode = ArrayDiff.DifferentiationBackend(
        DI.AutoForwardDiff();
        array_jacobian_backend = ad,
    )
    m = MOI.Nonlinear.model(mode)
    vars = MOI.add_variables(m, 2)
    function positive_log(x)
        if any(t -> t <= 0, x)
            throw(DomainError(x))
        end
        return log.(x)
    end
    attr = ArrayDiff.UserDefinedArrayOperator(:positive_log; arity = 1)
    MOI.set(m, attr, positive_log)
    f = ArrayDiff.ArrayNonlinearFunction(:positive_log, Any[vars], (2,), false)
    MOI.add_constraint(m, f, MOI.Nonnegatives(2))
    e = MOI.Nonlinear.Evaluator(m, mode, vars)
    MOI.initialize(e, [:Jac])
    @test MOI.jacobian_structure(e) == [(1, 1), (2, 2)]
    J = fill(NaN, 2)
    MOI.eval_constraint_jacobian(e, J, [1.0, 2.0])
    @test J ≈ [1, 0.5]
end

@testset "MOI primal evaluation with registered matrix operations" begin
    vars = reshape(MOI.VariableIndex.(1:4), 2, 2)
    for m in (
        ArrayDiff.Model(),
        MOI.Nonlinear.model(
            ArrayDiff.DifferentiationBackend(DI.AutoForwardDiff()),
        ),
    )
        double(X::AbstractMatrix) = 2 .* X
        plus(X::AbstractMatrix, Y::AbstractMatrix) = X + Y
        for (f, name, args) in
            ((double, :double, Any[vars]), (plus, :plus, Any[vars, vars]))
            attr =
                ArrayDiff.UserDefinedArrayOperator(name; arity = length(args))
            MOI.set(m, attr, f)
            @test MOI.get(m, attr) === f
            expr = ArrayDiff.ArrayNonlinearFunction(name, args, (2, 2), false)
            @test MOI.Utilities.eval_variables(v -> v.value, m, expr) ==
                  [2, 4, 6, 8]
        end
        bad =
            ArrayDiff.ArrayNonlinearFunction(:missing, Any[vars], (2, 2), false)
        @test_throws MOI.UnsupportedNonlinearOperator MOI.Utilities.eval_variables(
            v -> v.value,
            m,
            bad,
        )
    end
end

@testset "JuMP array constraints with Ipopt and NLopt SLSQP" begin
    for optimizer in (Ipopt.Optimizer, NLopt.Optimizer)
        m = Model(optimizer)
        mode = ArrayDiff.DifferentiationBackend(DI.AutoForwardDiff())
        set_attribute(m, MOI.AutomaticDifferentiationBackend(), mode)
        if optimizer == NLopt.Optimizer
            set_attribute(m, "algorithm", :LD_SLSQP)
            set_attribute(m, "xtol_rel", 1e-10)
        else
            set_silent(m)
        end
        @variable(m, x[1:2], container = ArrayDiff.ArrayOfVariables)
        A = [1.0 1.0; 1.0 -1.0]
        c = @constraint(m, A * x .- [3.0, -1.0] in MOI.Zeros(2))
        @objective(m, Min, sum(x .^ 2))
        optimize!(m)
        @test is_solved_and_feasible(m)
        @test value.(x) ≈ [1, 2] atol = 1e-7
        @test objective_value(m) ≈ 5 atol = 1e-7
        if optimizer == NLopt.Optimizer
            # NLopt reads the constraint primal using eval_variables.
            @test MOI.get(unsafe_backend(m), MOI.ConstraintPrimal(), index(c)) ≈
                  zeros(2) atol = 1e-7
        end
    end
end

end
