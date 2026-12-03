module TestIpoptBackend

using Test
import ArrayDiff
import Ipopt
import MathOptInterface as MOI

function _square_minus(x, value)
    difference = MOI.ScalarNonlinearFunction(:-, Any[x, value])
    return MOI.ScalarNonlinearFunction(:^, Any[difference, 2.0])
end

function test_copy_nonlinear_model()
    mode = ArrayDiff.Mode()
    model = MOI.Nonlinear.model(mode)
    source = MOI.Utilities.Model{Float64}()
    x = MOI.add_variable(source)
    squared = _square_minus(x, 1.0)
    objective = MOI.ObjectiveFunction{typeof(squared)}()
    sense = MOI.ObjectiveSense()
    MOI.set(source, sense, MOI.MIN_SENSE)
    MOI.set(source, objective, squared)
    upper = MOI.add_constraint(source, squared, MOI.LessThan(4.0))
    lower = MOI.add_constraint(source, squared, MOI.GreaterThan(0.0))

    @test MOI.supports_incremental_interface(model)
    @test MOI.supports(model, sense)
    @test MOI.supports(model, objective)
    @test MOI.supports_constraint(model, typeof(squared), MOI.LessThan{Float64})
    index_map = MOI.copy_to(model, source)
    block = MOI.NLPBlockData(MOI.Nonlinear.Evaluator(model, mode))
    @test block.has_objective
    @test MOI.get(model, sense) == MOI.MIN_SENSE
    @test MOI.is_valid(model, index_map[upper])
    @test MOI.is_valid(model, index_map[lower])
    upper_row = MOI.Utilities.rows(model, index_map[upper])
    lower_row = MOI.Utilities.rows(model, index_map[lower])
    @test sort([upper_row, lower_row]) == [1, 2]
    @test block.constraint_bounds[upper_row] == MOI.NLPBoundsPair(-Inf, 4.0)
    @test block.constraint_bounds[lower_row] == MOI.NLPBoundsPair(0.0, Inf)

    MOI.empty!(model)
    block = MOI.NLPBlockData(MOI.Nonlinear.Evaluator(model, mode))
    @test !block.has_objective
    @test isempty(block.constraint_bounds)
    @test MOI.get(model, sense) == MOI.FEASIBILITY_SENSE
    @test !MOI.is_valid(model, index_map[upper])
    @test !MOI.is_valid(model, index_map[lower])
    @test_throws MOI.InvalidIndex MOI.Utilities.rows(model, index_map[upper])
    return
end

function test_ipopt_with_arraydiff_mode()
    model = Ipopt.Optimizer()
    MOI.set(model, MOI.Silent(), true)
    mode = ArrayDiff.Mode()
    MOI.set(model, MOI.AutomaticDifferentiationBackend(), mode)
    @test MOI.get(model, MOI.AutomaticDifferentiationBackend()) === mode

    x, y = MOI.add_variables(model, 2)
    objective = MOI.ScalarNonlinearFunction(
        :+,
        Any[_square_minus(x, 1.0), _square_minus(y, 2.0)],
    )
    MOI.set(model, MOI.ObjectiveFunction{typeof(objective)}(), objective)
    MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)

    quadratic = MOI.ScalarQuadraticFunction(
        [
            MOI.ScalarQuadraticTerm(2.0, x, x),
            MOI.ScalarQuadraticTerm(2.0, y, y),
        ],
        MOI.ScalarAffineTerm{Float64}[],
        0.0,
    )
    MOI.add_constraint(model, quadratic, MOI.LessThan(10.0))

    oracle = MOI.VectorNonlinearOracle(;
        dimension = 2,
        l = [3.0],
        u = [Inf],
        eval_f = (output, input) -> (output[1] = input[1] + input[2]),
        jacobian_structure = [(1, 1), (1, 2)],
        eval_jacobian = (values, input) -> (values .= 1.0),
        hessian_lagrangian_structure = Tuple{Int,Int}[],
        eval_hessian_lagrangian = (values, input, multipliers) -> nothing,
    )
    MOI.add_constraint(model, MOI.VectorOfVariables([x, y]), oracle)

    MOI.optimize!(model)
    @test MOI.get(model, MOI.TerminationStatus()) == MOI.LOCALLY_SOLVED
    @test MOI.get(model, MOI.VariablePrimal(), x) ≈ 1.0 atol = 1e-4
    @test MOI.get(model, MOI.VariablePrimal(), y) ≈ 2.0 atol = 1e-4
    @test MOI.get(model, MOI.ObjectiveValue()) ≈ 0.0 atol = 1e-8
    return
end

@testset "Copy nonlinear model" begin
    test_copy_nonlinear_model()
end

test_ipopt_with_arraydiff_mode()

end  # module
