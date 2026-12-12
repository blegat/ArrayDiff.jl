module TestArrayDiff

using Test
import LinearAlgebra
import SparseArrays

import MathOptInterface as MOI
const Nonlinear = MOI.Nonlinear

import ArrayDiff
import GenOpt

function runtests()
    for name in names(@__MODULE__; all = true)
        if startswith("$(name)", "test_")
            @testset "$(name)" begin
                getfield(@__MODULE__, name)()
            end
        end
    end
    return
end

function test_objective_dot_univariate()
    model = ArrayDiff.Model()
    x = MOI.VariableIndex(1)
    ArrayDiff.set_objective(model, :(dot([$x], [$x])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x])
    MOI.initialize(evaluator, [:Grad, :Hess])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 1, 0, 1, 0]
    @test sizes.size_offset == [2, 1, 0, 0, 0]
    @test sizes.size == [1, 1]
    @test sizes.storage_offset == [0, 1, 2, 3, 4, 5]
    xv = [1.2]
    @test MOI.eval_objective(evaluator, xv) == xv[1]^2
    @test 0 == @allocated MOI.eval_objective(evaluator, xv)
    g = ones(1)
    MOI.eval_objective_gradient(evaluator, g, xv)
    @test g[1] == 2xv[1]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xv)
    return
end

function test_objective_dot_univariate_and_scalar_mult()
    model = ArrayDiff.Model()
    x = MOI.VariableIndex(1)
    ArrayDiff.set_objective(model, :(2*(dot([$x], [$x]))))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 0, 0, 1, 0, 1, 0]
    @test sizes.size_offset == [2, 0, 2, 1, 0, 0, 0]
    @test sizes.size == [1, 1]
    @test sizes.storage_offset == [0, 1, 2, 3, 4, 5, 6, 7]
    xv = [1.2]
    @test MOI.eval_objective(evaluator, xv) == 2*xv[1]^2
    @test 0 == @allocated MOI.eval_objective(evaluator, xv)
    g = ones(1)
    MOI.eval_objective_gradient(evaluator, g, xv)
    @test g[1] == 4xv[1]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xv)
    return
end

function test_objective_dot_bivariate()
    model = ArrayDiff.Model()
    x = MOI.VariableIndex(1)
    y = MOI.VariableIndex(2)
    ArrayDiff.set_objective(
        model,
        :(dot([$x, $y] - [1, 2], -[1, 2] + [$x, $y])),
    )
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x, y])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0]
    @test sizes.size_offset == [7, 6, 5, 0, 0, 4, 0, 0, 3, 2, 1, 0, 0, 0, 0, 0]
    @test sizes.size == [2, 2, 2, 2, 2, 2, 2]
    @test sizes.storage_offset ==
          [0, 1, 3, 5, 6, 7, 9, 10, 11, 13, 15, 17, 18, 19, 21, 22, 23]
    xv = [5.0, -1.0]
    @test MOI.eval_objective(evaluator, xv) ≈ 25
    @test 0 == @allocated MOI.eval_objective(evaluator, xv)
    g = ones(2)
    MOI.eval_objective_gradient(evaluator, g, xv)
    @test g == 2(xv - [1, 2])
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xv)
    return
end

function test_objective_hcat_scalars()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(model, :(dot([$x1 $x3], [$x2 $x4])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 0, 0, 2, 0, 0]
    @test sizes.size_offset == [4, 2, 0, 0, 0, 0, 0]
    @test sizes.size == [1, 2, 1, 2]
    @test sizes.storage_offset == [0, 1, 3, 4, 5, 7, 8, 9]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == 14.0
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [2.0, 1.0, 4.0, 3.0]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_hcat_vectors()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(
        model,
        :(dot(hcat([$x1], [$x3]), hcat([$x2], [$x4]))),
    )
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 1, 0, 1, 0, 2, 1, 0, 1, 0]
    @test sizes.size_offset == [8, 6, 5, 0, 4, 0, 2, 1, 0, 0, 0]
    @test sizes.size == [1, 1, 1, 2, 1, 1, 1, 2]
    @test sizes.storage_offset == [0, 1, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == 14.0
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [2.0, 1.0, 4.0, 3.0]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_dot_bivariate_on_rows()
    model = ArrayDiff.Model()
    x = MOI.VariableIndex(1)
    y = MOI.VariableIndex(2)
    ArrayDiff.set_objective(model, :(dot([$x $y] - [1 2], -[1 2] + [$x $y])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x, y])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 2, 0, 0, 2, 0, 0, 2, 2, 2, 0, 0, 2, 0, 0]
    @test sizes.size_offset ==
          [14, 12, 10, 0, 0, 8, 0, 0, 6, 4, 2, 0, 0, 0, 0, 0]
    @test sizes.size == [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]
    @test sizes.storage_offset ==
          [0, 1, 3, 5, 6, 7, 9, 10, 11, 13, 15, 17, 18, 19, 21, 22, 23]
    xv = [5.0, -1.0]
    @test MOI.eval_objective(evaluator, xv) ≈ 25
    @test 0 == @allocated MOI.eval_objective(evaluator, xv)
    g = ones(2)
    MOI.eval_objective_gradient(evaluator, g, xv)
    @test g == 2(xv - [1, 2])
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xv)
    return
end

function test_objective_norm_univariate()
    model = ArrayDiff.Model()
    x = MOI.VariableIndex(1)
    ArrayDiff.set_objective(model, :(norm([$x])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 1, 0]
    @test sizes.size_offset == [1, 0, 0]
    @test sizes.size == [1]
    @test sizes.storage_offset == [0, 1, 2, 3]
    xv = [1.2]
    @test MOI.eval_objective(evaluator, xv) == abs(xv[1])
    @test 0 == @allocated MOI.eval_objective(evaluator, xv)
    g = ones(1)
    MOI.eval_objective_gradient(evaluator, g, xv)
    @test g[1] == sign(xv[1])
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xv)
    return
end

function test_objective_norm_bivariate()
    model = ArrayDiff.Model()
    x = MOI.VariableIndex(1)
    y = MOI.VariableIndex(2)
    ArrayDiff.set_objective(model, :(norm([$x, $y])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x, y])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 1, 0, 0]
    @test sizes.size_offset == [1, 0, 0, 0]
    @test sizes.size == [2]
    @test sizes.storage_offset == [0, 1, 3, 4, 5]
    xv = [3.0, 4.0]
    @test MOI.eval_objective(evaluator, xv) == 5.0
    @test 0 == @allocated MOI.eval_objective(evaluator, xv)
    g = ones(2)
    MOI.eval_objective_gradient(evaluator, g, xv)
    @test g == xv / 5.0
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xv)
    yv = [0.0, 0.0]
    @test MOI.eval_objective(evaluator, yv) == 0.0
    @test 0 == @allocated MOI.eval_objective(evaluator, yv)
    g = ones(2)
    MOI.eval_objective_gradient(evaluator, g, yv)
    @test g == [0.0, 0.0]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, yv)
    return
end

function test_objective_norm_of_row_vector()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    ArrayDiff.set_objective(model, :(norm([$x1 $x2])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 0, 0]
    @test sizes.size_offset == [2, 0, 0, 0]
    @test sizes.size == [1, 2]
    @test sizes.storage_offset == [0, 1, 3, 4, 5]
    x1 = 1.0
    x2 = 2.0
    x = [x1, x2]
    @test MOI.eval_objective(evaluator, x) == sqrt(5.0)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(2)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [1.0 / sqrt(5.0), 2.0 / sqrt(5.0)]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_norm_of_vcat_vector()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(model, :(norm(vcat($x1, $x3))))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 0, 0]
    @test sizes.size_offset == [2, 0, 0, 0]
    @test sizes.size == [2, 1]
    @test sizes.storage_offset == [0, 1, 3, 4, 5]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == sqrt(10.0)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [1.0 / sqrt(10.0), 0.0, 3.0 / sqrt(10.0), 0.0]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_norm_of_vcat_matrix()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(model, :(norm(vcat([$x1 $x3], [$x2 $x4]))))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 2, 0, 0, 2, 0, 0]
    @test sizes.size_offset == [6, 4, 2, 0, 0, 0, 0, 0]
    @test sizes.size == [1, 2, 1, 2, 2, 2]
    @test sizes.storage_offset == [0, 1, 5, 7, 8, 9, 11, 12, 13]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == sqrt(30.0)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [
        1.0 / sqrt(30.0),
        2.0 / sqrt(30.0),
        3.0 / sqrt(30.0),
        4.0 / sqrt(30.0),
    ]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_norm_of_row()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    ArrayDiff.set_objective(model, :(norm(row($x1, $x2))))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 0, 0]
    @test sizes.size_offset == [2, 0, 0, 0]
    @test sizes.size == [1, 2]
    @test sizes.storage_offset == [0, 1, 3, 4, 5]
    x1 = 1.0
    x2 = 2.0
    x = [x1, x2]
    @test MOI.eval_objective(evaluator, x) == sqrt(5.0)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(2)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [1.0 / sqrt(5.0), 2.0 / sqrt(5.0)]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_norm_of_matrix()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(model, :(norm([$x1 $x2; $x3 $x4])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 2, 0, 0, 2, 0, 0]
    @test sizes.size_offset == [6, 4, 2, 0, 0, 0, 0, 0]
    @test sizes.size == [1, 2, 1, 2, 2, 2]
    @test sizes.storage_offset == [0, 1, 5, 7, 8, 9, 11, 12, 13]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == sqrt(30.0)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [
        1.0 / sqrt(30.0),
        2.0 / sqrt(30.0),
        3.0 / sqrt(30.0),
        4.0 / sqrt(30.0),
    ]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_norm_of_matrix_with_sum()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(model, :(norm([$x1 $x2; $x3 $x4] - [1 1; 1 1])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 2, 2, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0, 0]
    @test sizes.size_offset ==
          [14, 12, 10, 8, 0, 0, 6, 0, 0, 4, 2, 0, 0, 0, 0, 0]
    @test sizes.size == [1, 2, 1, 2, 2, 2, 1, 2, 1, 2, 2, 2, 2, 2]
    @test sizes.storage_offset ==
          [0, 1, 5, 9, 11, 12, 13, 15, 16, 17, 21, 23, 24, 25, 27, 28, 29]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == sqrt(14.0)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [0.0, 1.0 / sqrt(14.0), 2.0 / sqrt(14.0), 3.0 / sqrt(14.0)]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_norm_of_product_of_matrices()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(model, :(norm([$x1 $x2; $x3 $x4] * [1 0; 0 1])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 2, 2, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0, 0]
    @test sizes.size_offset ==
          [14, 12, 10, 8, 0, 0, 6, 0, 0, 4, 2, 0, 0, 0, 0, 0]
    @test sizes.size == [1, 2, 1, 2, 2, 2, 1, 2, 1, 2, 2, 2, 2, 2]
    @test sizes.storage_offset ==
          [0, 1, 5, 9, 11, 12, 13, 15, 16, 17, 21, 23, 24, 25, 27, 28, 29]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == sqrt(30.0)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [
        1.0 / sqrt(30.0),
        2.0 / sqrt(30.0),
        3.0 / sqrt(30.0),
        4.0 / sqrt(30.0),
    ]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_norm_of_product_of_matrices_with_sum()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(
        model,
        :(norm(([$x1 $x2; $x3 $x4] + [1 1; 1 1]) * [1 0; 0 1])),
    )
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [
        0,
        2,
        2,
        2,
        2,
        0,
        0,
        2,
        0,
        0,
        2,
        2,
        0,
        0,
        2,
        0,
        0,
        2,
        2,
        0,
        0,
        2,
        0,
        0,
    ]
    @test sizes.size_offset == [
        22,
        20,
        18,
        16,
        14,
        0,
        0,
        12,
        0,
        0,
        10,
        8,
        0,
        0,
        6,
        0,
        0,
        4,
        2,
        0,
        0,
        0,
        0,
        0,
    ]
    @test sizes.size ==
          [1, 2, 1, 2, 2, 2, 1, 2, 1, 2, 2, 2, 1, 2, 1, 2, 2, 2, 2, 2, 2, 2]
    @test sizes.storage_offset == [
        0,
        1,
        5,
        9,
        13,
        15,
        16,
        17,
        19,
        20,
        21,
        25,
        27,
        28,
        29,
        31,
        32,
        33,
        37,
        39,
        40,
        41,
        43,
        44,
        45,
    ]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == sqrt(54.0)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [
        2.0 / sqrt(54.0),
        3.0 / sqrt(54.0),
        4.0 / sqrt(54.0),
        5.0 / sqrt(54.0),
    ]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_norm_of_mtx_vector_product()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(model, :(norm([$x1 $x2; $x3 $x4] * [1; 1])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 2, 2, 0, 0, 2, 0, 0, 2, 0, 0]
    @test sizes.size_offset == [10, 8, 6, 4, 0, 0, 2, 0, 0, 0, 0, 0]
    @test sizes.size == [2, 1, 1, 2, 1, 2, 2, 2, 2, 1]
    @test sizes.storage_offset ==
          [0, 1, 3, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == sqrt(58.0)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [
        3.0 / sqrt(58.0),
        3.0 / sqrt(58.0),
        7.0 / sqrt(58.0),
        7.0 / sqrt(58.0),
    ]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_univariate_operator()
    model = ArrayDiff.Model()
    x = MOI.VariableIndex(1)
    ArrayDiff.set_objective(model, :(sin($x)))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 0]
    @test sizes.size_offset == [0, 0]
    @test sizes.size == []
    @test sizes.storage_offset == [0, 1, 2]
    xv = [pi / 4]
    @test MOI.eval_objective(evaluator, xv) ≈ sqrt(2) / 2
    @test 0 == @allocated MOI.eval_objective(evaluator, xv)
    g = ones(1)
    MOI.eval_objective_gradient(evaluator, g, xv)
    @test g[1] ≈ cos(pi / 4)
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xv)
    return
end

function test_objective_broadcasted_product()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(model, :(norm([$x1, $x2] .* [$x3, $x4])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 1, 1, 0, 0, 1, 0, 0]
    @test sizes.size_offset == [3, 2, 1, 0, 0, 0, 0, 0]
    @test sizes.size == [2, 2, 2]
    @test sizes.storage_offset == [0, 1, 3, 5, 6, 7, 9, 10, 11]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) == sqrt(3.0^2 + 8.0^2)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [9.0, 32.0, 3.0, 16.0] / sqrt(3.0^2 + 8.0^2)
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_matrix_product_with_broadcast_weights()
    model = ArrayDiff.Model()
    vars = MOI.VariableIndex.(1:6)
    a, b, c, d, u, v = vars
    A = :([$a $b; $c $d])
    ArrayDiff.set_objective(model, :(sum(($A * $A) .* [$u, $v])))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), vars)
    MOI.initialize(evaluator, [:Grad])
    g = zeros(6)
    for x in (Float64[1, 2, 3, 4, 5, 6], Float64[2, -1, 4, 3, 1, -2])
        M = [x[1] x[2]; x[3] x[4]]
        weights = x[5:6]
        product = M * M
        seed = repeat(weights, 1, 2)
        dM = seed * M' + M' * seed
        @test MOI.eval_objective(evaluator, x) == sum(product .* weights)
        MOI.eval_objective_gradient(evaluator, g, x)
        @test g == [
            dM[1, 1],
            dM[1, 2],
            dM[2, 1],
            dM[2, 2],
            sum(product[1, :]),
            sum(product[2, :]),
        ]
    end
    return
end

function test_objective_broadcasted_matrix_product()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(
        model,
        :(norm([$x1 $x2; $x3 $x4] .* [$x1 $x2; $x3 $x4])),
    )
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 2, 2, 2, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0, 0]
    @test sizes.size_offset ==
          [14, 12, 10, 8, 0, 0, 6, 0, 0, 4, 2, 0, 0, 0, 0, 0]
    @test sizes.size == [1, 2, 1, 2, 2, 2, 1, 2, 1, 2, 2, 2, 2, 2]
    @test sizes.storage_offset ==
          [0, 1, 5, 9, 11, 12, 13, 15, 16, 17, 21, 23, 24, 25, 27, 28, 29]
    x1 = 1.0
    x2 = 2.0
    x3 = 3.0
    x4 = 4.0
    x = [x1, x2, x3, x4]
    @test MOI.eval_objective(evaluator, x) ==
          sqrt(1.0^2 + 4.0^2 + 9.0^2 + 16.0^2)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [
        2 * 1.0^3 / sqrt(354),
        2 * 2.0^3 / sqrt(354),
        2 * 3.0^3 / sqrt(354),
        2 * 4.0^3 / sqrt(354),
    ]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_broadcasted_tanh()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    ArrayDiff.set_objective(model, :(norm(tanh.([$x1, $x2]))))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2])
    MOI.initialize(evaluator, [:Grad])
    sizes = evaluator.backend.objective.expr.sizes
    @test sizes.ndims == [0, 1, 1, 0, 0]
    @test sizes.size_offset == [2, 1, 0, 0, 0]
    @test sizes.size == [2, 2]
    @test sizes.storage_offset == [0, 1, 3, 5, 6, 7]
    x1 = 1.0
    x2 = 2.0
    x = [x1, x2]
    @test MOI.eval_objective(evaluator, x) == sqrt(tanh(1.0)^2 + tanh(2.0)^2)
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(2)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g ≈ [
        tanh(1.0) * (1 - tanh(1.0)^2) / sqrt(tanh(1.0)^2 + tanh(2.0)^2),
        tanh(2.0) * (1 - tanh(2.0)^2) / sqrt(tanh(1.0)^2 + tanh(2.0)^2),
    ]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_broadcasted_pow_vector_1()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    ArrayDiff.set_objective(model, :(sum([$x1, $x2] .^ 1)))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2])
    MOI.initialize(evaluator, [:Grad])
    x1v = 3.0
    x2v = -4.0
    x = [x1v, x2v]
    @test MOI.eval_objective(evaluator, x) == x1v + x2v
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = zeros(2)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == ones(2)
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_broadcasted_pow_vector_2()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    ArrayDiff.set_objective(model, :(sum([$x1, $x2] .^ 2)))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2])
    MOI.initialize(evaluator, [:Grad])
    x1v = 3.0
    x2v = -4.0
    x = [x1v, x2v]
    @test MOI.eval_objective(evaluator, x) == x1v^2 + x2v^2
    @test 0 == @allocated MOI.eval_objective(evaluator, x)
    g = ones(2)
    MOI.eval_objective_gradient(evaluator, g, x)
    @test g == [2 * x1v, 2 * x2v]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, x)
    return
end

function test_objective_broadcasted_pow_matrix_with_constant()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    x3 = MOI.VariableIndex(3)
    x4 = MOI.VariableIndex(4)
    ArrayDiff.set_objective(
        model,
        :(sum(([$x1 $x2; $x3 $x4] - [1 1; 1 1]) .^ 2)),
    )
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2, x3, x4])
    MOI.initialize(evaluator, [:Grad])
    xs = [1.0, 2.0, 3.0, 4.0]
    @test MOI.eval_objective(evaluator, xs) ==
          (1-1)^2 + (2-1)^2 + (3-1)^2 + (4-1)^2
    @test 0 == @allocated MOI.eval_objective(evaluator, xs)
    g = ones(4)
    MOI.eval_objective_gradient(evaluator, g, xs)
    @test g == [2 * (1 - 1), 2 * (2 - 1), 2 * (3 - 1), 2 * (4 - 1)]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xs)
    return
end

function test_objective_broadcasted_pow_cubed()
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    ArrayDiff.set_objective(model, :(sum([$x1, $x2] .^ 3)))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2])
    MOI.initialize(evaluator, [:Grad])
    xs = [2.0, 3.0]
    @test MOI.eval_objective(evaluator, xs) ≈ 2.0^3 + 3.0^3
    @test 0 == @allocated MOI.eval_objective(evaluator, xs)
    g = ones(2)
    MOI.eval_objective_gradient(evaluator, g, xs)
    @test g ≈ [3 * 2.0^2, 3 * 3.0^2]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xs)
    return
end

function test_model_typed_default_is_float64()
    model = ArrayDiff.Model()
    @test model isa ArrayDiff.Model{Float64}
    @test model.parameters isa Vector{Float64}
    @test model.expressions isa Vector{ArrayDiff.Expression{Float64}}
    @test model.constraints isa ArrayDiff.OrderedCollections.OrderedDict{
        ArrayDiff.ConstraintIndex,
        ArrayDiff.Constraint{Float64},
    }
    return
end

function test_vector_constraints()
    x = GenOpt.ContiguousArrayOfVariables(0, (2,))
    y = MOI.VariableIndex(3)
    c = [1.0, -2.0]
    # x .^ 2 .- c
    f = ArrayDiff.ArrayNonlinearFunction{1}(
        :-,
        Any[
            ArrayDiff.ArrayNonlinearFunction{1}(:^, Any[x, 2.0], (2,), true),
            c,
        ],
        (2,),
        true,
    )
    # y .* x
    g = ArrayDiff.ArrayNonlinearFunction{1}(:*, Any[y, x], (2,), true)
    model = ArrayDiff.Model()
    @test MOI.is_empty(model)
    F = ArrayDiff.ArrayNonlinearFunction{1}
    for S in (MOI.Zeros, MOI.Nonpositives, MOI.Nonnegatives)
        @test MOI.supports_constraint(model, F, S)
    end
    @test !MOI.supports_constraint(model, F, MOI.SecondOrderCone)
    @test_throws DimensionMismatch MOI.add_constraint(model, f, MOI.Zeros(3))
    yy = MOI.ScalarNonlinearFunction(:*, Any[y, y])
    s1 = MOI.add_constraint(model, yy, MOI.LessThan(4.0))
    v1 = MOI.add_constraint(model, f, MOI.Zeros(2))
    s2 = MOI.add_constraint(
        model,
        MOI.ScalarNonlinearFunction(:+, Any[y]),
        MOI.GreaterThan(-1.0),
    )
    v2 = MOI.add_constraint(model, g, MOI.Nonpositives(2))
    v3 = MOI.add_constraint(model, g, MOI.Nonnegatives(2))
    @test !MOI.is_empty(model)
    @test MOI.is_valid(model, v1)
    @test MOI.Utilities.rows(model, s1) == 1
    @test MOI.Utilities.rows(model, v1) == 2:3
    @test MOI.Utilities.rows(model, s2) == 4
    @test MOI.Utilities.rows(model, v2) == 5:6
    @test MOI.Utilities.rows(model, v3) == 7:8
    @test_throws MOI.InvalidIndex MOI.Utilities.rows(model, typeof(v2)(10))
    bounds = MOI.Utilities.constraint_bounds(model)
    @test bounds.lower == [-Inf, 0.0, 0.0, -1.0, -Inf, -Inf, 0.0, 0.0]
    @test bounds.upper == [4.0, 0.0, 0.0, Inf, 0.0, 0.0, Inf, Inf]
    @test length(ArrayDiff.Nonlinear.constraint_dual_starts(model)) == 8
    ev = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), MOI.VariableIndex.(1:3))
    @test MOI.features_available(ev) == [:Grad, :JacVec, :ExprGraph]
    MOI.initialize(ev, [:JacVec])
    X, v = [3.0, -1.0, 2.0], [1.0, 4.0, -2.0]
    w = [1.0, 2.0, -3.0, 4.0, 5.0, -6.0, 7.0, -8.0]
    # Jacobian of the rows
    Jg = [X[3] 0.0 X[1]; 0.0 X[3] X[2]]
    J = [
        0.0 0.0 2X[3]
        2X[1] 0.0 0.0
        0.0 2X[2] 0.0
        0.0 0.0 1.0
        Jg
        Jg
    ]
    out = zeros(8)
    MOI.eval_constraint(ev, out, X)
    gX = X[3] .* X[1:2]
    @test out ≈ [X[3]^2; X[1:2] .^ 2 .- c; X[3]; gX; gX]
    MOI.eval_constraint_jacobian_product(ev, out, X, v)
    @test out ≈ J * v
    Jtw = zeros(3)
    MOI.eval_constraint_jacobian_transpose_product(ev, Jtw, X, w)
    @test Jtw ≈ J' * w
    # The cached reverse pass gives the same result with other multipliers.
    MOI.eval_constraint_jacobian_transpose_product(ev, Jtw, X, 2w)
    @test Jtw ≈ 2J' * w
    @test_throws ErrorException MOI.jacobian_structure(ev)
    @test_throws ErrorException MOI.eval_constraint_jacobian(ev, zeros(1), X)
    MOI.empty!(model)
    @test MOI.is_empty(model)
    return
end

function test_constant_residual()
    b = [3.0, -1.0]
    ev = ArrayDiff.evaluator(x -> b, 3)
    tape = ev.backend.residual.expr
    @test only(ev.model.residual.constants) === b
    @test only(tape.primals) === b
    @test isempty(tape.forward_storage)
    @test isempty(tape.partials_storage)
    @test isempty(tape.reverse_storage)
    x, v, out = ones(3), ones(3), zeros(2)
    @test ArrayDiff.residual_dimension(ev) == 2
    @test ArrayDiff.eval_residual!(ev, out, x) == b
    @test ArrayDiff.eval_residual_jprod!(ev, out, x, v) == zeros(2)
    @test ArrayDiff.eval_residual_jtprod!(ev, v, x, b) == zeros(3)
    return
end

function test_matrix_constant_adapts_to_cpu_tape()
    x, y = MOI.VariableIndex.(1:2)
    A = [1.01 2.02; 3.03 4.04]
    model = ArrayDiff.Model{Float32}()
    ArrayDiff.set_objective(model, :(sum($A * [$x, $y])))
    evaluator =
        ArrayDiff.Evaluator(model, ArrayDiff.Mode{Vector{Float32}}(), [x, y])
    MOI.initialize(evaluator, [:Grad])
    tape = evaluator.backend.objective.expr
    constant = only(
        tape.primals[i] for i in eachindex(tape.nodes) if
        tape.nodes[i].type == ArrayDiff.NODE_VALUE_BLOCK
    )
    @test only(model.objective.constants) === A
    @test constant isa Matrix{Float32}
    @test constant == Float32.(A)
    v = Float32[1, 2]
    g = zeros(Float32, 2)
    @test MOI.eval_objective(evaluator, v) ≈ sum(Float32.(A) * v)
    MOI.eval_objective_gradient(evaluator, g, v)
    @test g ≈ vec(sum(Float32.(A); dims = 1))
    return
end

function test_constant_array_operations()
    c = [0.25, -2.0]
    x = GenOpt.ContiguousArrayOfVariables(0, (2,))
    model = ArrayDiff.Model()
    ArrayDiff.set_residual!(model, :(tanh.($c) .+ $c .^ 3 .+ sum($c) .* $x))
    ev = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), MOI.VariableIndex.(1:2))
    MOI.initialize(ev, [:JacVec])
    X, v, w = [3.0, -1.0], [1.0, 4.0], [-2.0, 3.0]
    @test ArrayDiff.eval_residual!(ev, zeros(2), X) ≈
          tanh.(c) .+ c .^ 3 .+ sum(c) .* X
    @test ArrayDiff.eval_residual_jprod!(ev, zeros(2), X, v) ≈ sum(c) .* v
    @test ArrayDiff.eval_residual_jtprod!(ev, zeros(2), X, w) ≈ sum(c) .* w
    return
end

function test_scalar_product_with_zero_dimensional_constant()
    x = MOI.VariableIndex(1)
    c = fill(3.0)
    for S in (Vector{Float64}, SparseArrays.SparseVector{Float64,Int})
        mode = ArrayDiff.Mode{S}()
        model = ArrayDiff.model(mode)
        ArrayDiff.set_objective(model, :($x * $c))
        evaluator = ArrayDiff.Evaluator(model, mode, [x])
        MOI.initialize(evaluator, [:Grad])
        v = [2.0]
        g = zeros(1)
        @test MOI.eval_objective(evaluator, v) == 6.0
        MOI.eval_objective_gradient(evaluator, g, v)
        @test g == [3.0]
    end
    return
end

function test_constant_on_alternative_storage()
    mode = ArrayDiff.Mode{SparseArrays.SparseVector{Float32,Int}}()
    model = ArrayDiff.model(mode)
    A = [1 0; 3 2]
    ArrayDiff.set_residual!(model, A)
    ev = ArrayDiff.Evaluator(model, mode, MOI.VariableIndex[])
    MOI.initialize(ev, [:JacVec])
    stored = only(ev.backend.residual.expr.primals)
    @test stored isa SparseArrays.SparseMatrixCSC{Float32,Int}
    @test stored == A
    @test ArrayDiff.eval_residual!(ev, zeros(Float32, 4), Float32[]) == vec(A)
    return
end

function test_model_typed_float32_parse_value()
    model = ArrayDiff.Model{Float32}()
    x = MOI.VariableIndex(1)
    ArrayDiff.set_objective(model, :($x + 1.5))
    obj = something(model.objective)
    @test obj isa ArrayDiff.Expression{Float32}
    @test obj.values isa Vector{Float32}
    @test obj.values == Float32[1.5]
    return
end

function test_model_typed_float32_add_parameter()
    model = ArrayDiff.Model{Float32}()
    p = ArrayDiff.add_parameter(model, 2.5)
    @test p isa ArrayDiff.ParameterIndex
    @test model.parameters isa Vector{Float32}
    @test model.parameters == Float32[2.5]
    return
end

function test_model_typed_float32_add_constraint()
    model = ArrayDiff.Model{Float32}()
    x = MOI.VariableIndex(1)
    set = MOI.LessThan{Float32}(3.0f0)
    idx = ArrayDiff.add_constraint(model, :($x + 1.0), set)
    @test idx isa ArrayDiff.ConstraintIndex
    c = model.constraints[idx]
    @test c isa ArrayDiff.Constraint{Float32}
    @test c.expression isa ArrayDiff.Expression{Float32}
    @test c.expression.values == Float32[1.0]
    @test c.set === set
    return
end

function test_model_typed_float32_add_expression()
    model = ArrayDiff.Model{Float32}()
    x = MOI.VariableIndex(1)
    idx = ArrayDiff.add_expression(model, :($x * 2.0))
    @test idx isa ArrayDiff.ExpressionIndex
    e = model[idx]
    @test e isa ArrayDiff.Expression{Float32}
    @test e.values == Float32[2.0]
    return
end

function test_model_typed_bigfloat_constraint_set()
    model = ArrayDiff.Model{BigFloat}()
    x = MOI.VariableIndex(1)
    set = MOI.GreaterThan{BigFloat}(big"1.0")
    idx = ArrayDiff.add_constraint(model, :($x), set)
    c = model.constraints[idx]
    @test c isa ArrayDiff.Constraint{BigFloat}
    @test c.set === set
    return
end

function test_model_typed_float32_evaluator_runs()
    # End-to-end smoke test: parsing happens in T = Float32, AD evaluation
    # converts to Float64 internally.
    model = ArrayDiff.Model{Float32}()
    x = MOI.VariableIndex(1)
    ArrayDiff.set_objective(model, :(2 * dot([$x], [$x]) + 1.0))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x])
    @test evaluator isa ArrayDiff.Evaluator{Float32}
    MOI.initialize(evaluator, [:Grad])
    xv = [1.5]
    @test MOI.eval_objective(evaluator, xv) ≈ 2 * xv[1]^2 + 1.0
    @test 0 == @allocated MOI.eval_objective(evaluator, xv)
    g = ones(1)
    MOI.eval_objective_gradient(evaluator, g, xv)
    @test g[1] ≈ 4 * xv[1]
    @test 0 == @allocated MOI.eval_objective_gradient(evaluator, g, xv)
    return
end

function test_mode_storage_and_coloring()
    algorithm = ArrayDiff.SMC.GreedyColoringAlgorithm(
        ArrayDiff.SMC.LargestFirst();
        decompression = :substitution,
    )
    for mode in (
        ArrayDiff.Mode{Vector{Float32}}(),
        ArrayDiff.Mode{Vector{Float32}}(algorithm),
        ArrayDiff.Mode(algorithm),
    )
        model = ArrayDiff.model(mode)
        T = eltype(model.parameters)
        x = MOI.VariableIndex(1)
        ArrayDiff.set_objective(model, :($x^2))
        evaluator = ArrayDiff.Evaluator(model, mode, [x])
        MOI.initialize(evaluator, [:Grad])
        @test evaluator.backend.coloring_algorithm === mode.coloring_algorithm
        @test evaluator.backend.last_x isa Vector{T}
        @test evaluator.backend.objective.expr.forward_storage isa Vector{T}
        @test MOI.eval_objective(evaluator, T[3]) == T(9)
        g = zeros(T, 1)
        MOI.eval_objective_gradient(evaluator, g, T[3])
        @test g == T[6]
    end
    return
end

function test_array_jacobian_products()
    mode = ArrayDiff.Mode()
    x = MOI.VariableIndex.(1:4)
    a, b = x
    A = GenOpt.ContiguousArrayOfVariables(0, (2, 2))
    B = [1.0 -3.0; 2.0 0.5]
    c = 2:3
    tensor = GenOpt.ContiguousArrayOfVariables(0, (2, 1, 2))
    weights = reshape([0.5, -2.0], 1, 1, 2)
    col = :([2.0, -0.5])
    row = :([1.0 2.0])
    # Check the two public products against each other and an independent
    # directional finite difference. Use nonsymmetric matrices and seeds.
    for expr in (
        :($A * $A),
        :(($B * $A) * $B),
        :(hcat($c, [$a, $b])),
        :(dot($c, [$a, $b])),
        :($tensor .* $weights),
        :(($A .+ $col) .* ($row .- $A) ./ ($A .+ 0.5)),
        :(tanh.($A .^ 2) .+ sin.($A .^ 3) .- $A .^ 1),
        ArrayDiff.ArrayNonlinearFunction(
            :sum_dims,
            Any[A, [1.0]],
            (1, 2),
            false,
        ),
        :([dot([$a, $b], [$b, $a]) norm([$a, $b]); sum($A) atan($a, $b)]),
        :(hcat([$a, $b], [$b, $a])),
    )
        model = ArrayDiff.model(mode)
        ArrayDiff.set_residual!(model, expr)
        ev = ArrayDiff.Evaluator(model, mode, x)
        MOI.initialize(ev, [:JacVec])
        X = [0.2, 0.7, 1.0, -0.1]
        v = [0.4, -0.5, 0.3, 0.6]
        m = ArrayDiff.residual_dimension(ev)
        jv = ArrayDiff.eval_residual_jprod!(ev, zeros(m), X, v)
        h = 1e-6
        plus = ArrayDiff.eval_residual!(ev, zeros(m), X .+ h .* v)
        minus = ArrayDiff.eval_residual!(ev, zeros(m), X .- h .* v)
        @test jv ≈ (plus - minus) / (2h)
        w = [(-1.0)^i * i for i in 1:m]
        jtw = ArrayDiff.eval_residual_jtprod!(ev, zeros(4), X, w)
        @test LinearAlgebra.dot(w, jv) ≈ LinearAlgebra.dot(jtw, v)
    end
    return
end

function test_constraint_jvp_cache_and_branches()
    model = ArrayDiff.Model()
    x, y = MOI.VariableIndex.(1:2)
    p = ArrayDiff.add_parameter(model, 3.0)
    e = ArrayDiff.add_expression(model, :($p * $x^2))
    ArrayDiff.set_objective(model, :($e * $y))
    ArrayDiff.add_constraint(
        model,
        :(ifelse($x < 0 && $y > 0, $e, sqrt($x))),
        MOI.LessThan(1.0),
    )
    ArrayDiff.add_constraint(
        model,
        :(ifelse($x > 0 || $y < 0, $y, $e)),
        MOI.LessThan(1.0),
    )
    ArrayDiff.set_residual!(model, :([$e, $x^2]))
    ev = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x, y])
    MOI.initialize(ev, [:Grad, :JacVec])
    X, v = [-2.0, 1.0], [0.5, -0.25]
    g, jv = zeros(2), zeros(2)
    MOI.eval_objective_gradient(ev, g, X)
    @test g == [-12, 12]
    MOI.eval_constraint_jacobian_product(ev, jv, X, v)
    @test jv == [-6, -6]
    for Z in (X, [2.0, 1.0])
        ArrayDiff.eval_residual_jprod!(ev, jv, Z, v)
        @test jv == [3Z[1], Z[1]]
        MOI.eval_objective_gradient(ev, g, X)
        @test g == [-12, 12]
        MOI.eval_constraint_jacobian_transpose_product(ev, g, X, v)
        @test g == [-3, 0]
    end
    return
end

function test_residual_with_subexpression()
    # Residual references a subexpression `e = x1 * x2`, so the evaluator's
    # subexpression-iteration loops in `_forward_pass_residual!` and
    # `eval_residual_jprod!` are exercised.
    model = ArrayDiff.Model()
    x1 = MOI.VariableIndex(1)
    x2 = MOI.VariableIndex(2)
    e = ArrayDiff.add_expression(model, :($x1 * $x2))
    # F = [x1 + e, x2 - e]
    ArrayDiff.set_residual!(model, :([$x1 + $e, $x2 - $e]))
    evaluator = ArrayDiff.Evaluator(model, ArrayDiff.Mode(), [x1, x2])
    MOI.initialize(evaluator, [:Grad, :Jac, :JacVec])
    @test ArrayDiff.residual_dimension(evaluator) == 2
    x = [3.0, 4.0]
    # e = 12, F = [3 + 12, 4 - 12] = [15, -8]
    F = zeros(2)
    ArrayDiff.eval_residual!(evaluator, F, x)
    @test F == [15.0, -8.0]
    @test 0 == @allocated ArrayDiff.eval_residual!(evaluator, F, x)
    # J = [1+x2  x1 ; -x2  1-x1] = [5 3 ; -4 -2]
    Jtv = zeros(2)
    v_ones = [1.0, 1.0]
    ArrayDiff.eval_residual_jtprod!(evaluator, Jtv, x, v_ones)
    @test Jtv == [1.0, 1.0]
    @test 0 ==
          @allocated ArrayDiff.eval_residual_jtprod!(evaluator, Jtv, x, v_ones)
    Jv = zeros(2)
    v_e1 = [1.0, 0.0]
    ArrayDiff.eval_residual_jprod!(evaluator, Jv, x, v_e1)
    @test Jv == [5.0, -4.0]
    @test 0 == @allocated ArrayDiff.eval_residual_jprod!(evaluator, Jv, x, v_e1)
    v_e2 = [0.0, 1.0]
    ArrayDiff.eval_residual_jprod!(evaluator, Jv, x, v_e2)
    @test Jv == [3.0, -2.0]
    @test 0 == @allocated ArrayDiff.eval_residual_jprod!(evaluator, Jv, x, v_e2)
    return
end

end  # module

TestArrayDiff.runtests()
