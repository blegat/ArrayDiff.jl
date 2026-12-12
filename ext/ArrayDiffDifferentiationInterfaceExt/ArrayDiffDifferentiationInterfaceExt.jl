# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module ArrayDiffDifferentiationInterfaceExt

import DifferentiationInterface as DI
import ArrayDiff
import GenOpt
import MathOptInterface as MOI

function ArrayDiff.DifferentiationBackend(
    ad::DI.AbstractADType;
    hessian_backend = ADTypes.dense_ad(ad),
    array_jacobian_backend = ad,
)
    gradient = ADTypes.dense_ad(ad)
    jacobian = gradient isa DI.AutoForwardDiff ? SharedSeeds(gradient) : nothing
    return ArrayDiff.DifferentiationBackend(
        gradient,
        hessian_backend,
        jacobian,
        array_jacobian_backend,
    )
end

include("colored_jacobian.jl")
include("model.jl")
include("kernels.jl")
include("arrays.jl")
include("array_jacobian.jl")
include("evaluator.jl")
include("shared_jacobian.jl")

end
