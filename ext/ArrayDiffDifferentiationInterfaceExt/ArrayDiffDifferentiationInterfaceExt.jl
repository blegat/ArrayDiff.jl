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
    hessian_backend = ad,
)
    jacobian = ad isa DI.AutoForwardDiff ? SharedSeeds(ad) : nothing
    return ArrayDiff.DifferentiationBackend(ad, hessian_backend, jacobian)
end

include("colored_jacobian.jl")
include("model.jl")
include("kernels.jl")
include("arrays.jl")
include("evaluator.jl")
include("shared_jacobian.jl")

end
