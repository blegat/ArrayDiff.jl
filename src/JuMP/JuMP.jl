# JuMP extension

import JuMP

const AbstractJuMPArray = GenOpt.AbstractJuMPArray
const AbstractJuMPVector = GenOpt.AbstractJuMPVector
const AbstractJuMPMatrix = GenOpt.AbstractJuMPMatrix
const ArrayOfVariables = GenOpt.ArrayOfVariables
const MatrixOfVariables{T} = ArrayOfVariables{T,2}

include("nlp_expr.jl")
include("operators.jl")
include("print.jl")
include("moi_bridge.jl")
