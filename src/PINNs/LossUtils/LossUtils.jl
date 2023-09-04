module LossUtils

using Gridap
using FillArrays
using ChainRulesCore
using ForwardDiff
using ReverseDiff
using Mabla.Helpers: MablaType
using Mabla.TrainableModelSpaces

export AbstractLoss
export GenericLoss
export WeakResidualOperator
export HybridWeakStrongResidualOperator

include("WeakResidualOperators.jl")
include("LossFunctionals.jl")

end # module
