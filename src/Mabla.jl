module Mabla

using Gridap
using Flux
using Optim
using LineSearches
using ParameterSchedulers
using FillArrays
using Optimisers
using Distributions
using Plots
using ForwardDiff, ReverseDiff
using ChainRules, ChainRulesCore
using DiffResults
using UnicodePlots
using Combinatorics
using FiniteDifferences
using LinearAlgebra
using StaticArrays

include("InverseProblems/InverseProblems.jl")

# FENNs related

# it seems like we need to follow a hierarchy of which is exported first
# or else write all the exports and imports on the top and include files down
include("FENNs/MablaTypes.jl")
export MablaType

include("FENNs/MonteCarloQuadratures.jl")
export MonteCarloQuadrature
export montecarlo

include("FENNs/FluxNNUtils.jl")
export PolynomialFeatures
export buildFFNN
export FluxFFNN

include("FENNs/NNParamMap.jl")
export NNParamMap
export FluxNNParamMap

include("FENNs/GlobalNNSpaces.jl")
export GenericGlobalRefNN
export SingleFieldGlobalNNSpace

include("FENNs/ReferenceNNEs.jl")
export ReferenceNNE

include("FENNs/TrainableModels.jl")
export FluxModel
export GradientFluxModel
export HessianFluxNNField

include("FENNs/NNSpaces.jl")
export NNSpace
export CellWiseNNFunction

include("FENNs/TrainableModelCellFields.jl")
export TrainableModelCellField

include("FENNs/WeakResidualOperators.jl")
export WeakResidualOperator

include("FENNs/LossFunctionals.jl")
export GenericPINNLoss
export NNLoss

end
