module Mabla

using Gridap
using Flux
using Optim
using LineSearches
using ParameterSchedulers
using FillArrays
using Optimisers
using Distributions
using ForwardDiff, ReverseDiff
using ChainRules, ChainRulesCore
using DiffResults
using Combinatorics
using FiniteDifferences
using LinearAlgebra
using StaticArrays

include("InverseProblems/InverseProblems.jl")

# FENNs related

# it seems like we need to follow a hierarchy of which is exported first
# or else write all the exports and imports on the top and include files down
include("FENNs/Helpers.jl")
export MablaType

include("FENNs/MonteCarloQuadratures.jl")
export MonteCarloQuadrature
export montecarlo

include("FENNs/NNUtils.jl")
export NNBuildingBlocks

include("FENNs/FluxNNUtils.jl")
export PolynomialFeatures
export buildFFNN
export FluxFFNN
export get_params
export FluxNNBuildingBlocks
export NNBuildingBlocks

include("FENNs/LuxNNUtils.jl")
export LuxFFNN
export get_params
export buildFFNN
export LuxNNBuildingBlocks
export NNBuildingBlocks

include("FENNs/NNParamMap.jl")
export NNParamMap
export FluxNNParamMap

include("FENNs/GlobalNNSpaces.jl")
export GenericGlobalRefNNModel
export SingleFieldGlobalNNSpace

include("FENNs/ReferenceNNEs.jl")
export ReferenceNNE

include("FENNs/TrainableModels.jl")
export NNField
export GradientNNField
export HessianNNField
export num_params
export get_params
export update_field!

include("FENNs/LuxNNField.jl")
export LuxNNField

include("FENNs/FluxNNField.jl")
export FluxNNField

include("FENNs/NNSpaces.jl")
export NNSpace
export CellWiseNNFunction

include("FENNs/TrainableModelCellFields.jl")
export TrainableModelCellField

include("FENNs/WeakResidualOperators.jl")
export WeakResidualOperator
export HybridWeakStrongResidualOperator

include("FENNs/LossFunctionals.jl")
export GenericPINNLoss
export NNLoss
export WeakResidualLoss
export GenericLoss
export HybridWeakStrongResidualLoss

include("FENNs/OptimizationUtils.jl")
export GenericOptimizer
export GenericLoss
export OptimizationProblem
export ReverseDiffJL
export GradientFunction
export rebuild
export OptimizationOptions
export OptimizationTrace
export optimize!
export OptimizationResults
export minima
export minimizer
export FluxJL
export OptimJL

include("FENNs/GenericUtils.jl")
export normdiff
export LossComplex
export optname
export num_callbacks
export get_opt_type
export get_opt_order
export get_opt_pkg_identifier
export get_opt_type


end
