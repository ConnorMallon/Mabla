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
include("FENNs/MonteCarloQuadratures.jl")
export MonteCarloQuadrature
export montecarlo

include("FENNs/NNParamMap.jl")
export FluxNNParamMap

include("FENNs/ReferenceNNEs.jl")
export ReferenceNNE
export PolynomialFeatures
export buildFluxNN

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

include("FENNs/MablaTypes.jl")

include("FENNs/LossFunctionals.jl")
export GenericPINNLoss
export NNLoss

include("FENNs/TestingTools.jl")
export normdiff
export AnalyticalExactDiriAuxFuncs
export ScalarValuedNNFunction
export ComputationalDomain
export QuadratureComplex
export EnergyApproxResultsDiriEnforced
export ApproximationResultsWithBCsLosses
export LossComplex
export ExactDiriNNFunctionApproxTest
export ExactDiriNNEnergyTest

end
