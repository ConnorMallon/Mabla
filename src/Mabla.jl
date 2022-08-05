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

# PINNs related
include("PINNs/MonteCarloQuadratures.jl")
export MonteCarloQuadrature
export montecarlo

include("PINNs/NNParamMap.jl")
export FluxNNParamMap

include("PINNs/ReferenceNNEs.jl")
export ReferenceNNE
export PolynomialFeatures
export buildFluxNN

include("PINNs/TrainableModels.jl")
export FluxModel
export GradientFluxModel
export HessianFluxNNField

include("PINNs/NNSpaces.jl")
export NNSpace
export CellWiseNNFunction

include("PINNs/TrainableModelCellFields.jl")
export TrainableModelCellField

include("PINNs/WeakResidualOperators.jl")
export WeakResidualOperator

end
