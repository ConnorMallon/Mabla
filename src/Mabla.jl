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

using ForwardDiff: GradientConfig, HessianConfig, Chunk

include("InverseProblems/InverseProblems.jl")

# PINNs related
include("PINNs/MonteCarloQuadratures.jl")
export MonteCarloQuadrature
export montecarlo

include("PINNs/NNParamMap.jl")

include("PINNs/ReferenceNNEs.jl")

include("PINNs/TrainableModels.jl")
export FluxModel
export GradientFluxModel
export HessianFluxNNField

include("PINNs/NNSpaces.jl")

include("PINNs/TrainableModelCellFields.jl")
export TrainableModelCellField

end
