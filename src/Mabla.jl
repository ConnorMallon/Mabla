module Mabla

using Gridap
using Flux
using Optimisers
using Distributions
using Plots
using ForwardDiff, ReverseDiff
using ChainRules, ChainRulesCore
using DiffResults

using ForwardDiff: GradientConfig, HessianConfig, Chunk

include("InverseProblems/InverseProblems.jl")
include("PINNs/MonteCarloQuadratures.jl")

export MonteCarloQuadrature
export montecarlo

include("PINNs/TrainableModels.jl")
export FluxModel
export GradientFluxModel
export HessianFluxNNField

include("PINNs/TrainableModelCellFields.jl")
export TrainableModelCellField

include("PINNs/CellWiseNNAutoDiff.jl")

end
