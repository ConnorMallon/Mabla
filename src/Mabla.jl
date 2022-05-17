module Mabla

using Gridap
using Flux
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
export HessianFluxModel

include("PINNs/TrainableModelCellFields.jl")
export TrainableModelCellField

include("PINNs/CellWiseNNAutoDiff.jl")

include("PINNs/Autodiff_with_tag.jl")
export autodiff_array_gradient

end
