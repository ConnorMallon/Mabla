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
using FiniteDifferences
using LinearAlgebra
using StaticArrays

include("InverseProblems/InverseProblems.jl")

# FENNs related

# it seems like we need to follow a hierarchy of which is exported first
# or else write all the exports and imports on the top and include files down

include("FENNs/Helpers/Helpers.jl")
using Mabla.Helpers
export MablaType

include("FENNs/GenericUtils/GenericUtils.jl")
using Mabla.GenericUtils
export normdiff
export norminf
export LossComplex
export optname
export num_callbacks
export get_opt_type
export get_opt_order
export get_opt_pkg_identifier
export get_opt_type

include("FENNs/GridapUtils/GridapUtils.jl")
using Mabla.GridapUtils
export MonteCarloQuadrature
export montecarlo

include("FENNs/DiffUtils/DiffUtils.jl")
using Mabla.DiffUtils
export GradientFunction
export DiffTool
export ADTool
export FDTool
export ReverseDiffJL
export ForwardDiffJL
export ZygoteJL
export FiniteDifferencesJL
export ManualDerivative
export ManualSpatialDerivative

include("FENNs/NNUtils/NNUtils.jl")
using Mabla.NNUtils
export buildFFNN
export AbstractJLNN
export DestructuredNN
export NatureOfTrainableState
export MutatingTrainableState
export ConstantTrainableState
export _mutatingTrainableState
export _constantTrainableState

export FluxJLNN
export FluxJLFFNN
export FluxFFNN
export DestructuredFluxNN
export DestructuredFluxNNwithCTS
export ScalarValuedNNFunction

export LuxJLNN
export LuxJLFFNN
export LuxFFNN
export LuxFFNNwithCTS
export DestructuredLuxNN
export DestructuredLuxNNwithCTS

export PolynomialFeatures

include("FENNs/TrainableModelParamMaps/TrainableModelParamMaps.jl")
using Mabla.TrainableModelParamMaps
export TrainableModelParamMap
export NNParamMap
export FluxNNParamMap
export FluxCTSNNParamMap
export LuxNNParamMap
export LuxCTSNNParamMap
export GradientNNField
export HessianNNField
export num_params
export get_params
export update_field!

include("FENNs/TrainableModelFields/TrainableModelFields.jl")
using Mabla.TrainableModelFields
export TrainableModelField
export num_params
export get_params
export get_∂ₓ
export NNField
export FluxNNField
export FluxCTSNNField
export LuxNNField
export LuxCTSNNField

include("FENNs/TrainableModelCellFields/TrainableModelCellFields.jl")
using Mabla.TrainableModelCellFields
export TrainableModelCellField

include("FENNs/TrainableModelSpaces/TrainableModelSpaces.jl")
using Mabla.TrainableModelSpaces
export ReferenceNNE
export GenericRefNNE
export GenericGlobalRefNNModel
export GenericParametricSpace
export NNSpace
export GlobalNNSpace
export SingleFieldGlobalNNSpace
export SingleFieldPiecewiseNNSpace
export CellField
export num_free_dofs
export FEFunction

include("FENNs/LossUtils/LossUtils.jl")
using Mabla.LossUtils
export GenericPINNLoss
export NNLoss
export WeakResidualLoss
export GenericLoss
export HybridWeakStrongResidualLoss
export WeakResidualOperator

include("FENNs/OptimizationUtils/OptimizationUtils.jl")
using Mabla.OptimizationUtils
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

end # Mabla
