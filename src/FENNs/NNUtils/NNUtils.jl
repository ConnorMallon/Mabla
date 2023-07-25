module NNUtils

using Gridap
using Gridap.Helpers: @check
using Flux
using Lux
using Random
using NNlib
using Optimisers
using Gridap.Helpers

abstract type AbstractJLNN <: MablaType end

function buildFFNN(
  model::Gridap.Geometry.DiscreteModel,
  ::AbstractJLNN,
  args...;
  kwargs...)

  Gridap.Helpers.@abstractmethod
end

"""
Conveys the mutability of trainable state of a neural network
"""
abstract type NatureOfTrainableState <: MablaType end
struct MutatingTrainableState <: NatureOfTrainableState end
struct ConstantTrainableState <: NatureOfTrainableState end

const _mutatingTrainableState = MutatingTrainableState()
const _constantTrainableState = ConstantTrainableState()

"""
  We want this to construct the priors - parameters and and an alias for a NN
  architecture, which when given parameters returns a NN. (the basis of an
  instance of a NN)

  Currently we use flattened params, which is required for easy communication
  with Optim.jl, ReverseDiff.jl and ForwardDiff.jl.

  This we want to this to be generic for a NN from any package, as thinking in
  terms of changing parameters over training, our architecture is most cases
  remains constant, so these two are separate entities which when together
  represent a particular instance of MLP with the given parameters.

  Probably we need to have an option of how to give us the params - in a native
  fashion or flattened form or any other required form - a kwarg, for now we
  have only flattened params.
"""
abstract type NNBuildingBlocks{
  NTS<:NatureOfTrainableState,M,P,T} <: Mabla.MablaType end

function NNBuildingBlocks(args...; kwargs...)
  nn = buildFFNN(args...; kwargs...)
  NNBuildingBlocks(nn)
end

function NNBuildingBlocks(nn::M) where M<:Union{Flux.Chain,Flux.Parallel}
  FluxNNBuildingBlocks(nn)
end

export buildFFNN
export AbstractJLNN
export NNBuildingBlocks
export NatureOfTrainableState
export MutatingTrainableState
export ConstantTrainableState
export _mutatingTrainableState
export _constantTrainableState

export FluxNNBuildingBlocks
export FluxJLNN
export FluxJLFFNN
export FluxFFNN

export LuxNNBuildingBlocks
export LuxJLNN
export LuxJLFFNN
export LuxFFNN

export PolynomialFeatures

end # module
