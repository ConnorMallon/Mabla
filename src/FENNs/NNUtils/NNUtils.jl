module NNUtils

using Gridap
using Gridap.Helpers: @check
using Flux
using Lux
using ComponentArrays
using FillArrays
using Random
using NNlib
using Optimisers
using Gridap.Helpers

using Mabla.Helpers: MablaType
using Mabla.DiffUtils: DiffTool, ADTool, FDTool, ManualDerivative
using Mabla.DiffUtils: ForwardDiffJL, ReverseDiffJL
using Mabla.DiffUtils: ManualSpatialDerivative, FiniteDifferencesJL

import Base: eltype

"""
Conveys the mutability of trainable state of a neural network
"""
abstract type NatureOfTrainableState <: MablaType end
struct MutatingTrainableState <: NatureOfTrainableState end
struct ConstantTrainableState <: NatureOfTrainableState end

const _mutatingTrainableState = MutatingTrainableState()
const _constantTrainableState = ConstantTrainableState()

"""
    abstract type AbstractJLPkgNN <: MablaType end

This should be the abstract supertype of all neural network implementing
libraries available to use in julia and supported in Mabla.jl

This is to have a type system and naming for julia NN constructing packages.
"""
abstract type AbstractJLPkgNN <: MablaType end

abstract type TrainableModel <: MablaType end

"""
    abstract type NeuralNetwork end

This should be the abstract supertype of the neural network architectures
supported by Mabla.jl, the exact architecture subtype can be user provided or
automatic based on if a Mabla.jl provided NN constructer is used or directly
from the NN library, supported by Mabla.jl, in the later case, the
responsibility to provide the right architecture rests with the user.

It should be noted that both Flux.jl and Lux.jl provide such a tag with their
NNs, but we need this mainly to check the support with manual spatial
derivatives of NNs.

This could have had floating point type parameter but to keep it general,
has not been included.
"""
abstract type NeuralNetwork{
  L<:AbstractJLPkgNN, NTS<:NatureOfTrainableState
  } <: TrainableModel end

"""
Fully connected Feed-forward Neural Network
"""
abstract type FFNeuralNetwork{L,NTS} <: NeuralNetwork{L,NTS} end

"""
Fully connected Feed-forward Extreme Learning Machine
"""
abstract type FFExtremeLearningMachine{L,NTS} <: NeuralNetwork{L,NTS} end

"""
If the architecture doesn't fall into a category provided in Mabla.jl, this
can be used.
"""
abstract type CustomNN{L,NTS} <: NeuralNetwork{L,NTS} end

function buildFFNN(
  model::Gridap.Geometry.DiscreteModel,
  ::NeuralNetwork,
  args...;
  kwargs...)

  Gridap.Helpers.@abstractmethod
end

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
abstract type DestructuredNN{
  L <: AbstractJLPkgNN,
  NTS <: NatureOfTrainableState,
  M,
  P,
  T} <: MablaType end

function DestructuredNN(args...; kwargs...)
  nn = buildFFNN(args...; kwargs...)
  DestructuredNN(nn)
end

export buildFFNN
export AbstractJLNN
export TrainableModel
export NeuralNetwork
export DestructuredNN
export NatureOfTrainableState
export MutatingTrainableState
export ConstantTrainableState
export _mutatingTrainableState
export _constantTrainableState
export get_params

export PolynomialFeatures

export FluxJLNN
export FluxJLFFNN
export FluxFFNN
export FluxFFNNwithCTS
export DestructuredFluxNN
export DestructuredFluxNNwithCTS
export ScalarValuedNNFunction

export LuxJLNN
export LuxJLFFNN
export LuxFFNN
export LuxFFNNwithCTS
export DestructuredLuxNN
export DestructuredLuxNNwithCTS

include("PolynomialFeatures.jl")
include("FluxNNUtils.jl")
include("LuxNNUtils.jl")

end # module
