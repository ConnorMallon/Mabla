# module LuxNNUtils
# Lux.jl way seems to be the future of Flux.jl

using Gridap
using Lux
using Random
using ComponentArrays
using FillArrays
# using Mabla.Helpers

abstract type LuxJLNN <: MablaType end

"""
A fully connected (F) feed forward (F) NN (FFNN) constructed using Lux.jl.
Also known as an Multi-layer Perceptron (MLP)
"""
struct LuxJLFFNN <: LuxJLNN end
const LuxFFNN = LuxJLFFNN()

"""
Extreme Learning Machine or Random Neural Network constructed using Lux.jl
"""
struct LuxJLELM <: LuxJLNN end
const LuxELM = LuxJLELM()

"""
In Lux `model` only holds the architecture information. Trainable parameters of
the NN are in `ps` and the state of NN is reflected by `st`.

MST is a Bool which signifies if the NN has a mutating trainable state

Haven't tested Lux.jl with Polynomial features and hence doesn't work with
PolynomialFeatures that we have, probably might not work out of the box.

TODO: test and support with PolynomialFeatures

Additionally to start with we do not worry about the state - `st`, i.e., we
assume it remains fixed when the model is used using `Lux.apply`.

This function is the way to initialize a Lux neural network!

`AbstractExplicitLayer` includes `Parallel`
"""
struct LuxNNBuildingBlocks{
  NTS<:NatureOfTrainableState,
  M<:Lux.LuxCore.AbstractExplicitLayer,
  P<:ComponentArray,
  S, # currently can be NamedTuple or its Ref
  T} <: NNBuildingBlocks{MST,M,P,T}

  model::M # this contains only architecture information
  ps::P # parameters stored as ComponentArray
  st::S # state of the NN
  in_dim::Integer
  out_dim::Integer

  function LuxnNNBuildingBlocks(
    nnmodel::M, ps::ComponentArray{T}, st::NamedTuple
    ) where {M<:Lux.LuxCore.AbstractExplicitLayer,T}

    st_ = Lux.trainmode(st)
    P = typeof(ps)

    if _isluxstatemutating(st_)
      nts = _mutatingTrainableState
      throw(DomainError("Suport for mutating trainable states is unavailable, but work-in-progress!"))
    else
      nts = _constantTrainableState
    end

    NTS = typeof(nts)
    S = typeof(st_)

    new{NTS,M,P,T,S}(nnmodel, ps, st_, in_dim, out_dim)
  end
end

function LuxNNBuildingBlocks(
  nnmodel, ps::NamedTuple, st, T::Type{<:AbstractFloat} = Float32)

  if !(T == Float32 || T == Float64 || T == Float16) # could use Union above!
    throw("Accepts only Float32, Float64 or Float16!")
  end

  ps_ = T.(ComponentArray(ps))
  LuxNNBuildingBlocks(nnmodel, ps_, st)
end

function LuxNNBuildingBlocks(
  nnmodel::Lux.LuxCore.AbstractExplicitLayer;
  rng::Random.AbstractRNG = Random.default_rng(),
  random_seed::Int = -1,
  T::Type{<:AbstractFloat} = Float32)

  if random_seed != -1
    rng = Random.seed!(rng, random_seed)
  end

  ps, st = Lux.setup(rng, nnmodel)
  LuxNNBuildingBlocks(nnmodel, ps, st, T = T)
end

function NNBuildingBlocks(
  nnmodel::Lux.LuxCore.AbstractExplicitLayer,
  args...;
  kwargs...)

  LuxNNBuildingBlocks(nnmodel, args...; kwargs...)
end

function get_params(nn::LuxNNBuildingBlocks{NTS,M,P})::P where {NTS,M,P}
  nn.ps
end

"""
Note that both in the case of Flux and Lux the initialization functions
generate arrays in Float32 precision (hard-coded). Since the Lux NN model
only has the architecture information will remove the Floating type input
to the below function.

By default values, it build a Feed forward neural network with `tanh`
activation and final layer is just linear combination, with weights initailized
using `glorot_uniform`, and biases to activated and set to zeros.
"""
function _buildLuxFFNN(
  in_dim::Int,
  nodes_per_hidden_layer::AbstractVector{Int},
  out_dim::Int,
  σ_per_layer::AbstractVector{<:Function} = Fill(Lux.tanh, length(nodes_per_hidden_layer));
  layer_wise_init_weight::AbstractVector{<:Function} = Fill(Lux.glorot_uniform, length(nodes_per_hidden_layer)+1),
  layer_wise_init_bias::AbstractVector{<:Function} = Fill(Lux.zeros32, length(nodes_per_hidden_layer)+1),
  layer_wise_use_bias::AbstractVector{Bool} = Fill(true, length(nodes_per_hidden_layer)+1),
  fast_act::Bool=true # applies to all layers
  )

  num_hidden_layers = length(nodes_per_hidden_layer)

  # not using push! or pushfirst! for flexibility to handle FillArrays

  if length(σ_per_layer) == num_hidden_layers
    σ_final = Lux.identity
  else
    Gridap.Helpers.@check length(σ_per_layer) == num_hidden_layers + 1
    σ_final = σ_per_layer[end]
  end

  Gridap.Helpers.@check length(layer_wise_init_weight) == num_hidden_layers + 1
  Gridap.Helpers.@check length(layer_wise_init_bias) == num_hidden_layers + 1
  Gridap.Helpers.@check length(layer_wise_use_bias) == num_hidden_layers + 1

  if num_hidden_layers == 0
    l =
      Lux.Dense(
        in_dim,
        out_dim,
        σ_final,
        init_weight=layer_wise_init_weight[end],
        init_bias=layer_wise_init_bias[end],
        use_bias=layer_wise_use_bias[end],
        allow_fast_activation=fast_act)
    nn = Lux.Chain(l) # this will be Lux.Dense

    return nn
  end

  l =
    Lux.Dense(
      in_dim,
      nodes_per_hidden_layer[1],
      σ_per_layer[1],
      init_weight=layer_wise_init_weight[1],
      init_bias=layer_wise_init_bias[1],
      use_bias=layer_wise_use_bias[1],
      allow_fast_activation=fast_act)

  nn = Lux.Chain(l)

  for i in 1:num_hidden_layers-1
    ipp = i + 1
    l =
      Lux.Dense(
        nodes_per_hidden_layer[i],
        nodes_per_hidden_layer[ipp],
        σ_per_layer[ipp],
        init_weight=layer_wise_init_weight[ipp],
        init_bias=layer_wise_init_bias[ipp],
        use_bias=layer_wise_use_bias[ipp],
        allow_fast_activation=fast_act)

    if i == 1
      nn = Lux.Chain(nn,l)
      # as Lux.Chain with single Dense doesn't return a Chain but just Dense
    else
      nn = Lux.Chain(nn.layers...,l)
    end
  end

  l =
    Lux.Dense(
      nodes_per_hidden_layer[end],
      out_dim,
      σ_final,
      init_weight=layer_wise_init_weight[end],
      init_bias=layer_wise_init_bias[end],
      use_bias=layer_wise_use_bias[end],
      allow_fast_activation=fast_act)

  if num_hidden_layers == 1
    nn = Lux.Chain(nn,l)
    # as Lux.Chain with single Dense doesn't return a Chain but just Dense
  else
    nn = Lux.Chain(nn.layers...,l)
  end

  return nn
end

function buildFFNN(
  model::Gridap.Geometry.DiscreteModel,
  ::LuxJLFFNN,
  args...;
  kwargs...)

  in_dim = num_dims(model)
  _buildLuxFFNN(in_dim, args...; kwargs...)
end

# end # module
