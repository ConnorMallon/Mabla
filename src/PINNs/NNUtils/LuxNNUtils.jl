# Lux.jl way seems to be the future of Flux.jl

"""
These are concrete types, as these shouldn't have any further subtypes. We
still mention `NNPkg` as these libraries may have other components of the work
flow, like optimizers. Here NN - Neural Network, is generic term encompassing
various architectures.
"""
struct LuxJLNN <: AbstractJLPkgNN end

"""
A fully connected (F) feed forward (F) NN (FFNN) constructed using Lux.jl.
Also known as an Multi-layer Perceptron (MLP)
"""
LuxFFNN{NTS} = FFNeuralNetwork{LuxJLNN,NTS}

"""
Extreme Learning Machine or Random Neural Network constructed using Lux.jl,
building the ELM itself is not yet supported!
"""
LuxFFELM{NTS} = FFNeuralNetwork{LuxJLNN,NTS}

struct LuxFFNNwithCTS{M,T,P,S} <: LuxFFNN{ConstantTrainableState}
  nn::M
  ps::P
  st::S
  function LuxFFNNwithCTS(
    nn::M,
    ps::ComponentArray{T},
    st::NamedTuple
    ) where {M <: Lux.LuxCore.AbstractExplicitLayer,T}

    st_ = Lux.trainmode(st)
    if _isluxstatemutating(st_)
      throw(DomainError("Suport for mutating trainable states is currently unavailable, but work-in-progress!"))
    end
    new{M,T,typeof(ps),typeof(st)}(nn,ps,st)
  end
end

function LuxFFNN(
  nn::M,
  ps::ComponentArray,
  st::NamedTuple
  ) where {M <: Lux.LuxCore.AbstractExplicitLayer}

  st_ = Lux.trainmode(st)

  if _isluxstatemutating(st_)
    throw(DomainError("Suport for mutating trainable states is unavailable, but work-in-progress!"))
    # LuxFFNNwithMTS(...) # requires more inputs
  else
    LuxFFNNwithCTS(nn,ps,st)
  end
end

function LuxFFNN(
  nn::M,
  ps::NamedTuple,
  st::NamedTuple;
  T::Type{<:AbstractFloat} = Float32
  ) where {M <: Lux.LuxCore.AbstractExplicitLayer}

  if !(T == Float32 || T == Float64 || T == Float16) # could use Union above!
    throw("Accepts only Float32, Float64 or Float16!")
  end
  ps_ = T.(ComponentArray(ps))

  LuxFFNN(nn,ps_,st)
end

function LuxFFNN(
  nnmodel::M;
  rng::Random.AbstractRNG = Random.default_rng(),
  random_seed::Int = -1,
  T::Type{<:AbstractFloat} = Float32
  ) where {M <: Lux.LuxCore.AbstractExplicitLayer}

  if random_seed != -1
    rng = Random.seed!(rng, random_seed)
  end

  ps, st = Lux.setup(rng, nnmodel)
  LuxFFNN(nnmodel, ps, st, T = T)
end


function FFNeuralNetwork(
  nn::M, args...; kwargs...) where {M <: Lux.LuxCore.AbstractExplicitLayer}

  LuxFFNN(nn, args...; kwargs...)
end

Base.eltype(luxnn::LuxFFNNwithCTS{M,T}) where {M,T} = T

abstract type
  DestructuredLuxNN{NTS,M,P,T} <: DestructuredNN{LuxJLNN,NTS,M,P,T} end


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
struct DestructuredLuxNNwithCTS{
  M,P,T,N,S} <: DestructuredLuxNN{ConstantTrainableState,M,P,T}

  model::M # this contains only architecture information
  ps::P # parameters stored as ComponentArray
  st::S # state of the NN
  in_dim::Integer
  out_dim::Integer

  function DestructuredLuxNNwithCTS(
    luxnn::N) where N <: NeuralNetwork{LuxJLNN, ConstantTrainableState}

    in_dim = luxnn.nn.layers[1].in_dims
    out_dim = luxnn.nn.layers[end].out_dims
    M = typeof(luxnn.nn)
    P = typeof(luxnn.ps)
    S = typeof(luxnn.st)
    T = eltype(luxnn.ps)

    @assert(T == eltype(luxnn),
      "eltypes don't match!, we expect all params are of same float type.")

    new{M,P,T,N,S}(luxnn.nn,luxnn.ps,luxnn.st,in_dim,out_dim)
  end
end

"""
This assumes that the given neural network is a feed-forward neural network,
and hence not recommended way! Recommended way is to construct LuxFFNN and
then pass it to the DestructuredLuxNNwithCTS constructor.
"""
function DestructuredLuxNNwithCTS(
  nn::M,
  ps::ComponentArray{T},
  st::NamedTuple) where {M<:Lux.LuxCore.AbstractExplicitLayer,T<:Number}

  luxnn = LuxFFNN(nn,ps,st)
  DestructuredLuxNNwithCTS(luxnn)
end

function DestructuredLuxNNwithCTS(
  nnmodel, ps::NamedTuple, st, T::Type{<:AbstractFloat} = Float32)

  if !(T == Float32 || T == Float64 || T == Float16) # could use Union above!
    throw("Accepts only Float32, Float64 or Float16!")
  end

  ps_ = T.(ComponentArray(ps))
  DestructuredLuxNNwithCTS(nnmodel, ps_, st)
end

function DestructuredNN(
  nnmodel::Lux.LuxCore.AbstractExplicitLayer,
  args...;
  kwargs...)

  luxnn = LuxFFNN(nnmodel,args...;kwargs...)
  DestructuredLuxNN(luxnn)
end

function DestructuredNN(luxffnn::LuxFFNN)
  DestructuredLuxNN(luxffnn)
end

function DestructuredLuxNN(luxffnn::LuxFFNNwithCTS)
  DestructuredLuxNNwithCTS(luxffnn)
end

function get_params(nn::DestructuredLuxNN)
  nn.ps
end

function buildFFNN(
  model::Gridap.Geometry.DiscreteModel,
  ::LuxJLNN,
  args...;
  kwargs...)

  in_dim = num_dims(model)
  _buildLuxFFNN(in_dim, args...; kwargs...)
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
  fast_act::Bool=true, # applies to all layers
  rng::Random.AbstractRNG = Random.default_rng(),
  random_seed::Int = -1,
  T::Type{<:AbstractFloat} = Float32)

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

  LuxFFNN(nn, rng=rng, random_seed=random_seed, T=T)
end

# strategy is to recursively check if any key (haskey) is :training
# and if it's value set to Val{true}, if yes, return true or else false.
# have to check if a mutable state based NN evaluation can be handled
# by a ReverseDiff with compilation.
function _isluxstatemutating(st)
  if haskey(st,:training) && (st[:training] isa Val{true})
    return true
  else
    for value in values(st)
      if hasmethod(keys, (typeof(value),)) && _isluxstatemutating(value)
        return true
      end
    end
  end
  return false
end
