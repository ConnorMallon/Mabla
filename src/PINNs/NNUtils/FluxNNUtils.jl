"""
These are concrete types, as these shouldn't have any further subtypes. We
still mention `NNPkg` as these libraries may have other components of the work
flow, like optimizers. Here NN - Neural Network, is generic term encompassing
various architectures.
"""
struct FluxJLNN <: AbstractJLPkgNN end

"""
A fully connected (F) feed forward (F) NN (FFNN) constructed using Flux.jl,
an alias for ease of use.
"""
FluxFFNN{NTS} = FFNeuralNetwork{FluxJLNN,NTS}

"""
Extreme Learning Machine or Random Neural Network constructed using Flux.jl
"""
FluxFFELM{NTS} = FFExtremeLearningMachine{FluxJLNN,NTS}

"""
This is a concrete struct for a Flux.jl fully connected feed-forward neural
network with a `ConstantTrainableState` (CTS). Additionally it has information
about the choice of spatial derivatives. We separate this struct from that
of `MutatingTrainableState` (MTS), as in later we would like have seed for
the initial state of the trainable state.
"""
struct FluxFFNNwithCTS{M,T} <: FluxFFNN{ConstantTrainableState}
  nn::M
  function FluxFFNNwithCTS(nn::M) where {M <: Union{Flux.Chain, Flux.Parallel}}
    T = eltype(nn.layers[end].bias)
    new{M,T}(nn)
  end
end

Base.eltype(fluxnn::FluxFFNNwithCTS{M,T}) where {M,T} = T

function FluxFFNN(nn::M) where {M <: Union{Flux.Chain, Flux.Parallel}}
  Flux.trainmode!(nn)
  if _isfluxstatemutating(nn)
    throw(DomainError("Support for mutating trainable states is unavailable, but work-in-progress!"))
    # FluxFFNNwithMTS(nn)
  else
    FluxFFNNwithCTS(nn)
  end
end

function FFNeuralNetwork(nn::M) where {M <: Union{Flux.Chain, Flux.Parallel}}
  FluxFFNN(nn)
end

function _isfluxstatemutating(nn)
  for layer in Flux.trainable(nn)
    if _isfluxstatemutating(layer)
      return true
    end
  end
  return false
end

function _isfluxstatemutating(layer::Tuple)
  for sub_layer in layer
    if sub_layer isa Flux.Dropout && sub_layer.active == true
      return true
    elseif _isfluxstatemutating(sub_layer)
      return true
    end
  end
  return false
end

# Destructured NN functionality for NNParamMap

abstract type DestructuredFluxNN{
  NTS,M,P,T} <: DestructuredNN{FluxJLNN,NTS,M,P,T} end

struct DestructuredFluxNNwithCTS{
  M,P,T,N} <: DestructuredFluxNN{ConstantTrainableState,M,P,T}

  model::Optimisers.Restructure{M} # the dsnn
  ps::P # the flattened params
  in_dim::Integer
  out_dim::Integer

  function DestructuredFluxNNwithCTS(
    fluxnn::N) where N <: NeuralNetwork{FluxJLNN, ConstantTrainableState}

    nn = fluxnn.nn
    ps, dsnn = Flux.destructure(nn)
    nn = dsnn.model
    M = typeof(nn)
    P = typeof(ps)
    T = eltype(ps)

    @assert(T == eltype(fluxnn),
      "eltypes don't match!, we expect all params are of same float type.")

    if nn.layers[1] isa PolynomialFeatures
      in_dim = nn.layers[1].n
    else
      in_dim = size(nn.layers[1].weight, 2)
    end
    out_dim = size(nn.layers[end].bias, 1)

    new{M,P,T,N}(dsnn, ps, in_dim, out_dim)
  end
end

function DestructuredNN(
  fluxnn::N) where N <: NeuralNetwork{FluxJLNN, ConstantTrainableState}

  DestructuredFluxNNwithCTS(fluxnn)
end
"""
The get_params returns the parameters of the pair. This has the safety
issue of modifying the parameter, but can be seen as flexibility as well.
use deep_copy over this function to ensure safety!
"""
function get_params(nn::DestructuredFluxNNwithCTS)
  nn.ps
end

function buildFFNN(
  model::Gridap.Geometry.DiscreteModel,
  ::FluxJLNN,
  args...;
  kwargs...)

  in_dim = num_dims(model)
  _buildFluxFFNN(in_dim, args...; kwargs...)
end

function seed_param_init_rng!(
  rng::Random.AbstractRNG,
  param_init::Function,
  random_seed::Integer;
  param_init_kwargs...)

  if random_seed != -1
    rng = Random.seed!(rng, random_seed)
  end

  rng_param_init = param_init(rng; param_init_kwargs...)
  rng_param_init
end

function seed_rng!(
  rng::Random.AbstractRNG,
  random_seed::Integer)

  if random_seed != -1
    rng = Random.seed!(rng, random_seed)
  end
end

function rng_param_init(
  rng::Random.AbstractRNG,
  param_init::Function;
  param_init_kwargs...)

  param_init(rng; param_init_kwargs...)
end

"""
  Builds a Fully connected feed-forward Neural network
  with same activation for whole layer, non-trainable
  activation function - plain vanilla. Can accept even
  Fill vector to save memory. Last later has a identity
  activation function, just resulting linear combination
  along with a bias.

  We use model to extract the input_dim for the NN
"""
function _buildFluxFFNN(
  in_dim::Int,
  nodes_per_hidden_layer::AbstractVector{Int},
  out_dim::Int,
  σ_per_layer::AbstractVector{<:Function} = Fill(Flux.tanh, length(nodes_per_hidden_layer));
  layer_wise_init_weights::AbstractVector{<:Function} = Fill(Flux.glorot_uniform, length(nodes_per_hidden_layer) + 1),
  layer_wise_init_bias = nothing,
  layer_wise_use_bias::AbstractVector{Bool} = Fill(true, length(nodes_per_hidden_layer) + 1),
  fast_act::Bool=true, # applies to all layers
  # even if set to false, Flux.jl internally replaces tanh with tanh_fast
  # beyond the control of user!
  rng::Random.AbstractRNG = Flux.default_rng_value(),
  random_seed::Int = -1,
  T::Type{<:AbstractFloat} = Float32)

  if !isnothing(layer_wise_init_bias)
    throw(ArgumentError("Flux.jl `Dense` doesn't have an option to choose bias
          initializer, it is hard coded to `zeros32`. So please re-run by
          skipping the `layer_wise_init_bias` keyword argument!"))
  end

  if fast_act
    σ_per_layer = NNlib.fast_act.(σ_per_layer)
  end

  if T == Float32
    ft = Flux.f32
  elseif T == Float64
    ft = Flux.f64
  elseif T == Float16
    ft = Flux.f16
  else
    throw("Accepts only Float32, Float64 or Float16!")
  end

  num_hidden_layers = length(nodes_per_hidden_layer)

  if length(σ_per_layer) == num_hidden_layers
    σ_final = identity
  else
    @check length(σ_per_layer) == num_hidden_layers + 1
    σ_final = σ_per_layer[end]
  end

  @check length(layer_wise_init_weights) == num_hidden_layers + 1
  @check length(layer_wise_use_bias) == num_hidden_layers + 1

  seed_rng!(rng, random_seed)
  init_weights = rng_param_init(rng, layer_wise_init_weights[1])

  if num_hidden_layers == 0
    nn = Flux.Chain(Flux.Dense(in_dim, out_dim, σ_final, bias=layer_wise_use_bias[end], init=init_weights))
    return nn
  end

  nn = Flux.Chain(Flux.Dense(in_dim, nodes_per_hidden_layer[1], σ_per_layer[1], bias=layer_wise_use_bias[1], init=init_weights))

  for i in 1:num_hidden_layers-1
    init_weights = rng_param_init(rng, layer_wise_init_weights[i+1])

    nn = Flux.Chain(nn..., Flux.Dense(nodes_per_hidden_layer[i], nodes_per_hidden_layer[i+1], σ_per_layer[i+1], bias=layer_wise_use_bias[i+1], init=init_weights))
  end

  init_weights = rng_param_init(rng, layer_wise_init_weights[end])

  nn = Flux.Chain(nn..., Flux.Dense(nodes_per_hidden_layer[end], out_dim, σ_final, bias=layer_wise_use_bias[end], init=init_weights))

  FluxFFNN(ft(nn))
end

"""
  For only polynomial model
  buildFluxNN(p,Int[],Function[],1,Float32)
"""
function _buildFluxFFNN(
  poly_features::PolynomialFeatures, # has input dimension info, from model
  nodes_per_hidden_layer::AbstractVector{Int},
  out_dim::Int,
  σ_per_layer::AbstractVector{<:Function} = Fill(Flux.tanh, length(nodes_per_hidden_layer));
  layer_wise_init_weights::AbstractVector{<:Function} = Fill(Flux.glorot_uniform, length(nodes_per_hidden_layer) + 1),
  layer_wise_use_bias::AbstractVector{Bool} = Fill(true, length(nodes_per_hidden_layer) + 1),
  fast_act::Bool=true, # applies to all layers
  # even if set to false, Flux.jl internally replaces tanh with tanh_fast
  # beyond the control of user!
  rng::Random.AbstractRNG=Flux.default_rng_value(),
  random_seed::Int = -1,
  T::Type{<:AbstractFloat} = Float32)

  if fast_act
    σ_per_layer = NNlib.fast_act.(σ_per_layer)
  end

  if T == Float32
    ft = Flux.f32
  elseif T == Float64
    ft = Flux.f64
  elseif T == Float16
    ft = Flux.f16
  else
    throw("Accepts only Float32, Float64 or Float16!")
  end

  num_hidden_layers = length(nodes_per_hidden_layer)

  @check length(layer_wise_init_weights) == num_hidden_layers + 1
  @check length(layer_wise_use_bias) == num_hidden_layers + 1

  seed_rng!(rng, random_seed)
  init_weights = rng_param_init(rng, layer_wise_init_weights[1])

  if length(σ_per_layer) == num_hidden_layers
    σ_final = identity
  else
    @check length(σ_per_layer) == num_hidden_layers + 1
    σ_final = σ_per_layer[end]
  end

  @check length(layer_wise_init_weights) == num_hidden_layers + 1
  @check length(layer_wise_bias) == num_hidden_layers + 1

  poly_out_dim = poly_features.l

  nn = Flux.Chain(poly_features)

  if num_hidden_layers == 0
    nn = Flux.Chain(nn..., Flux.Dense(poly_out_dim, out_dim, σ_final, bias=layer_wise_use_bias[end], init=init_weights))
    return nn
  end

  nn = Flux.Chain(nn..., Flux.Dense(poly_out_dim, nodes_per_hidden_layer[1], σ_per_layer[1], bias=layer_wise_use_bias[1], init=init_weights))

  for i in 1:num_hidden_layers-1
    init_weights = rng_param_init(rng, layer_wise_init_weights[i])

    nn = Flux.Chain(nn..., Flux.Dense(nodes_per_hidden_layer[i], nodes_per_hidden_layer[i+1], σ_per_layer[i+1], bias=layer_wise_use_bias[i+1], init=init_weights))
  end

  init_weights = rng_param_init(rng, layer_wise_init_weights[end])

  nn = Flux.Chain(nn..., Flux.Dense(nodes_per_hidden_layer[end], out_dim, σ_final, bias=layer_wise_use_bias[end], init=init_weights))

  ft(nn)
end

"""
  Wrapper around the neural network to evaluate at a Gridap Point and
  return a scalar (a scalar field interpretation). But for a evaluating
  a group of points (like the CellPoint) we rely on the network network
  itself, instead for the follow, for efficiency, see NNField for details
"""
function ScalarValuedNNFunction(
  nn::F) where {F<:Union{Flux.Chain,Flux.Parallel}}

  nnfunc(x) = nn(get_array(x))[1]
  nnfunc
end

# The below are for no allocation in-place copy of
# flattened params (obtained from Optimisers.jl destructure) to Flux params
# The existing copy! from Zygote although is in-place but allocates memory
# due to reshaping probably

# these are useful in updating the FluxModel params when not having AD
# calls over the top, i.e. when we jsut udpate the model after getting back
# the udpated flattened params from Optim or Flux. This doesn't create a new
# model but just updates the params. Ofcourse doesn't work with AD as the
# copy is in-place. For parts where AD would enter we will have to recreate
# the model using the destructured model
@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, p_offset::Integer, x::AbstractArray, x_offset::Integer)

  for j in 1:num_elems
    @inbounds p[p_offset + j] = x[x_offset + j]
  end
end

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, x::AbstractArray)

  for j in 1:num_elems
    @inbounds p[j] = x[j]
  end
end

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, p_offset::Integer, x::AbstractArray)

  for j in 1:num_elems
    @inbounds p[p_offset + j] = x[j]
  end
end

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, x::AbstractArray, x_offset::Integer)

  for j in 1:num_elems
    @inbounds p[j] = x[x_offset + j]
  end
end

# has no allocations is about 8-10x faster compared to that of Zygote
# copy flattened params (obtained from destructure) to Flux.params
function θtoParamscopy!(ps::Flux.Params, θ::AbstractVector)
  @assert length(θ) == sum(length(p) for p in ps)
  i = 0
  for p in ps
    l = length(p)
    _memseqwisecopy!(l,p,θ,i)
    i += l
  end
  # ps
end

function Paramstoθcopy!(θ::AbstractVector, ps::Flux.Params)
  @assert length(θ) == sum(length(p) for p in ps)
  i = 0
  for p in ps
    l = length(p)
    _memseqwisecopy!(l,θ,i,p)
    i += l
  end
  # x
end

# end # module
