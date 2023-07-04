# module FluxNNUtils

using Gridap
using Flux
using Random
# using Mabla.Helpers

abstract type FluxJLNN <: MablaType end

"""
A fully connected (F) feed forward (F) NN (FFNN) constructed using Flux.jl
"""
struct FluxJLFFNN <: FluxJLNN end
const FluxFFNN = FluxJLFFNN() # singleton pattern instance

"""
Extreme Learning Machine or Random Neural Network constructed using Flux.jl
"""
struct FluxJLELM <: FluxJLNN end
const FluxELM = FluxJLELM()

# This is to have reproducible results with random seed
# we need a constructor for initialization based on the RNG seed
# this probably requires like an argument in buildMLP and _buildFluxNN
# the task is to propagate these inside the Flux construction
# There are 2 cases here:
#   1. we have an arg/kwarg for init = glorot_uniform etc and rng of choice
#   2. we need to have an option to create a these rng params separated from
#      the construction of the NN, possibly by getting architecture info from
#      Flux.params of the reference neural network. Although for experiments
#      this is not the way to go as we need to store the whole NNSpace info.
# option 2 is definitely more involved than option 1 to implement.

# we also need to have similar methods for ELMs or Random Neural Network


"""
  Wrapper around the neural network to evaluate at a Gridap Point and
  return a scalar (a scalar field interpretation). But for a evaluating
  a group of points (like the CellPoint) we rely on the network network
  itself, instead for the follow, for efficiency, see NNField for details
"""
function ScalarValuedNNFunction(
  nn::F) where F <: Union{Flux.Chain,Flux.Parallel}

  nnfunc(x) = nn(get_array(x))[1]
  nnfunc
end

export ScalarValuedNNFunction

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

  This has to be moved to NNUtils.jl, once we also LuxNNUtils.jl
"""

abstract type NNBuildingBlocks <: MablaType end

struct FluxNNBuildingBlocks{D,V} <: NNBuildingBlocks
  model::D # the dsnn
  ps::V # the flattened params
  in_dim::Integer
  out_dim::Integer
end

function FluxNNBuildingBlocks(nn::F) where F <: Union{Flux.Chain,Flux.Parallel}
  θ, dsnn = Flux.destructure(nn)
  if nn.layers[1] isa PolynomialFeatures
    in_dim = nn.layers[1].n
  else
    in_dim = size(nn.layers[1].weight,2)
  end
  out_dim = size(nn.layers[end].bias,1)
  FluxNNBuildingBlocks(dsnn, θ, in_dim, out_dim)
end

function FluxNNBuildingBlocks(
  nn::F, θ::AbstractArray) where F <: Union{Flux.Chain,Flux.Parallel}
  _, dsnn = Flux.destructure(nn)
  if nn.layers[1] isa PolynomialFeatures
    in_dim = nn.layers[1].n
  else
    in_dim = size(nn.layers[1].weight,2)
  end
  out_dim = size(nn.layers[end].bias,1)
  FluxNNBuildingBlocks(dsnn, θ, in_dim, out_dim)
end


function NNBuildingBlocks(
  nn::F, args...; kwargs...) where F <: Union{Flux.Chain,Flux.Parallel}
  FluxNNBuildingBlocks(nn, args...; kwargs...)
end

"""
The get_params returns the parameters of the pair. This has the safety
issue of modifying the parameter, but can be seen as flexibility as well.
use deep_copy over this function to ensure safety!
"""
function get_params(nn::FluxNNBuildingBlocks{D,V})::V where {D,V}
  nn.ps
end

function NNBuildingBlocks(args...;kwargs...)
  nn = buildFFNN(args...;kwargs...)
  NNBuildingBlocks(nn)
end

export FluxNNBuildingBlocks
export NNBuildingBlocks

function buildELM(
  model::Gridap.Geometry.DiscreteModel,
  ::FluxJLELM,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  T::Type{<:AbstractFloat},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1);
  kwargs...)

  in_dim = num_dims(model)
  _buildFluxELM(in_dim,nodes_per_hidden_layer,σ_per_layer,out_dim,T,layer_wise_bias; kwargs...)
end

function _buildFluxELM(
  in_dim::Int,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{<:Number},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(nodes_per_hidden_layer)+1);
  kwargs...)

  throw("Accepting either Float32 or Float64 floating point types only!")
end

function _buildFluxELM(
  in_dim::Int,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float64},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(nodes_per_hidden_layer)+1);
  kwargs...)

  Flux.f64(_buildFluxELM(in_dim,nodes_per_hidden_layer,σ_per_layer,out_dim,Float32,layer_wise_bias;kwargs...))
end

function _buildFluxELM(
  in_dim::Int,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float32},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(nodes_per_hidden_layer)+1);
  kwargs...)

  Gridap.Helpers.@notimplemented
end

function buildFFNN(
  model::Gridap.Geometry.DiscreteModel,
  ::FluxJLFFNN,
  args...;
  kwargs...)

  in_dim = num_dims(model)
  _buildFluxFFNN(in_dim,args...; kwargs...)
end

export buildFFNN

function _buildFluxFFNN(
  in_dim::Int,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{<:Number},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(nodes_per_hidden_layer)+1);
  kwargs...)

  throw("Accepting either Float32 or Float64 floating point types only!")
end

function _buildFluxFFNN(
  in_dim::Int,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float64},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1);
  kwargs...)

  Flux.f64(_buildFluxFFNN(in_dim,nodes_per_hidden_layer,σ_per_layer,out_dim,Float32,layer_wise_bias;kwargs...))
end

# no mention of Float type defaults to Float32
function _buildFluxFFNN(
  in_dim::Int,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(nodes_per_hidden_layer)+1);
  kwargs...)

  _buildFluxFFNN(
  in_dim,
  nodes_per_hidden_layer,
  σ_per_layer,
  out_dim,
  Float32,
  layer_wise_bias;
  kwargs...)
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
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float32},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(nodes_per_hidden_layer)+1);
  param_init::Function = Flux.glorot_uniform,
  random_seed::Int = -1,
  rng::Random.AbstractRNG = Flux.default_rng_value(),
  param_init_kwargs...)

  rng_param_init = seed_param_init_rng!(rng, param_init, random_seed; param_init_kwargs...)

  num_hidden_layers = length(nodes_per_hidden_layer)

  if num_hidden_layers == length(σ_per_layer)
    σ_final = identity
  else
    Gridap.Helpers.@check num_hidden_layers == length(σ_per_layer) - 1
    σ_final = σ_per_layer[end]
  end

  Gridap.Helpers.@check length(layer_wise_bias) == num_hidden_layers + 1

  nn = Flux.Chain()

  if num_hidden_layers == 0
    nn = Flux.Chain(nn...,Flux.Dense(in_dim,out_dim,σ_final,bias=layer_wise_bias[end],init=rng_param_init))
    return nn
  end

  rng_param_init = seed_param_init_rng!(rng, param_init, random_seed; param_init_kwargs...)

  nn = Flux.Chain(nn...,Flux.Dense(in_dim,nodes_per_hidden_layer[1],σ_per_layer[1],bias=layer_wise_bias[1],init=rng_param_init))

  for i in 1:num_hidden_layers-1
    rng_param_init = seed_param_init_rng!(rng, param_init, random_seed; param_init_kwargs...)
    nn = Flux.Chain(nn...,Flux.Dense(nodes_per_hidden_layer[i],nodes_per_hidden_layer[i+1],σ_per_layer[i+1],bias=layer_wise_bias[i+1],init=rng_param_init))
  end

  rng_param_init = seed_param_init_rng!(rng, param_init, random_seed; param_init_kwargs...)

  nn = Flux.Chain(nn...,Flux.Dense(nodes_per_hidden_layer[end],out_dim,σ_final, bias=layer_wise_bias[end],init=rng_param_init)) # identity activation by default
  nn
end

# since we need not adapt the polynomial features to the Polytope we
# do not need to use the Gridap basis functions

# idea of using Combinatorics is taken from https://discourse.julialang.org/t/generation-of-multivariate-polynomial-basis-with-given-degree/60757/3

# It is better to take the indices from Gridap too for consistency with
# projection values of monomials -- TO DO, good to have before enrichment
# is planned to be done

"""
  n ∈ N: length of array, i.e., x ∈ Rⁿ
  d ∈ N: degree
  The monomials have no bias, i.e. no constant part.
  Has been optimized for memory.

  usage example
  p = PolynomialFeatures(Float64,2,1)
  nn1 = Flux.Chain(p, Flux.Dense(2,3,tanh),Flux.Dense(3,1))

  # above is similar to
  k(x) = [x[1],x[2]]
  nn2 = Flux.Chain(k,nn1[2:end]...)

  p can be declared once and reused
"""
struct PolynomialFeatures{S,E,M} #,V}
  exponents::E
  scale::M
  n::Int
  d::Int
  l::Int
  # cache::V # can also use SVector here if required

  # Pₖ space of polynomials
  # usually used for simplices
  function PolynomialFeatures(n::Int,d::Int,::Type{Val{:Pₖ}},scale::Matrix; const_term::Bool=false)
    _exponents = collect(multiexponents(n, d))
    tmp = 1-Int(const_term)
    for k in d-1:-1:tmp
      _exponents = [_exponents...,collect(multiexponents(n, k))...]
    end
    l = length(_exponents)
    exponents = Vector{SVector{n,Int}}(undef,l)
    exponents .= _exponents
    # cache = Vector{T}(undef,length(exponents))
    # new{typeof(exponents),typeof(cache)}(exponents,n,d,l,cache)
    nterms = l+Int(const_term)
    new{:Pₖ,typeof(exponents),typeof(scale')}(exponents,scale',n,d,nterms)
  end

  # Qₖ space of polynomials, Pascal's triangle
  # usually used for quads
  function PolynomialFeatures(n::Int,d::Int,::Type{Val{:Qₖ}},scale::Matrix;const_term::Bool=true)
    nterms = (d+1)^n
    exponents = zeros(SVector{n,Int},0)
    sizehint!(exponents,nterms)
    orders = NTuple{n,Int}(Fill(d+1,n))
    cindices = CartesianIndices(orders)

    for c in eachindex(cindices)
      s = SVector(c.I .- 1)
      push!(exponents,s)
    end
    if(!const_term)
      popfirst!(exponents)
      nterms = nterms-1
    end

    # check if the sizes are compatible for matrix multiplication
    scaleT = scale'
    Gridap.Helpers.@check size(scaleT,2) == length(exponents)

    new{:Qₖ,typeof(exponents),typeof(scaleT)}(exponents,scaleT,n,d,nterms)
  end
end

PolynomialFeatures(n::Int, d::Int, sym::Symbol, scale::Matrix; kwargs...) = PolynomialFeatures(n::Int, d::Int, Val{sym}, scale::Matrix; kwargs...)

# internal cache in PolynomialFeatures in dangerous because only one
# instance of PolynomialFeatures is shared across all the neural networks

# we can use the cache function below but length check happens again
function (p::PolynomialFeatures)(x::AbstractVector{T}) where T
  Gridap.Helpers.@check length(x) == p.n
  tmp = Vector{T}(undef,p.l)
  count = 1
  @inbounds for expon in p.exponents
    tmp[count] = T(1.0)
    for i in 1:p.n
      @inbounds tmp[count] *= x[i]^expon[i]
    end
    count += 1
  end
  p.scale*tmp # p.scale is already transposed
end

function (p::PolynomialFeatures)(cache::AbstractVector{T},x::AbstractVector{T}) where T
  Gridap.Helpers.@check length(x) == p.n
  count = 1
  @inbounds for expon in p.exponents
    cache[count] = T(1.0)
    for i in 1:p.n
      @inbounds cache[count] *= x[i]^expon[i]
    end
    count += 1
  end
end

# no-inplace operations, what we can do is we can also perform Matrix Vector
# operations instead of assembling a whole matrix and performing matrix-matrix
# operations, but the later is definitely faster
# we can also use the Gridap cache machinery here
function (p::PolynomialFeatures)(x::AbstractMatrix{T}) where T
  Gridap.Helpers.@check size(x,1) == p.n
  tmp = Matrix{T}(undef,p.l,size(x,2))
  for i in 1:size(x,2)
    p(view(tmp,:,i),view(x,:,i))
  end
  p.scale*tmp # if p.scale is square we can do in-place here
end

function _buildFluxFFNN(
  poly_features::PolynomialFeatures,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{<:Number},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1);
  kwargs...)

  throw("Accepting either Float32 or Float64 floating point types only!")
end

function _buildFluxFFNN(
  poly_features::PolynomialFeatures,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float64},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1);
  kwargs...)

  Flux.f64(_buildFluxFFNN(poly_features,nodes_per_hidden_layer,σ_per_layer,out_dim,Float32,layer_wise_bias; kwargs...))
end

"""
  For only polynomial model
  buildFluxNN(p,Int[],Function[],1,Float32)
"""
function _buildFluxFFNN(
  poly_features::PolynomialFeatures, # has input dimension info, from model
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float32},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(nodes_per_hidden_layer)+1);
  param_init::Function = Flux.glorot_uniform,
  random_seed::Int = -1,
  rng::Random.AbstractRNG = Flux.default_rng_value(),
  param_init_kwargs...)

  rng_param_init = seed_param_init_rng!(rng, param_init, random_seed; param_init_kwargs...)

  num_hidden_layers = length(nodes_per_hidden_layer)

  if num_hidden_layers == length(σ_per_layer)
    σ_final = identity
  else
    Gridap.Helpers.@check num_hidden_layers == length(σ_per_layer) - 1
    σ_final = σ_per_layer[end]
  end

  Gridap.Helpers.@check length(layer_wise_bias) == num_hidden_layers + 1
  in_dim = poly_features.l

  nn = Flux.Chain(poly_features)

  if num_hidden_layers==0
    nn = Flux.Chain(nn...,Flux.Dense(in_dim,out_dim,σ_final,bias=layer_wise_bias[end], init=rng_param_init))
    return nn
  end

  nn = Flux.Chain(nn...,Flux.Dense(in_dim,nodes_per_hidden_layer[1],σ_per_layer[1],bias=layer_wise_bias[1], init=rng_param_init))

  for i in 2:num_hidden_layers
    rng_param_init = seed_param_init_rng!(rng, param_init, random_seed; param_init_kwargs...)
    nn = Flux.Chain(nn...,Flux.Dense(nodes_per_hidden_layer[i],nodes_per_hidden_layer[i+1],σ_per_layer[i+1],bias=layer_wise_bias[i], init=rng_param_init))
  end

  rng_param_init = seed_param_init_rng!(rng, param_init, random_seed; param_init_kwargs...)

  nn = Flux.Chain(nn...,Flux.Dense(nodes_per_hidden_layer[end],out_dim,σ_final, bias=layer_wise_bias[end], init=rng_param_init)) # identity activation by default
  nn
end

# end # module
