using Gridap.Arrays
# using Mabla.FluxNNUtils

abstract type NNParamMap{T,V} <: Gridap.Arrays.Map end

struct FluxNNParamMap{T,V,D<:Optimisers.Restructure} <: NNParamMap{T,V}
  dsnn::D
  in_dim::Int
  out_dim::Int
  nfree::Int
end

"""
  nn should be a Flux Dense Chain i.e. fully connected MLP neural network
"""
function FluxNNParamMap(nn::F) where F<:Flux.Chain
  pair = FluxNNModelParamsPair(nn)
  T = eltype(pair.ps) # origin ftype of the nn
  V = typeof(pair.ps)
  D = typeof(pair.model)
  nfree = length(pair.ps)

  if nn.layers[1] isa PolynomialFeatures
    in_dim = nn.layers[1].n
  else
    in_dim = size(nn.layers[1].weight,2)
  end
  out_dim = size(nn.layers[end].bias,1)

  FluxNNParamMap{T,V,D}(pair.model,in_dim,out_dim,nfree)
end

NNParamMap(nn::F) where F<:Flux.Chain = FluxNNParamMap(nn)

function NNParamMap(pair::FluxNNModelParamsPair)
  T = eltype(pair.ps) # origin ftype of the nn
  V = typeof(pair.ps)
  D = typeof(pair.model)
  nfree = num_free_dofs(pair.model)
  FluxNNParamMap{T,V,D}(pair.model,pair.in_dim,pair.out_dim,nfree)
end

Gridap.FESpaces.num_free_dofs(model::Optimisers.Restructure) = model.length

function Gridap.Arrays.return_cache(
  a::FluxNNParamMap, θ::Vector{T}) where T<:Number
  nothing
end

function Gridap.Arrays.evaluate!(
  cache, a::FluxNNParamMap, θ::AbstractVector{T}) where T<:Number
  a(θ)
end

function (a::FluxNNParamMap)(θ::AbstractVector{T}) where {T<:Number}
  nnfield = FluxNNField(a,θ)
  nnfield
end

function (a::FluxNNParamMap)(θ::AbstractVector{T}, x::Point) where T<:Number
  nn = a.dsnn(θ)
  nn(x)
end
