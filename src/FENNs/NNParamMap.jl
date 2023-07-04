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
  pair = FluxNNBuildingBlocks(nn)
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

function NNParamMap(pair::FluxNNBuildingBlocks)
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
  nn(get_array(x))
end

# LuxNNParamMap functionality

"""
As a first implementation, we assume that the state of the NN is fixed,
for example, there are no dropouts which alter the state.
"""
struct LuxNNParamMap{
  T,V,M<:Lux.LuxCore.AbstractExplicitLayer,S,A} <: NNParamMap{T,V}

  nnmodel::M
  st::S
  ax::A
  in_dim::Int
  out_dim::Int
  nfree::Int
end

function LuxNNParamMap(m::LuxNNBuildingBlocks)
  T = eltype(m.ps)
  V = typeof(m.ps)
  M = typeof(m.model)
  S = typeof(m.st)
  A = typeof(m.ax)
  nfree = length(m.ps) # Lux.parameterlength(m.model)
  LuxNNParamMap{T,V,M,S,A}(m.model, m.st, m.ax, m.in_dim, m.out_dim, nfree)
end

NNParamMap(m::LuxNNBuildingBlocks) = LuxNNParamMap(m)

function LuxNNParamMap(
  nnmodel::Lux.LuxCore.AbstractExplicitLayer,args...;kwargs...)

  m = LuxNNBuildingBlocks(nnmodel,args...;kwargs...)
  LuxNNParamMap(m)
end

function NNParamMap(
  nnmodel::Lux.LuxCore.AbstractExplicitLayer,args...;kwargs...)

  LuxNNParamMap(nnmodel,args...;kwargs...)
end

function Gridap.Arrays.return_cache(a::LuxNNParamMap, θ::AbstractArray)
  nothing
end

function Gridap.Arrays.evaluate!(cache, a::LuxNNParamMap, θ::AbstractVector)
  a(θ)
end

function (a::LuxNNParamMap)(θ::ComponentArray{T}) where {T<:Number}
  nnfield = LuxNNField(a,θ)
  nnfield
end

# no check on θ compatibility with ps is done
function (a::LuxNNParamMap)(θ::AbstractVector{T}) where {T<:Number}
  θ_ = ComponentArray(θ,a.ax)
  nnfield = LuxNNField(a,θ_)
  nnfield
end

function (a::LuxNNParamMap)(θ::ComponentArray{T}, x::Point) where T<:Number
  y,_ = Lux.apply(a.nnmodel,get_array(x),θ,a.st)
  y
end

# no check on θ compatibility with ps is done
function (a::LuxNNParamMap)(θ::AbstractVector{T}, x::Point) where T<:Number
  θ_ = ComponentArray(θ,a.ax)
  y,_ = Lux.apply(a.nnmodel,get_array(x),θ_,a.st)
  y
end
