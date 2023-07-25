struct FluxNNParamMap{NTS,M<:Union{Flux.Chain,Flux.Parallel},P,T
  } <: NNParamMap{NTS,M,P,T}

  model::Optimisers.Restructure{M}
  in_dim::Int
  out_dim::Int
  nfree::Int

  function FluxNNParamMap(b::FluxNNBuildingBlocks{NTS,M,P,T}) where {NTS,M,P,T}
    new{NTS,M,P,T}(b.model, b.in_dim, b.out_dim, b.model.length)
  end
end

function FluxNNParamMap(nn::F) where F<:Union{Flux.Chain, Flux.Parallel}
  blocks = FluxNNBuildingBlocks(nn)
  FluxNNParamMap(blocks)
end

NNParamMap(nn::F) where F<:Union{Flux.Chain,Flux.Parallel} = FluxNNParamMap(nn)

NNParamMap(b::FluxNNBuildingBlocks) = FluxNNParamMap(b)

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

# Flux has automatic state update inside the Flux NN
function (a::FluxNNParamMap)(θ::AbstractVector{T}, x::Point) where T<:Number
  nn = a.model(θ)
  nn(get_array(x))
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
