abstract type FluxNNParamMap{NTS,M,P,T,N<:NeuralNetwork{FluxJLNN},SG} <: NNParamMap{NTS,M,P,T,N,SG} end

struct FluxCTSNNParamMap{
  M<:Union{Flux.Chain,Flux.Parallel},P,T,N,SG} <: FluxNNParamMap{ConstantTrainableState,M,P,T,N,SG}

  model::Optimisers.Restructure{M}
  in_dim::Int
  out_dim::Int
  nfree::Int
  ∂ₓ::SG

  function FluxCTSNNParamMap(
    b::DestructuredFluxNNwithCTS{M,P,T,N},
    ∂ₓ::SG) where {M,P,T,N,SG<:SpatialCompatibleDiffTool}

    new{M,P,T,N,SG}(b.model, b.in_dim, b.out_dim, b.model.length,∂ₓ)
  end
end

function FluxCTSNNParamMap(nn::FluxFFNN, ∂ₓ::DiffTool)
  dsnn = DestructedFluxNN(nn)
  FluxNNParamMap(dsnn,∂ₓ)
end

function FluxCTSNNParamMap(nn::FluxFFNN)
  dsnn = DestructedFluxNN(nn)
  FluxCTSNNParamMap(dsnn)
end

function FluxCTSNNParamMap(dsnn::DestructuredFluxNNwithCTS)
  ∂ₓ = ForwardDiffJL(dsnn.in_dim)
  FluxCTSNNParamMap(dsnn,∂ₓ)
end

function NNParamMap(nn::FluxFFNN,args...;kwargs...)
  dsnn = DestructedFluxNN(nn)
  FluxCTSNNParamMap(dsnn,args...;kwargs...)
end

function FluxNNParamMap(dsnn::DestructuredFluxNNwithCTS,args...;kwargs...)
  FluxCTSNNParamMap(dsnn,args...;kwargs...)
end

function NNParamMap(dsnn::DestructuredFluxNNwithCTS,args...;kwargs...)
  FluxCTSNNParamMap(dsnn,args...;kwargs...)
end

Gridap.FESpaces.num_free_dofs(model::Optimisers.Restructure) = model.length

function Gridap.Arrays.return_cache(
  a::FluxCTSNNParamMap, θ::Vector{T}) where T<:Number
  nothing
end

function Gridap.Arrays.evaluate!(
  cache, a::FluxCTSNNParamMap, θ::AbstractVector{T}) where T<:Number
  a(θ)
end

function (a::FluxCTSNNParamMap)(θ::AbstractVector{T}, x::Point) where T<:Number
  nn = a.model(θ)
  nn(get_array(x))
end
