abstract type LuxNNField{
  NTS,T,D,V,SG<:DiffTool,NPM,M,P,S,A} <: NNField{NTS,T,D,NPM,V} end


"""
  This Trainable model is specific to Lux.jl Dense neural networks (fully
  connected MLPs) and the related functionalities. We leverage destructure
  functionality to have mixed gradients woking with ForwardDiff.jl,
  ReverseDiff.jl and use Flux.jl/Optimisers.jl and Optim.jl for optimization.

  Do we need to rebuild this everytime, rather have ps as reference too
  and just update it? Possibly this can be accomplished by storing the
  cell_field (i.e. AbstractVector of CellFields) in the NNSpace.
"""
struct LuxCTSNNField{
  T,D,V,SG,NPM,M,P,S,A
  } <: LuxNNField{ConstantTrainableState,T,D,V,SG,NPM,M,P,S,A}

  model::M
  ps::P
  θ::V
  st::S
  ax::A
  nfree :: Int
  in_dim :: Int
  out_dim :: Int
  ∂ₓ::SG

  function LuxCTSNNField(
    nnpsmap::LuxCTSNNParamMap{M,_P,_T,N,SG,S,A},
    θ::AbstractVector{T}
    ) where {M,_P,_T,N,SG,S,A,T}

    @Gridap.Helpers.check length(θ) == nnpsmap.nfree
    ps = ComponentArray(θ,nnpsmap.ax)
    P = typeof(ps)
    NPM = typeof(nnpsmap)
    V = typeof(θ)

    new{T,nnpsmap.out_dim,V,SG,NPM,M,P,S,A}(nnpsmap.model,ps,θ,nnpsmap.st,nnpsmap.ax,nnpsmap.nfree,nnpsmap.in_dim,nnpsmap.out_dim,nnpsmap.∂ₓ)
  end
end

function LuxNNField(dsnn::DestructuredLuxNN)
  nnparammap = LuxNNParamMap(dsnn)
  LuxNNField(nnparammap,get_params(dsnn))
end

function LuxNNField(nn::N, args...;kwargs...
  ) where N <: Lux.LuxCore.AbstractExplicitLayer

  dsnn = DestructuredLuxNN(nn,args...,;kwargs...)
  LuxNNField(dsnn)
end

function (a::LuxCTSNNParamMap)(θ::AbstractArray)
  Gridap.Arrays.evaluate(a,θ)
end

function Gridap.Arrays.return_cache(a::LuxCTSNNParamMap, θ::AbstractArray)
  nothing
end

function Gridap.Arrays.evaluate!(cache, a::LuxCTSNNParamMap, θ::AbstractVector)
  nnfield = LuxCTSNNField(a, θ)
  nnfield
end

function (nnfield::LuxNNField)(p::Point)
  x = get_array(p)
  nnfield(x)
end

function (nnfield::LuxNNField{ConstantTrainableState,T,1})(x::AbstractVector) where T
  y,_ = Lux.apply(nnfield.model, x, nnfield.ps, nnfield.st)
  y[1]
end

function (nnfield::LuxNNField{ConstantTrainableState})(x::AbstractVecOrMat)
  y,_ = Lux.apply(nnfield.model, x, nnfield.ps, nnfield.st)
  y
end

function (nnfield::LuxNNField{MutatingTrainableState,T,1})(x::AbstractVector) where T
  y,st = Lux.apply(nnfield.model, x, nnfield.ps, nnfield.st[])
  update_state!(nnfield,st)
  y[1]
end

function (nnfield::LuxNNField{MutatingTrainableState})(x::AbstractVecOrMat)
  y,st = Lux.apply(nnfield.model, x, nnfield.ps, nnfield.st[])
  update_state!(nnfield,st)
  y
end

function get_params(f::LuxNNField)
  f.θ
end

function get_lux_params(f::LuxNNField)
  f.ps
end

function num_params(f::LuxNNField)
  f.nfree
end

function get_∂ₓ(f::LuxNNField)
  f.∂ₓ
end

function update_field!(f::LuxNNField{NTS,T}, v::AbstractVector{T}) where {NTS,T}
  ca = ComponentArray(v,f.ax)
  update_field!(f,ca)
end

function update_field!(f::LuxNNField{NTS,T}, ca::ComponentArray{T}) where {NTS,T}
  Gridap.Helpers.@check f.nfree == length(ca)
  f.ps .= ca
end
