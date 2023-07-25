"""
  This Trainable model is specific to Lux.jl Dense neural networks (fully
  connected MLPs) and the related functionalities. We leverage destructure
  functionality to have mixed gradients woking with ForwardDiff.jl,
  ReverseDiff.jl and use Flux.jl/Optimisers.jl and Optim.jl for optimization.

  Do we need to rebuild this everytime, rather have ps as reference too
  and just update it? Possibly this can be accomplished by storing the
  cell_field (i.e. AbstractVector of CellFields) in the NNSpace.
"""
struct LuxNNField{NTS,T,D,P,NPM,M,S,B,A} <: NNField{NTS,M,P,T}
  model::M
  ps::P
  st::S
  update_state::B
  ax::A
  nfree :: Int
  in_dim :: Int
  out_dim :: Int

  function LuxNNField(
    nnpsmap::LuxNNParamMap{NTS,_T,_P,M,S,A},
    ps::ComponentArray{T}) where {NTS,_T,_P,M,S,A,T}

    @Gridap.Helpers.check length(ps) == nnpsmap.nfree
    P = typeof(ps)
    NPM = typeof(nnpsmap)

    new{NTS,T,nnpsmap.out_dim,P,NPM,M,S,A}(nnpsmap.model,ps,nnpsmap.st,nnpsmap.ax,nnpsmap.nfree,nnpsmap.in_dim,nnpsmap.out_dim)
  end
end

function LuxNNField(nn::N, args...;kwargs...
  ) where N <: Lux.LuxCore.AbstractExplicitLayer

  bblocks = LuxNNBuildingBlocks(nn,args...,;kwargs...)
  LuxNNField(bblocks)
end

function LuxNNField(bblocks::LuxNNBuildingBlocks)
  nnparammap = LuxNNParamMap(bblocks)
  LuxNNField(nnparammap,get_params(bblocks))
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
  f.ps
end

function num_params(f::LuxNNField)
  f.nfree
end

function update_field!(f::LuxNNField{NTS,T}, v::AbstractVector{T}) where {NTS,T}
  ca = ComponentArray(v,f.ax)
  update_field!(f,ca)
end

function update_field!(f::LuxNNField{NTS,T}, ca::ComponentArray{T}) where {NTS,T}
  Gridap.Helpers.@check f.nfree == length(ca)
  f.ps .= ca
end
