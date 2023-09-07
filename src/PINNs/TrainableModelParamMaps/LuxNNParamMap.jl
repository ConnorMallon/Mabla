# LuxNNParamMap functionality

abstract type LuxNNParamMap{NTS,M,P,T,N<:NeuralNetwork{LuxJLNN},SG} <: NNParamMap{NTS,M,P,T,N,SG} end

"""
This the NNParamMap based on Lux whose trainable state is constant i.e. no
dropouts, changes to the neural network architecture etc.
"""
struct LuxCTSNNParamMap{
  M,P,T,N,SG,S,A
  } <: LuxNNParamMap{ConstantTrainableState,M,P,T,N,SG}

  model::M
  st::S
  ax::A # structure information of `ps` to reshape a flat vector
  in_dim::Int
  out_dim::Int
  nfree::Int
  ∂ₓ::SG
end

function LuxCTSNNParamMap(
  dsnn::DestructuredLuxNNwithCTS{M,P,T,N,S},
  ∂ₓ::SG
  ) where {M,P,T,N,S,SG<:SpatialCompatibleDiffTool}

  ax = getaxes(dsnn.ps)
  A = typeof(ax)
  nfree = Lux.parameterlength(dsnn.model) # length(m.ps)
  θ = collect(dsnn.ps)
  Pnew = typeof(θ)

  LuxCTSNNParamMap{M,Pnew,T,N,SG,S,A}(dsnn.model, dsnn.st, ax, dsnn.in_dim, dsnn.out_dim, nfree, ∂ₓ)
end

NNParamMap(m::DestructuredLuxNN) = LuxNNParamMap(m)
NNParamMap(m::DestructuredLuxNN,args...;kwargs...) = LuxNNParamMap(m,args...;kwargs...)

function LuxNNParamMap(
  nnmodel::Lux.LuxCore.AbstractExplicitLayer,args...;kwargs...)

  dsnn = DestructuredLuxNN(nnmodel,args...;kwargs...)
  LuxNNParamMap(dsnn)
end

function LuxNNParamMap(dsnn::DestructuredLuxNNwithCTS)
  LuxCTSNNParamMap(dsnn)
end

function LuxNNParamMap(
  dsnn::DestructuredLuxNNwithCTS,
  ∂ₓ::SG) where SG<:SpatialCompatibleDiffTool
  LuxCTSNNParamMap(dsnn,∂ₓ)
end

function LuxCTSNNParamMap(dsnn::DestructuredLuxNNwithCTS)
  ∂ₓ = ForwardDiffJL(dsnn.in_dim)
  LuxCTSNNParamMap(dsnn,∂ₓ)
end

function NNParamMap(
  nnmodel::Lux.LuxCore.AbstractExplicitLayer,args...;kwargs...)

  LuxNNParamMap(nnmodel,args...;kwargs...)
end

# no check on θ compatibility with ps is done
# function (a::LuxNNParamMap)(θ::AbstractVector{T}) where {T<:Number}
#   θ_ = ComponentArray(θ, a.ax)
#   nnfield = LuxNNField(a, θ_)
#   nnfield
# end

# function (a::LuxNNParamMap)(θ::NamedTuple)
#   θ_ = ComponentArray(θ)
#   nnfield = LuxNNField(a, θ_)
#   nnfield
# end

function (npm::LuxNNParamMap{ConstantTrainableState})(
  θ::ComponentArray{T}, x::Point) where T<:Number

  y,_ = Lux.apply(npm.model, get_array(x), θ, npm.st) # state remains fixed
  y
end

# function (a::LuxNNParamMap{MutatingTrainableState})(
#   θ::ComponentArray{T}, x::Point) where T<:Number

#   y,st = Lux.apply(a.model, get_array(x), θ, a.st[])
#   a.st[] = st # updating the state, AD needs to ignore it
#   # possibly, ChainRulesCore.@ignore_derivatives a.st[] = st_
#   # which has to be acknowledged by ForwardDiff and ReverseDiff
#   y
# end

# no check on θ compatibility with ps is done
function (a::LuxNNParamMap)(θ::AbstractVector{T}, x::Point) where T<:Number
  θ_ = ComponentArray(θ,a.ax)
  a(θ_,x)
end

# The functions below should be ignored by AD tools
# probably a good way is to be ignored by ChainRulesCore and indicate to other
# ADs that rules from ChainRulesCore has to be respected.
# this anyways needs to be done to accommodate Wei's custom rrules
# function update_state!(
#   m::LuxNNParamMap{MutatingTrainableState}, st::NamedTuple)

#   m.st[] = st
# end

# since it is a Ref LuxNNParamMap st is also updated.
# function update_state!(
#   m::LuxNNField{MutatingTrainableState}, st::NamedTuple)

#   m.st[] = st
# end
