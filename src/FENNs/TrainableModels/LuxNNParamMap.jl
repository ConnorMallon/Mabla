# LuxNNParamMap functionality

"""
As a first implementation, we assume that the state of the NN is fixed,
for example, there are no dropouts which alter the state.
"""
struct LuxNNParamMap{
  NTS,T,P,M<:Lux.LuxCore.AbstractExplicitLayer,S,A} <: NNParamMap{NTS,M,T,P}

  model::M
  st::S
  ax::A # structure information of `ps` to reshape a flat vector
  in_dim::Int
  out_dim::Int
  nfree::Int
end

function LuxNNParamMap(m::LuxNNBuildingBlocks{NTS,M,P,S,T}) where {NTS,M,P,S,T}
  if NTS isa MutatingTrainableState
    st_ = Ref(m.st)
    S_ = typeof(st_)
  elseif NTS isa ConstantTrainableState
    st_ = st
    S_ = typeof(st)
  else
    throw(error("`NTS` type parameter should be either `MutatingTrainableState` or `ConstantTrainableState`"))
  end

  ax = getaxes(ps)
  A = typeof(ax)

  nfree = Lux.parameterlength(m.model) # length(m.ps)
  LuxNNParamMap{NTS,T,P,M,S_,A}(m.model, st_, m.ax, m.in_dim, m.out_dim, nfree)
end

NNParamMap(m::LuxNNBuildingBlocks) = LuxNNParamMap(m)

function LuxNNParamMap(
  nnmodel::Lux.LuxCore.AbstractExplicitLayer,args...;kwargs...)

  blocks = LuxNNBuildingBlocks(nnmodel,args...;kwargs...)
  LuxNNParamMap(blocks)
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
  nnfield = LuxNNField(a, θ)
  nnfield
end

# no check on θ compatibility with ps is done
function (a::LuxNNParamMap)(θ::AbstractVector{T}) where {T<:Number}
  θ_ = ComponentArray(θ, a.ax)
  nnfield = LuxNNField(a, θ_)
  nnfield
end

function (a::LuxNNParamMap)(θ::NamedTuple)
  θ_ = ComponentArray(θ)
  nnfield = LuxNNField(a, θ_)
  nnfield
end

function (a::LuxNNParamMap{ConstantTrainableState})(
  θ::ComponentArray{T}, x::Point) where T<:Number

  y,_ = Lux.apply(a.model, get_array(x), θ, a.st) # state remains fixed
  y
end

function (a::LuxNNParamMap{MutatingTrainableState})(
  θ::ComponentArray{T}, x::Point) where T<:Number

  y,st = Lux.apply(a.model, get_array(x), θ, a.st[])
  a.st[] = st # updating the state, AD needs to ignore it
  # possibly, ChainRulesCore.@ignore_derivatives a.st[] = st_
  # which has to be acknowledged by ForwardDiff and ReverseDiff
  y
end

# no check on θ compatibility with ps is done
function (a::LuxNNParamMap)(θ::AbstractVector{T}, x::Point) where T<:Number
  θ_ = ComponentArray(θ,a.ax)
  a(θ_,x)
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

# The functions below should be ignored by AD tools
# probably a good way is to be ignored by ChainRulesCore and indicate to other
# ADs that rules from ChainRulesCore has to be respected.
# this anyways needs to be done to accommodate Wei's custom rrules
function update_state!(
  m::LuxNNParamMap{MutatingTrainableState}, st::NamedTuple)

  m.st[] = st
end

# since it is a Ref LuxNNParamMap st is also updated.
function update_state!(
  m::LuxNNField{MutatingTrainableState}, st::NamedTuple)

  m.st[] = st
end

