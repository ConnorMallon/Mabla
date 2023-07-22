using Gridap.Arrays
# using Mabla.FluxNNUtils

"""
Signifies the model that has parameters which are trainable, and
when particular parameters are passed returns a field i.e. something that
is evaluatable at the data objects (points)

NTS ((Mutating Trainable State))- Boolean to signify if the trainable state is
mutating, this can happen, for example if the network network has some dropout
layers
"""
abstract type TrainableModel{
  NTS<:NatureOfTrainableState,M,P,T} <: Gridap.Arrays.Map end

"""
  NNParamMap denotes a TrainableModel based on neural network

  NTS (Mutating Trainable State) - a Bool which signifies if the Trainable
    State is mutating, ex. dropout
  T - is the floating point type of the values in the parameter array
  V - type of the parameter array (usually a subtype of AbstractArray)
"""
abstract type NNParamMap{NTS,M,P,T} <: TrainableModel{NTS,M,P,T} end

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
