# some of the functionalities can be pushed to Mabla.jl

module MablaUtils

import Mabla
using Flux
using Optimisers

abstract type FluxJLNN <: MablaType end

"""
A fully connected feed forward NN constructed using Flux.jl
"""
struct FluxJLMLP <: FluxJLNN end

const FluxMLP = FluxJLMLP() # singleton pattern instance

abstract type GlobalNNSpace <: Mabla.MablaType end

struct SingleFieldGlobalNNSpace <: GlobalNNSpace
  dsnn::Optimisers.Restructure
  Ω::Gridap.Triangulation
end

function SingleFieldGlobalNNSpace(nn::Flux.Chain, Ω::Triangulation)
  _,dsnn = Optimisers.destructure(nn)
  SingleFieldGlobalNNSpace(dsnn,Ω)
end

function ReferenceNN(
  model::Gridap.Geometry.DiscreteModel,
  ::FluxJLMLP,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  T::Type{<:AbstractFloat},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1))

  in_dim = num_dims(model)
  buildFluxNN(in_dim,nodes_per_hidden_layer,σ_per_layer,out_dim,T,layer_wise_bias)
end

# From my meeting with Alberto, I has realised that I have missed the key
# one of the strengths of Gridap.jl which is usage of cache in evaluation
# of multiple points. For NN case we have already had it before in the
# NNField constructs, so even for global NN we have to leverage that.
function Gridap.CellData.CellField(𝓝::SingleFieldGlobalNNSpace, θ::Vector)
  nn = 𝓝.dsnn(θ)
  nnfunc(x) = nn(point(x))[1] # doesn't support cache
  cf = CellField(nnfunc,Ω)
  cf
end

abstract type GenericLoss <: Mabla.MablaType end

# probably this has to generalized to the weak residual case
struct SingleFieldGenericLoss{
  F<:Function,
  S<:Union{Gridap.FESpaces.SingleFieldFESpace, SingleFieldGlobalNNSpace}
  } <: GenericLoss

  loss::F
  𝓝::S
end

(l::SingleFieldGenericLoss)(uh::CellField) = l.loss(uh)

function (l::SingleFieldGenericLoss)(θ::Vector)
  uh = Gridap.CellData.CellField(l.𝓝,θ)
  l.loss(uh)
end

end # module
