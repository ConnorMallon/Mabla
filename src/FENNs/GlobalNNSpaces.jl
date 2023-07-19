import Base: getproperty
import Gridap.CellData: CellField, PhysicalDomain, ReferenceDomain
import Gridap.FESpaces: get_vector_type

abstract type GenericParametricSpace <: Mabla.MablaType end

abstract type NNSpace <: GenericParametricSpace end

abstract type GlobalNNSpace <:  NNSpace end

abstract type ReferenceNNModel{D} <: Mabla.MablaType end

"""
  This is to package the NNParamMap and the domain_style, as having a domain
  style for the SingleFieldGlobalNNSpace probably doesn't make sense, although
  at present, we naturally associate it to the PhysicalDomain()

  ReferenceNNModel doesn't have to do anything with reference element.

  This is a global analog of the ReferenceNNE, but with the NN being of
  global reach and not attached to any polytope information, to think:
  probably can already attach it to a triangulation
"""
struct GenericGlobalRefNNModel{NPM,MTS,V,T,D} <: ReferenceNNModel{D}
  nn_model::NPM
  domain_style::Gridap.CellData.DomainStyle

  function GenericGlobalRefNNModel(
    nn_model::NNParamMap{MTS,M,V,T};
    domain_style::Gridap.CellData.DomainStyle = PhysicalDomain()
    ) where {MTS,M,V,T}

    NPM = typeof(nn_model)
    D = nn_model.in_dim
    new{MTS,NPM,V,T,D}(nn_model, domain_style)
  end
end

# using NNBuildingBlocks is preferred
function GenericGlobalRefNNModel(
  nn::F;
  domain_style::Gridap.CellData.DomainStyle = PhysicalDomain()
  ) where F <: Union{Flux.Chain,Flux.Parallel}

  nn_model = FluxNNParamMap(nn)
  GenericGlobalRefNNModel(nn_model,domain_style=domain_style)
end

function GenericGlobalRefNNModel(
  nn::F, args...;
  domain_style::Gridap.CellData.DomainStyle = PhysicalDomain(),
  kwargs...) where F <: Lux.LuxCore.AbstractExplicitLayer

  nn_model = LuxNNParamMap(nn,args...;kwargs...)
  GenericGlobalRefNNModel(nn_model,domain_style=domain_style)
end

function GenericGlobalRefNNModel(
  nn::N;
  domain_style::Gridap.CellData.DomainStyle = PhysicalDomain()
  ) where N <: NNBuildingBlocks

  nn_model = NNParamMap(nn)
  GenericGlobalRefNNModel(nn_model;domain_style=domain_style)
end

function Base.getproperty(nn::GenericGlobalRefNNModel, sym::Symbol)
  if sym == :ndofs
    return nn.nn_model.nfree
  else
    getfield(nn,sym)
  end
end

struct SingleFieldGlobalNNSpace{NPM,MTS,V} <: GlobalNNSpace
  vector_type::Type{V}
  globalrefnn::GenericGlobalRefNNModel{NPM,MTS}
  trian::Gridap.Triangulation
  conf::Gridap.ReferenceFEs.Conformity
  ndofs::Integer
  dirichlet_cells::AbstractArray
  cell_is_dirichlet::AbstractArray

  function SingleFieldGlobalNNSpace(
    refnn::GenericGlobalRefNNModel{NPM,MTS,T,V,D},
    trian::Triangulation) where {NPM,MTS,T,V,D}

    Gridap.Helpers.@check num_dims(trian) == D "NN input dimension doesn't match with that of the provided triangulation"
    conf = Gridap.ReferenceFEs.H1Conformity()
    diri_cells = Int32[]
    cell_is_diri = Fill(false,num_cells(trian))
    ndofs = refnn.ndofs
    new{NPM,MTS,V}(V,refnn,trian,conf,ndofs,diri_cells,cell_is_diri)
  end
end

function SingleFieldGlobalNNSpace(
  nn::N,
  trian::Triangulation;
  domain_style::Gridap.CellData.DomainStyle = PhysicalDomain()
  ) where N <: NNBuildingBlocks

  refnn = GenericGlobalRefNNModel(nn;domain_style=domain_style)
  SingleFieldGlobalNNSpace(refnn,trian)
end

function SingleFieldGlobalNNSpace(
  nn::F,
  trian::Triangulation;
  domain_style::Gridap.CellData.DomainStyle = Gridap.CellData.PhysicalDomain()
  ) where F <: Union{Flux.Chain,Flux.Parallel}

  refnn = GenericGlobalRefNNModel(nn;domain_style=domain_style)
  SingleFieldGlobalNNSpace(refnn,trian)
end

function SingleFieldGlobalNNSpace(
  nn::F,args...,
  trian::Triangulation;
  domain_style::Gridap.CellData.DomainStyle = PhysicalDomain(),
  kwargs...) where F <: Lux.LuxCore.AbstractExplicitLayer

  refnn = GenericGlobalRefNNModel(nn,args...;domain_style=domain_style,kwargs...)
  SingleFieldGlobalNNSpace(refnn,trian)
end

# we can probably have an NNSpace constructor with a GlobalNNTrial or equiv
# where we can choose beween cellwise and global case, but this is just a
# convenience constructor, can be done later.

# this possibly requires a check if θ is an abstract array container of type V
# but not the floating point type used - so that AD can propagate through
function Gridap.CellData.CellField(𝓝::SingleFieldGlobalNNSpace, θ::AbstractVector)
  nnfield = 𝓝.globalrefnn.nn_model(θ)
  s = size(get_cell_map(𝓝.trian))
  cell_field = Fill(nnfield,s)
  Gridap.CellData.GenericCellField(cell_field,𝓝.trian,𝓝.globalrefnn.domain_style)
end

function (𝓝::SingleFieldGlobalNNSpace)(θ::AbstractVector)
  cf = CellField(𝓝, θ)
  cf
end

function Gridap.FESpaces.num_free_dofs(𝓝::SingleFieldGlobalNNSpace)
  𝓝.ndofs
end

function Gridap.FESpaces.FEFunction(
  𝓝::SingleFieldGlobalNNSpace, θ::AbstractVector)

  CellField(𝓝, θ)
end

get_vector_type(𝓝::SingleFieldGlobalNNSpace{MTS,NPM,V}) where {MTS,NPM,V} = V
