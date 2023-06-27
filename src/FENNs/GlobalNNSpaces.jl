import Base: getproperty
import Gridap.CellData: CellField
import Gridap.FESpaces: get_vector_type

abstract type GenericParametricSpace <: Mabla.MablaType end

abstract type NNSpace <: GenericParametricSpace end

abstract type GlobalNNSpace <:  NNSpace end

abstract type ReferenceNN{D} <: Mabla.MablaType end

"""
  This is to package the NNParamMap and the domain_style, as having a domain
  style for the SingleFieldGlobalNNSpace probably doesn't make sense, although
  at present, we naturally associate it to the PhysicalDomain()

  ReferenceNN doesn't have to do anything with reference element.
"""
struct GenericGlobalRefNN{NPM,T,V,D} <: ReferenceNN{D}
  nn_model::NPM
  domain_style::Gridap.CellData.DomainStyle

  function GenericGlobalRefNN(
    nn_model::NNParamMap{T,V},
    ds::Gridap.CellData.DomainStyle = Gridap.CellData.PhysicalDomain()
    ) where {T,V}

    NPM = typeof(nn_model)
    D = nn_model.in_dim
    new{NPM,T,V,D}(nn_model, ds)
  end
end

function GenericGlobalRefNN(
  nn::F,
  ds::Gridap.CellData.DomainStyle = Gridap.CellData.PhysicalDomain()
  ) where F <: Flux.Chain

  nn_model = NNParamMap(nn)
  GenericGlobalRefNN(nn_model,ds)
end

function GenericGlobalRefNN(
  nnbasispair::NNModelParamsPair,
  ds::Gridap.CellData.DomainStyle = Gridap.CellData.PhysicalDomain())

  nn_model = NNParamMap(nnbasispair)
  GenericGlobalRefNN(nn_model,ds)
end

function Base.getproperty(nn::GenericGlobalRefNN, sym::Symbol)
  if sym == :ndofs
    return nn.nn_model.nfree
  else
    getfield(nn,sym)
  end
end

struct SingleFieldGlobalNNSpace{NPM,V} <: GlobalNNSpace
  vector_type::Type{V}
  globalrefnn::GenericGlobalRefNN{NPM}
  trian::Gridap.Triangulation
  conf::Gridap.ReferenceFEs.Conformity
  ndofs::Integer
  dirichlet_cells::AbstractArray
  cell_is_dirichlet::AbstractArray

  function SingleFieldGlobalNNSpace(
    refnn::GenericGlobalRefNN{NPM,T,V,D},
    trian::Triangulation) where {NPM,T,V,D}

    Gridap.Helpers.@check num_dims(trian) == D "NN input dimension doesn't match with that of the provided triangulation"
    conf = Gridap.ReferenceFEs.H1Conformity()
    diri_cells = Int32[]
    cell_is_diri = Fill(false,num_cells(trian))
    ndofs = refnn.ndofs
    new{NPM,V}(V,refnn,trian,conf,ndofs,diri_cells,cell_is_diri)
  end
end

function SingleFieldGlobalNNSpace(
  nnbasispair::NNModelParamsPair,
  trian::Triangulation,
  ds::Gridap.CellData.DomainStyle = Gridap.CellData.PhysicalDomain())

  refnn = GenericGlobalRefNN(nnbasispair,ds)
  SingleFieldGlobalNNSpace(refnn,trian)
end

function SingleFieldGlobalNNSpace(
  nn::F,
  trian::Triangulation,
  ds::Gridap.CellData.DomainStyle = Gridap.CellData.PhysicalDomain()
  ) where F <: Flux.Chain

  refnn = GenericGlobalRefNN(nn,ds)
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

function get_vector_type(𝓝::SingleFieldGlobalNNSpace{NPM,V}) where {NPM,V}
  V
end 
