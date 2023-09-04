import Base: getproperty
import Gridap.CellData: CellField, PhysicalDomain, ReferenceDomain
import Gridap.FESpaces: get_vector_type

abstract type GenericParametricSpace <: MablaType end

abstract type NNSpace <: GenericParametricSpace end

abstract type GlobalNNSpace <:  NNSpace end

abstract type ReferenceNNModel{D} <: MablaType end

"""
  This is to package the NNParamMap and the domain_style, as having a domain
  style for the SingleFieldGlobalNNSpace probably doesn't make sense, although
  at present, we naturally associate it to the PhysicalDomain()

  ReferenceNNModel doesn't have to do anything with reference element.

  This is a global analog of the ReferenceNNE, but with the NN being of
  global reach and not attached to any polytope information, to think:
  probably can already attach it to a triangulation
"""
struct GenericGlobalRefNNModel{
  NPM,NTS,P,T,D,SG<:DiffTool} <: ReferenceNNModel{D}

  nn_model::NPM
  domain_style::Gridap.CellData.DomainStyle

  function GenericGlobalRefNNModel(
    nn_model::NNParamMap{NTS,M,P,T,N,SG};
    domain_style::Gridap.CellData.DomainStyle = PhysicalDomain()
    ) where {NTS,M,P,T,N,SG}

    NPM = typeof(nn_model)
    D = nn_model.in_dim
    new{NPM,NTS,P,T,D,SG}(nn_model, domain_style)
  end
end

# using DestructuredNN is preferred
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
  ) where N <: DestructuredNN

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

struct SingleFieldGlobalNNSpace{NPM,NTS,V} <: GlobalNNSpace
  vector_type::Type{V}
  globalrefnn::GenericGlobalRefNNModel{NPM,NTS}
  trian::Gridap.Triangulation
  conf::Gridap.ReferenceFEs.Conformity
  ndofs::Integer
  dirichlet_cells::AbstractArray
  cell_is_dirichlet::AbstractArray

  function SingleFieldGlobalNNSpace(
    refnn::GenericGlobalRefNNModel{NPM,NTS,T,V,D},
    trian::Triangulation) where {NPM,NTS,T,V,D}

    Gridap.Helpers.@check num_dims(trian) == D "NN input dimension doesn't match with that of the provided triangulation"
    conf = Gridap.ReferenceFEs.H1Conformity()
    diri_cells = Int32[]
    cell_is_diri = Fill(false,num_cells(trian))
    ndofs = refnn.ndofs
    new{NPM,NTS,V}(V,refnn,trian,conf,ndofs,diri_cells,cell_is_diri)
  end
end

function SingleFieldGlobalNNSpace(
  npm::NNParamMap,
  trian::Triangulation;
  domain_style::Gridap.CellData.DomainStyle = PhysicalDomain())

  refnn = GenericGlobalRefNNModel(npm;domain_style=domain_style)
  SingleFieldGlobalNNSpace(refnn,trian)
end



function SingleFieldGlobalNNSpace(
  nn::N,
  trian::Triangulation;
  domain_style::Gridap.CellData.DomainStyle = PhysicalDomain()
  ) where N <: DestructuredNN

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
  nn::F,
  trian::Triangulation;
  domain_style::Gridap.CellData.DomainStyle = PhysicalDomain(),
  kwargs...) where F <: NeuralNetwork{LuxJLNN}

  refnn = GenericGlobalRefNNModel(nn;domain_style=domain_style,kwargs...)
  SingleFieldGlobalNNSpace(refnn,trian)
end



# This is very similar to GenericCellField, need this because we need
# the parameters eltype information which is not available as a parametric
# type in GenericCellField and SingleFieldFEFunction objects
# struct GlobalNNCellField{DS,T,NF<:NNField} <: NNCellField{DS,T,NF}
#   cell_field::Fill{NF}
#   trian::Triangulation
#   domain_style::DS

#   function GlobalNNCellField(
#     nnfield::NF,
#     trian::Triangulation,
#     domain_style::DS = PhysicalDomain()
#     ) where {NF<:NNField,DS<:Gridap.CellData.DomainStyle}

#     T = get_params_eltype(nnfield)
#     s = size(get_cell_map(trian))
#     cell_field = Fill(nnfield,s)
#     new{DS,T,NF}(cell_field,trian,domain_style)
#   end
# end

# function GlobalNNCellField(
#   𝓝::SingleFieldGlobalNNSpace, θ::AbstractVector)


# end

# get_data(f::GlobalNNCellField) = f.cell_field
# get_triangulation(f::GlobalNNCellField) = f.trian
# DomainStyle(::Type{GlobalNNCellField{DS}}) where DS = DS()
# function similar_cell_field(f::GlobalNNCellField,cell_data,trian,ds)
#   GlobalNNCellField(cell_data,trian,ds)
# end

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

  𝓝(θ)
end

get_vector_type(𝓝::SingleFieldGlobalNNSpace{NTS,NPM,V}) where {NTS,NPM,V} = V
