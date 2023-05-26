using Gridap.CellData

# we dont use the ReferenceFE because we don't readily have basis of dual
# we just have the neural network constructor
abstract type ReferenceNNE{D} <: GridapType end
# why GridapType?, change to MablaType and check! (importance of tests)

# conformity in reference element would be dependent on the activation
# functions used in the construction of the model
# for now we skip the conformity field in the reference element
struct GenericRefNNE{T,D} <: ReferenceNNE{D}
  ndofs::Int
  polytope::Polytope{D}
  nn_model::NNParamMap{T}
  domain_style::Gridap.CellData.DomainStyle

  function GenericRefNNE(
    pol::Polytope{D}, nn_model::NNParamMap{T},
    ds::Gridap.CellData.DomainStyle = Gridap.CellData.ReferenceDomain()
    ) where {D,T}
    new{T,D}(nn_model.nfree, pol, nn_model, ds)
  end
end

function Gridap.Arrays.return_cache(
  a::GenericRefNNE, θ::Vector{T}) where T<:Number
  nothing
end

function Gridap.Arrays.evaluate!(
  cache, a::GenericRefNNE, θ::Vector{T}) where T<:Number
  a(θ)
end

# can have an evaluate method instead if required
function (refnne::GenericRefNNE)(θ::Vector{T}) where T<:Number
  refnne.nn_model(θ)
end

function Gridap.ReferenceFEs.Conformity(refnne::GenericRefNNE,sym::Symbol)
  if sym == :L2
    Gridap.ReferenceFEs.L2Conformity()
  else
    Gridap.Helpers.@unreachable """\n
    It is not possible to use conformity = $sym on a GenericRefNNE with L2 conformity.

    Only conformity = :L2 allowed for this reference NN element.
    """
  end
end

Gridap.CellData.DomainStyle(refnne::GenericRefNNE) = refnne.domain_style

# similar to ReferenceFE, but the difference is that
# the construction of NN is independent of the kind of Polytope
# Polytope information is required only for the transformations between
# physical and reference cells and also for performing numerical integration
function ReferenceNNE(
  model::DiscreteModel,nn_model::NNParamMap,ds::Gridap.CellData.DomainStyle = Gridap.CellData.ReferenceDomain())
  ctype_to_polytope = Gridap.Geometry.get_polytopes(model)
  cell_to_ctype = Gridap.Geometry.get_cell_type(model)
  ctype_to_refnne = map(p->ReferenceNNE(p,nn_model,ds),ctype_to_polytope)
  cell_to_refnne = Gridap.ReferenceFEs.expand_cell_data(ctype_to_refnne,cell_to_ctype)
  cell_to_refnne
end

# Digging into the FESpace constructor for L2 conformity
# FESpace(model,reffe,conformity=:L2))
# args -> NNModelConstructor that is passed to the reffe or passed directly
# kwargs -> conformity=:L2, give error for other for now
# the below is directly the constructor instead of
#= if we have different NN constructors for cells
  D = num_cell_dims(model)
  pol = Polytope(Fill(Gridap.Geometry.HEX_AXIS,D)...)
  T = Float64
  # cell_wise_order = [rand(3:3) for i in 1:num_cells(model)]
  # cell_wise_order = [rand(2:3) for i in 1:num_cells(model)]
  cell_wise_order = [1,2]
  cell_wise_reffe = map(order->Gridap.ReferenceFEs.LagrangianRefFE(T,pol,order),cell_wise_order)
  ptrs = collect(1:num_cells(model))
  cell_reffe = CompressedArray(cell_wise_reffe,ptrs)

  in our case the vector of NN constructors has to passed to the above
  instead of cell_wise_orders to ReferenceNNE

  analyse ReferenceFE(QUAD, Lagrangian(), Float64, 2)

finally this is what we which to construction for NNs as TMCF

FEFunction(V,rand(num_free_dofs(V)))


=#
# ReferenceNNE(model,nn_model) # done above
function ReferenceNNE(
  pol::Polytope,nn_model::NNParamMap, ds::Gridap.CellData.DomainStyle = Gridap.CellData.ReferenceDomain())
  GenericRefNNE(pol,nn_model,ds)
end
# we need a GenericRefNNE following useful entries of GenericRefFE

function Gridap.ReferenceFEs.num_dofs(ref::ReferenceNNE)
  Gridap.Helpers.@abstractmethod
end

function Gridap.ReferenceFEs.get_polytope(ref::ReferenceNNE)
  Gridap.Helpers.@abstractmethod
end

function Gridap.ReferenceFEs.num_dofs(ref::GenericRefNNE)
  ref.ndofs
end

function Gridap.ReferenceFEs.get_polytope(ref::GenericRefNNE)
  ref.polytope
end

# we can see if haing CellFE for NNs would help in anyway or else just
# create use the required consumables directly

get_fp_type(ref::GenericRefNNE{T}) where T = T

function isReferenceDomain(ds::D) where D <: Gridap.CellData.DomainStyle
  (D == Gridap.CellData.ReferenceDomain)
end
