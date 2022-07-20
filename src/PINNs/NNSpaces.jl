#=
- The goal is to define an approximation space for cell-wise Neural Networks
- Given the space and cell-wise free dof values has to return a CellField
  of cell-wise NNs
- The conformity for now is L2, these are like the Discontinuous Galerkin
  spaces, where even the boundary conditions are enforced weakly
- For now we define a UnconstrainedDiscontinuousNNSpace, where the
  approximation inside each cell is by a neural network
- The above Space has to obey the fields and getters of general spaces
- I think it would be good to define ApproximationSpace under GridapType
  and then we can have the the above space as the subtype. We have not added
  CellWise key work as it can be even subdomain based. Better to have the
  name as UnconstrainedPiecewiseNNSpace

- In case of Flux we will have the ds_nn_model in place of basis in FESpaces
  and this we will use to construct the TMCF which should be similar to that
  of a FEFunction in terms of fields and retrieving information
- The method must be generic enough to handle different number of dofs per
  cell or per NN. We have fix the problem of assembly with non-equal dofs in
  Gridap
- Having this space we can overload the CellField function for this case
  to return a TrainableModelCellField
- An other thing to do in Gridap is to be able to do everything in Float32
  currently this is hard-coded, and it was observed with Flux that using f32
  improves the speed significantly

- The below has to work with CellField constructor being used in the AD tools
  of Gridap and also has to work with assemble_vector required for the residual
  and gradient with this new space. For which we require the dof ids. We want
  to have the minimum functionality and methods from FESpace so that all the
  required functionalities like assembly, integration and etc work smoothly
=#

# think about the parameters for these types

# NN spaces are nonlinear spaces, and FESpaces are assumed to be linear spaces
# but at every instant of internal parameters it ends up being a linear space
# where the basis functions are generated
# we have the below for code reuse purposes especially in Gridap AD
# abstract type NNSpace <: Gridap.FESpaces.FESpace end
# but for a particular instance of fixed internal parameters it is linear
# space with respect to the basis generated + unit bias (constant everywhere)
# abstract type NNSpace <: Gridap.GridapType end or <: FESpace

# for code reuse purposes NNSpace has been removed and
# SingleFieldPiecewiseNNSpace is now a subtype of SingleFieldFESpace

function Gridap.FESpaces._get_vector_type(vector_type,cell_refnne::AbstractArray{<:ReferenceNNE})
  if vector_type == nothing
    T = get_fp_type(Gridap.Arrays.testitem(cell_refnne))
    _vector_type = Vector{T}
  else
    @assert vector_type <: AbstractVector """\n
    The (optional) argument vector_type has to be <: AbstractVector.
    """
    _vector_type = vector_type
  end
  _vector_type
end

# inside NNSpace and TrialNNSpace
struct SingleFieldPiecewiseNNSpace{V} <: Gridap.FESpaces.SingleFieldFESpace
  # <: NNSpace # L2 conformal
  # we need to have an AbstractArray of nn_models
  # here we call nn_model as the one when passed parameters gives us a nn
  # for example in case of Flux it can be thought of the Restructure struct
  # obtained from Optimisers.destructure, this can be thought of as the basis
  # for generating a Neural Network
  # we might in future conside NNBasis as the last layer of NN for testing
  # in the weak form or the as the gradient with respect to last layer
  # we will have the parameters as a flattened vector

  # we refer to UnconstrainedFESpace, _DiscontinuousFESpace to have similar
  # similar fields and methods fundamental to these structs

  # if the architecture of all neural networks is the same along with the
  # the activation functions we can just have the FillArray of a single
  # nn_model - the destructured model in case of Flux

  # we can keep a adding fields and features step wise
  # we can start with the most basic features of an approximation space

  # the Gridap formalism is asking us for such space to fit into existing
  # framework, and this helps in reusing the existing code

  # The important this is to get the dof ids for assembly process etc
  # we can see what is happening with _DiscontinuousFESpace or L2 conformity

  vector_type::Type{V}
  nfree::Integer
  ndirichlet::Integer
  cell_dofs_ids::AbstractArray
  # cell_wise_nn_models::AbstractArray{<:NNmodel}
  cell_wise_refnne::AbstractArray{<:ReferenceNNE}
  refnne_domain_style::Gridap.CellData.DomainStyle # the above can be combined
  # into a structure similar to FEBasis, as it might not make sense to have
  # domain style for an approximation space, althought in the case of NNs
  # it does effect throught the initialization
  trian::Triangulation
  cell_is_dirichlet::AbstractArray
  dirichlet_dof_tag::AbstractArray
  dirichlet_cells::AbstractArray
  ntags::Integer
  conf::Gridap.ReferenceFEs.Conformity

  function SingleFieldPiecewiseNNSpace(model,cell_refnne;conformity=:L2,vector_type=nothing)
    _vector_type = Gridap.FESpaces._get_vector_type(vector_type,cell_refnne)
    conf = Gridap.ReferenceFEs.Conformity(Gridap.Arrays.testitem(cell_refnne),conformity)
    ctype_refnne, cell_ctype = Gridap.ReferenceFEs.compress_cell_data(cell_refnne)
    ctype_num_dofs = map(Gridap.ReferenceFEs.num_dofs,ctype_refnne)
    num_ref_cells = count(isReferenceDomain,lazy_map(Gridap.CellData.DomainStyle,ctype_refnne))

    if num_ref_cells == length(ctype_refnne)
      refnne_domain_style = Gridap.CellData.ReferenceDomain()
    elseif num_ref_cells == 0
      refnne_domain_style = Gridap.CellData.PhysicalDomain()
    else
      throw("All the reference cells have to be either of ReferenceDomain style or PhysicalDomain style")
    end

    cell_dofs_ids, nfree = Gridap.FESpaces.compute_discontinuous_cell_dofs(cell_ctype,ctype_num_dofs)
    ndirichlet = 0
    dirichlet_dof_tag = Int8[]
    dirichlet_cells = Int32[]
    trian = Triangulation(model)
    cell_is_dirichlet = Fill(false,num_cells(trian))
    ntags = 0

    # construct cell_wise_nn_models or use cell_refnne directly
    # for now directly using cell_reffe

    new{_vector_type}(_vector_type,nfree,ndirichlet,cell_dofs_ids,cell_refnne,refnne_domain_style,get_triangulation(model),cell_is_dirichlet,dirichlet_dof_tag,dirichlet_cells,ntags,conf)
  end
end

function NNSpace(args...;kwargs...)
  SingleFieldPiecewiseNNSpace(args...;kwargs...)
end

Gridap.FESpaces.get_cell_dof_ids(f::SingleFieldPiecewiseNNSpace) = f.cell_dofs_ids

Gridap.FESpaces.num_free_dofs(f::SingleFieldPiecewiseNNSpace) = f.nfree

# The below two are required if we want to have something like the FEFunction
# method to construct a CellField of NNs
Gridap.FESpaces.num_dirichlet_dofs(f::SingleFieldPiecewiseNNSpace) = f.ndirichlet

Gridap.FESpaces.zero_dirichlet_values(f::SingleFieldPiecewiseNNSpace) = Gridap.Algebra.allocate_vector(f.vector_type,Gridap.FESpaces.num_dirichlet_dofs(f))

# some checks have to done if the input and output dim are same when
# constructing the refnne
# can change to implicit args and kwargs if needed
function NNSpace(model::DiscreteModel,nn_model::NNParamMap;conformity=:L2)
  cell_refnne = ReferenceNNE(model,nn_model)
  SingleFieldPiecewiseNNSpace(model,cell_refnne,conformity=conformity)
end

function Gridap.CellData.CellField(V::SingleFieldPiecewiseNNSpace,cell_vals::AbstractVector)
  cell_refnne = V.cell_wise_refnne
  cell_wise_nn = map(evaluate,cell_refnne,cell_vals) # lazy_map would help?
  cell_field = GenericCellNNField(V,cell_wise_nn,V.trian,V.refnne_domain_style)
  # by default the domain style is ReferenceDomain()
  # but better to take it from the NNParamMap like it is taken from FEBasis
  # so the cell_wise
  cell_field
end

# a constructor similar to FEFunction
# CellWiseNNFunction can be a subtype of FEFunction
# and can be renamed as SingleFieldCellWiseNNFunction
function CellWiseNNFunction(fs::SingleFieldPiecewiseNNSpace,θ::AbstractVector{T}) where T
  diri_values = zeros(T,num_dirichlet_dofs(fs))
  cell_vals = Gridap.FESpaces.scatter_free_and_dirichlet_values(fs,θ,diri_values)
  cell_field = CellField(fs,cell_vals)
  cell_field
end

# instead of the CellWiseNNFunction we wish to reuse the FEFunction
# constructor for the SingleFieldFEFunction

# we don't provide the dirichlet input function for the NNSpace as they
# for now never strongly enforced
# but as per the type parametrization in the SingleFieldFEFunction struct
# the the space must be a type of SingleFieldFEFunction
function Gridap.FESpaces.FEFunction(fs::SingleFieldPiecewiseNNSpace, θ::AbstractVector{T}) where T
  diri_values = zeros(T,num_dirichlet_dofs(fs))
  cell_vals = Gridap.FESpaces.scatter_free_and_dirichlet_values(fs,θ,diri_values)
  cell_field = CellField(fs,cell_vals)
  Gridap.FESpaces.SingleFieldFEFunction(cell_field,cell_vals,θ,diri_values,fs)
end


function Gridap.FESpaces.scatter_free_and_dirichlet_values(f::SingleFieldPiecewiseNNSpace,free_values,dirichlet_values)
  Gridap.Helpers.@check eltype(free_values) == eltype(dirichlet_values) """\n
  The entries stored in free_values and dirichlet_values should be of the same type.

  This error shows up e.g. when trying to build a FEFunction from a vector of integers
  if the Dirichlet values of the underlying space are of type Float64, or when the
  given free values are Float64 and the Dirichlet values ComplexF64.
  """
  Gridap.Helpers.@check length(free_values) == f.nfree
  Gridap.Helpers.@check length(dirichlet_values) == f.ndirichlet
  
  cell_dof_ids = get_cell_dof_ids(f)
  lazy_map(Gridap.Arrays.Broadcasting(Gridap.Arrays.PosNegReindex(free_values,dirichlet_values)),cell_dof_ids)
end

# For assemble_vector to work
# we need this as we don't go via the UnconstrainedFESpace for NNs
#

Gridap.FESpaces.get_triangulation(f::SingleFieldPiecewiseNNSpace) = f.trian

function Gridap.FESpaces.get_dof_value_type(f::SingleFieldPiecewiseNNSpace{Vector{T}}) where T
  T
end

Gridap.FESpaces.get_free_dof_ids(f::SingleFieldPiecewiseNNSpace) = Base.OneTo(f.nfree)

Gridap.FESpaces.ConstraintStyle(f::SingleFieldPiecewiseNNSpace) = Gridap.FESpaces.UnConstrained()
