# The structure of GenericCellNNField has been taken from GenericCellField

abstract type TrainableModelCellField{DS<:Gridap.CellData.DomainStyle,M<:TrainableModelField} <: CellField end

abstract type CellNNField{DS,M} <: TrainableModelCellField{DS,M} end

struct GenericCellNNField{DS,M<:NNField,T} <: CellNNField{DS,M}

  # We decided to have a Vector (instead of AbstractVector)
  # here for safety reasons. Namely, the user might be able
  # to pass a lazy_map of FluxModels. In such case, update_models!
  # does not work properly, as LazyArray does not store all
  # FluxModels simultaneously, but the only the one corresponding
  # to the current cell temporarily.

  # since we have wrapped the GenericCellNNField inside FEFunction
  # which also contains the free values, again having θ would be a
  # redundancy

  θ::AbstractVector{T} # Global vector of Trainable Model Cell Field parameters
  # cell_dof_values::AbstractVector{Vector{T}}
  cell_field::Vector{M} # cell_wise_nnfields
  cell_wise_num_params::Vector{Int}
  nnspace::SingleFieldPiecewiseNNSpace
  trian::Triangulation
  domain_style::DS

  function GenericCellNNField(nnspace::SingleFieldPiecewiseNNSpace,
    cell_wise_nnfields::Vector{<:NNField{T}},
    trian::Triangulation,
    domain_style::Gridap.CellData.DomainStyle=Gridap.CellData.ReferenceDomain()) where T

    # cell_wise_num_params = collect(lazy_map(num_params,cell_wise_nnfields))
    cell_wise_num_params = map(num_params,cell_wise_nnfields)
    θ = Vector{T}(undef,sum(cell_wise_num_params))
    update_global_params!(θ,cell_wise_nnfields,cell_wise_num_params)
    DS = typeof(domain_style)
    M  = eltype(cell_wise_nnfields)
    new{DS,M,T}(θ,
                Gridap.Fields.MemoArray(cell_wise_nnfields),
                cell_wise_num_params,
                nnspace,
                trian,
                domain_style)
  end
end

function update_global_params!(
  θ, cell_wise_nnfields::Vector{<:NNField},cell_wise_num_params::Vector{Int})

  @Gridap.Helpers.check length(cell_wise_nnfields) == length(cell_wise_num_params)
  @Gridap.Helpers.check length(θ) == sum(cell_wise_num_params)
  cache = array_cache(cell_wise_nnfields)
  s = 1
  for cell in 1:length(cell_wise_nnfields)
    e = s + cell_wise_num_params[cell] - 1
    model = getindex!(cache,cell_wise_nnfields,cell)
    view(θ,s:e) .= get_params(model)
    s = e+1
  end
end

function _update_cellfield!(
  cell_field::Vector{<:TrainableModelField},
  θ::AbstractVector,
  cell_wise_num_params)

  @Gridap.Helpers.check length(cell_field) == length(cell_wise_num_params)
  @Gridap.Helpers.check length(θ) == sum(cell_wise_num_params)
  cache = array_cache(cell_field)
  s = 1
  for cell in 1:length(cell_field)
    e = s + cell_wise_num_params[cell] - 1
    model = getindex!(cache,cell_field,cell)
    update_field!(model,view(θ,s:e))
    s += cell_wise_num_params[cell]
    s = e + 1
  end
end

function update_cellfield!(
  trainable_model_cell_field::TrainableModelCellField,
  θ::AbstractVector)

  trainable_model_cell_field.θ .= θ
  _update_cellfield!(trainable_model_cell_field.cell_field,
                     trainable_model_cell_field.θ,
                     trainable_model_cell_field.cell_wise_num_params)
end

function update_cellfield!(
  uh::Gridap.FESpaces.SingleFieldFEFunction{<:GenericCellNNField},
  θ::AbstractVector)

  uh.free_values .= θ # double copy of θ once in free values and once in TMCF
  # in general CellField doesn't have global dof values vector, if same approach
  # is to be passed on, wecan remove θ from TMCF and have oly freevalues of
  # FEFunction, to avoid repetition in storage and copying twice 
  update_cellfield!(uh.cell_field,θ)
end

Gridap.CellData.get_data(f::TrainableModelCellField) = f.cell_field
Gridap.Geometry.get_triangulation(f::TrainableModelCellField) = f.trian
Gridap.CellData.DomainStyle(::TrainableModelCellField{DS,M}) where {DS,M} = DS()
Gridap.CellData.DomainStyle(::Type{<:TrainableModelCellField{DS,M}}) where {DS,M} = DS()
num_global_params(m::TrainableModelCellField) = length(m.θ)

function get_cell_params_values(m::TrainableModelCellField)
  lazy_map(get_params,m.cell_field)
end
