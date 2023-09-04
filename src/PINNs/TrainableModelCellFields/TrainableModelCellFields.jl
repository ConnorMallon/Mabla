module TrainableModelCellFields

using Gridap
using Gridap.CellData
using Mabla.TrainableModelFields

# The structure of GenericCellNNField has been taken from GenericCellField

abstract type TrainableModelCellField{
  DS<:Gridap.CellData.DomainStyle,
  T<:Number,
  F<:TrainableModelField} <: CellField end

"""
Here NN is a meant in broad sense, i.e. it can be either a MLP or
even a ResNet, or a NN with a parallel connections, with or without polynomial
features
"""
abstract type NNCellField{DS,T,F} <: TrainableModelCellField{DS,T,F} end

struct GenericNNCellField{DS,T,F<:NNField} <: NNCellField{DS,T,F}

  # We decided to have a Vector (instead of AbstractVector)
  # here for safety reasons. Namely, the user might be able
  # to pass a lazy_map of FluxModels. In such case, update_models!
  # does not work properly, as LazyArray does not store all
  # FluxModels simultaneously, but the only the one corresponding
  # to the current cell temporarily.

  cell_field::Vector{F} # cell_wise_nnfields
  cell_wise_num_params::Vector{Int} # expensive to re-compute
  trian::Triangulation
  domain_style::DS

  function GenericNNCellField(cell_wise_nnfields::Vector{<:NNField{NTS,T}},
    trian::Triangulation,
    domain_style::Gridap.CellData.DomainStyle=Gridap.CellData.ReferenceDomain()) where {NTS,T}

    cell_wise_num_params = map(num_params,cell_wise_nnfields)
    DS = typeof(domain_style)
    F = eltype(cell_wise_nnfields)
    new{DS,T,F}(Gridap.Fields.MemoArray(cell_wise_nnfields),
                cell_wise_num_params,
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

  _update_cellfield!(trainable_model_cell_field.cell_field,
                     trainable_model_cell_field.θ,
                     trainable_model_cell_field.cell_wise_num_params)
end

function update_cellfield!(
  uh::Gridap.FESpaces.SingleFieldFEFunction{<:GenericNNCellField},
  θ::AbstractVector)

  uh.free_values .= θ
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

export NNCellField
export GenericNNCellField
export update_cellfield!
export get_cell_params_values

end # module
