struct TrainableModelCellField{T,DS,M<:TrainableModel} <: CellField
  θ::Vector{T} # Global vector of Trainable Model Parameters

  # We decided to have a Vector (instead of AbstractVector)
  # here for safety reasons. Namely, the user might be able
  # to pass a lazy_map of FluxModels. In such case, update_models!
  # does not work properly, as LazyArray does not store all
  # FluxModels simultaneously, but the only the one corresponding
  # to the current cell temporarily.
  cell_field::Vector{M}

  cell_wise_num_params::Vector{Int}
  trian::Triangulation
  domain_style::DS
  function TrainableModelCellField(
    cell_field::Vector{<:TrainableModel{T}},
    trian::Triangulation,
    domain_style::DomainStyle) where T
    cell_wise_num_params = collect(lazy_map(num_params,cell_field))
    θ = Vector{T}(undef,sum(cell_wise_num_params))
    update_global_params!(θ,cell_field,cell_wise_num_params)
    DS = typeof(domain_style)
    M  = eltype(cell_field)
    new{T,DS,M}(θ,
              Gridap.Fields.MemoArray(cell_field),
              cell_wise_num_params,
              trian,
              domain_style)
  end
end

function update_global_params!(θ,
                               cell_field::Vector{<:TrainableModel},
                               cell_wise_num_params)
  @Gridap.Helpers.check length(cell_field) == length(cell_wise_num_params)
  @Gridap.Helpers.check length(θ) == sum(cell_wise_num_params)
  cache=array_cache(cell_field)
  s=1
  for cell=1:length(cell_field)
    e=s+cell_wise_num_params[cell]-1
    model=getindex!(cache,cell_field,cell)
    view(θ,s:e) .= get_params(model)
    s=e+1
  end
end

function _update_models!(cell_field::Vector{<:TrainableModel},
                         θ::AbstractVector{T},
                         cell_wise_num_params) where T
  @Gridap.Helpers.check length(cell_field) == length(cell_wise_num_params)
  @Gridap.Helpers.check length(θ) == sum(cell_wise_num_params)
  cache=array_cache(cell_field)
  s=1
  for cell=1:length(cell_field)
    e=s+cell_wise_num_params[cell]-1
    model=getindex!(cache,cell_field,cell)
    update_model!(cell_field[cell],view(θ,s:e))
    s+=cell_wise_num_params[cell]
    s=e+1
  end
end

function update_models!(
  trainable_model_cell_field::TrainableModelCellField{T},
  θ::AbstractVector{T}) where T
  trainable_model_cell_field.θ .= θ
  _update_models!(trainable_model_cell_field.cell_field,
                  trainable_model_cell_field.θ,
                  trainable_model_cell_field.cell_wise_num_params)
end
# the above has problems with direct use of ForwardDiff on the whole loss
# function with global θ being the input, it is sort of like the last resort
# for ForwardDiff working with TrainableModelCellField. A big chunk size
# can be chosen
# the problem also exists at the TrainableModelCellField which is type
# annotated for θ

Gridap.CellData.get_data(f::TrainableModelCellField) = f.cell_field
Gridap.Geometry.get_triangulation(f::TrainableModelCellField) = f.trian
Gridap.CellData.DomainStyle(::Type{TrainableModelCellField{T,DS,M}}) where {T,DS,M} = DS()
num_global_params(m::TrainableModelCellField)=length(m.θ)

function get_cell_params_values(m::TrainableModelCellField)
  lazy_map(get_params,m.cell_field)
end
