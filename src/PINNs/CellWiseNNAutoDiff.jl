# f(uh)=∫(u-uh)*(u-uh)dΩ
function Gridap.gradient(f::Function,uh::TrainableModelCellField)
    fuh=f(uh)
    _gradient(f,uh,fuh)
end

function _gradient(f,uh::TrainableModelCellField,fuh::Gridap.CellData.DomainContribution)
  terms = Gridap.CellData.DomainContribution()
  for trian in Gridap.CellData.get_domains(fuh)
    g = _change_argument(Gridap.gradient,f,trian,uh)
    cell_u = get_cell_params_values(uh)
    cell_id = Gridap.FESpaces._compute_cell_ids(uh,trian)
    cell_grad = Gridap.Arrays.autodiff_array_gradient(g,cell_u,cell_id)
    Gridap.CellData.add_contribution!(terms,trian,cell_grad)
  end
  terms
end

function _change_argument(::typeof(Gridap.gradient),
                          f,
                          trian,
                          uh::TrainableModelCellField{T,DS,<:FluxModel}) where {T,DS}
  function g(cell_u)
    cell_field=collect(lazy_map(FluxModel, lazy_map( (x,y)->x.ds_nn_model(y),
                                  uh.cell_field, cell_u)))
    tmcf=TrainableModelCellField(cell_field,trian,DS())
    cell_grad = f(tmcf)
    Gridap.CellData.get_contribution(cell_grad,trian)
  end
  g
end

# Have to also write Hessian for 2nd order optimization if required
