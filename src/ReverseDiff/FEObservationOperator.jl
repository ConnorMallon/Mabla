struct FEObservationOperator
  obs_points::AbstractVector{<:Gridap.Point}
  fe_space::FESpace
  cell_to_points
  cell_to_weights

  function FEObservationOperator(points, Ug)
    Ω = get_triangulation(Ug)
    cell_basis = get_data(get_fe_basis(Ug.space))
    cache = _point_to_cell_cache(KDTreeSearch(), Ω)
    x_to_cell(x) = _point_to_cell!(cache, x)
    point_to_cell = map(x_to_cell, points)
    cell_to_points, _ = make_inverse_table(point_to_cell, num_cells(Ω))
    cell_to_xs = lazy_map(Broadcasting(Reindex(points)), cell_to_points)
    cell_map = get_cell_map(Ω)
    inv_map = lazy_map(inverse_map, cell_map)
    cell_xs_at_ref_space = lazy_map(evaluate, inv_map, cell_to_xs)
    cell_to_weights = lazy_map(evaluate, cell_basis, cell_xs_at_ref_space)
    new(points, Ug, cell_to_points, cell_to_weights)
  end
end

function compute_analytic_values!(analytic_vals, cell_to_points, cell_to_weights, cell_to_dof_values)
  cell_evals = lazy_map(*, cell_to_weights, cell_to_dof_values)
  cache = array_cache(cell_evals)
  for icell in eachindex(cell_evals)
    ipoints = cell_to_points[icell]
    cevals = getindex!(cache, cell_evals, icell)
    for i in eachindex(cevals)
      analytic_vals[ipoints[i]] = cevals[i]
    end
  end
end

function compute_pullbacks!(ūf, ūd, av̄, cell_to_weights, cell_to_dof_ids, cell_to_points)
  compute_ūd = ūd !== nothing
  cache = array_cache(cell_to_weights)
  for icell in eachindex(cell_to_weights)
    weights = getindex!(cache, cell_to_weights, icell)
    points = cell_to_points[icell]
    dof_ids = cell_to_dof_ids[icell]

    for idof in eachindex(dof_ids)
      dof_id = dof_ids[idof]
      if dof_id > 0
        ūf[dof_id] += av̄[points] ⋅ weights[:, idof]
      elseif compute_ūd
        ūd[-dof_id] += av̄[points] ⋅ weights[:, idof]
      end
    end
  end
end

function (operator::FEObservationOperator)(u)
  uh = FEFunction(operator.fe_space, u)
  analytic_vals = zeros(Float64, length(operator.obs_points))
  compute_analytic_values!(analytic_vals, operator.cell_to_points,
    operator.cell_to_weights, get_cell_dof_values(uh))
  analytic_vals
end

function ChainRulesCore.rrule(operator::FEObservationOperator, u)
  function u_to_av_pullback(av̄)
    cell_to_dof_ids = get_cell_dof_ids(operator.fe_space)
    cell_to_weights = operator.cell_to_weights
    cell_to_points = operator.cell_to_points
    ū = zeros(eltype(u), num_free_dofs(operator.fe_space))
    compute_pullbacks!(ū, nothing, av̄, cell_to_weights, cell_to_dof_ids, cell_to_points)
    operator_tangent = Tangent{FEObservationOperator}(;
      obs_points=NoTangent(), fe_space=NoTangent(),
      cell_to_points=NoTangent(), cell_to_weights=NoTangent())
    return operator_tangent, ū
  end

  return operator(u), u_to_av_pullback
end

function (operator::FEObservationOperator)(free_vals, dirichlet_vals)
  uh = FEFunction(operator.fe_space, free_vals, dirichlet_vals)
  analytic_vals = zeros(Float64, length(operator.obs_points))
  compute_analytic_values!(analytic_vals, operator.cell_to_points,
    operator.cell_to_weights, get_cell_dof_values(uh))
  analytic_vals
end

function ChainRulesCore.rrule(operator::FEObservationOperator, free_vals, dirichlet_vals)
  function uf_ud_to_av_pullback(av̄)
    cell_to_dof_ids = get_cell_dof_ids(operator.fe_space)
    cell_to_weights = operator.cell_to_weights
    cell_to_points = operator.cell_to_points
    ūf = zeros(eltype(free_vals), num_free_dofs(operator.fe_space))
    ūd = zeros(eltype(dirichlet_vals), num_dirichlet_dofs(operator.fe_space))
    compute_pullbacks!(ūf, ūd, av̄, cell_to_weights, cell_to_dof_ids, cell_to_points)
    operator_tangent = Tangent{FEObservationOperator}(;
      obs_points=NoTangent(), fe_space=NoTangent(),
      cell_to_points=NoTangent(), cell_to_weights=NoTangent())
    return operator_tangent, ūf, ūd
  end

  return operator(free_vals, dirichlet_vals), uf_ud_to_av_pullback
end
