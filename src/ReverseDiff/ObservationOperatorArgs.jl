struct ObservationOperatorArgs
  obs_points::AbstractVector{<:Gridap.Point}
  trial_fe_space::TrialFESpace
  cell_to_points
  cell_to_weights

  function ObservationOperatorArgs(points, Ug)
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

function (obs_op_args::ObservationOperatorArgs)(u)
  uh = FEFunction(obs_op_args.trial_fe_space, u)
  analytic_vals = zeros(Float64, length(obs_op_args.obs_points))
  evaluate!(analytic_vals, obs_op_args.cell_to_points,
    obs_op_args.cell_to_weights, get_cell_dof_values(uh))
  analytic_vals
end

function evaluate!(analytic_vals, cell_to_points, cell_to_weights, cell_to_dof_values)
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

function ChainRulesCore.rrule(obs_op_args::ObservationOperatorArgs, u)
  function u_to_av_pullback(av̄)
    cell_to_dof_ids = get_cell_dof_ids(obs_op_args.trial_fe_space)
    ū = zeros(Float64, num_free_dofs(obs_op_args.trial_fe_space))
    cache = array_cache(obs_op_args.cell_to_weights)
    for icell in eachindex(obs_op_args.cell_to_weights)
      weights = getindex!(cache, obs_op_args.cell_to_weights, icell)
      points = obs_op_args.cell_to_points[icell]
      dof_ids = cell_to_dof_ids[icell]

      for idof in eachindex(dof_ids)
        dof_id = dof_ids[idof]
        if dof_id < 0
          continue
        end

        ū[dof_id] += av̄[points] ⋅ weights[:, idof]
      end
    end

    obs_op_args_tangent = Tangent{ObservationOperatorArgs}(;
      obs_points=NoTangent(), trial_fe_space=NoTangent(),
      cell_to_points=NoTangent(), cell_to_weights=NoTangent())
    return obs_op_args_tangent, ū
  end

  return obs_op_args(u), u_to_av_pullback
end
