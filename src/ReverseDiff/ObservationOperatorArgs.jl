struct ObservationOperatorArgs
  obs_points::AbstractVector{<:Gridap.Point}
  obs_values::AbstractArray
  trial_fe_space::TrialFESpace
end

function (obs_op_args::ObservationOperatorArgs)(u)
  uh = FEFunction(obs_op_args.trial_fe_space, u)
  e = uh(obs_op_args.obs_points) - obs_op_args.obs_values
  (e ⋅ e) * 0.5
end

function ChainRulesCore.rrule(obs_op_args::ObservationOperatorArgs, u)
  uh = FEFunction(obs_op_args.trial_fe_space, u)
  cache1, cache2 = Gridap.Fields.return_cache(uh, obs_op_args.obs_points)
  _, _, _, _, _, cell_map = cache1
  _, _, _, f₀ = cache2
  @check uh === f₀ "Wrong cache"

  x_to_cell(x) = _point_to_cell!(cache1, x)
  point_to_cell = map(x_to_cell, obs_op_args.obs_points)
  cell_to_points, _ = make_inverse_table(point_to_cell, length(cell_map))
  cell_to_xs = lazy_map(Broadcasting(Reindex(obs_op_args.obs_points)), cell_to_points)
  cell_to_f = get_array(uh)
  cell_to_weights = lazy_map(get_points_weights_in_cell, cell_to_f, cell_to_xs)
  cell_to_dof_values = get_cell_dof_values(uh)
  cell_to_dof_ids = get_cell_dof_ids(obs_op_args.trial_fe_space)

  obs_err = zeros(length(obs_op_args.obs_points))
  ū = zeros(num_free_dofs(obs_op_args.trial_fe_space))
  get_obs_err_and_pullback!(obs_err, ū, obs_op_args.obs_values,
    cell_to_points, cell_to_weights, cell_to_dof_values, cell_to_dof_ids)

  function u_to_J_pullback(J̄)
    obs_op_args_tangent = Tangent{ObservationOperatorArgs}(;
      obs_points=NoTangent(), obs_values=NoTangent(), trial_fe_space=NoTangent())
    return obs_op_args_tangent, J̄ .* ū
  end

  return (obs_err ⋅ obs_err) * 0.5, u_to_J_pullback
end

function get_points_weights_in_cell(cell_f, cell_xs)
  cell_weights = Array{Vector{Float64}}(undef, length(cell_xs))
  _, ck, cf = Gridap.Arrays.return_cache(cell_f, cell_xs)
  lxes = map((ci, fi) -> Gridap.Fields.evaluate!(ci, fi, cell_xs), cf, cell_f.fields)
  for j in eachindex(cell_xs)
    lxj = map(ls -> ls[j], lxes)
    fields = cell_f.op.fields
    pweights = Gridap.Fields.evaluate!(ck[1], fields, lxj...)
    cell_weights[j] = zeros(size(pweights))
    cell_weights[j] .= pweights
  end
  return cell_weights
end

function get_obs_err_and_pullback!(obs_err, ū, obs_values,
  cell_to_points, cell_to_weights, cell_to_dof_values, cell_to_dof_ids)
  function cell_obs_err_and_pullback(points, weights, dof_values, dof_ids)
    for icp in eachindex(points)
      ipoint = points[icp]
      point_weights = weights[icp]
      obs_err[ipoint] = point_weights ⋅ dof_values - obs_values[ipoint]

      for ipw in eachindex(point_weights)
        dof_id = dof_ids[ipw]
        if dof_id < 0
          continue
        end
        ū[dof_id] += obs_err[ipoint] * point_weights[ipw]
      end
    end
  end
  map(cell_obs_err_and_pullback, cell_to_points, cell_to_weights,
    cell_to_dof_values, cell_to_dof_ids)
end
