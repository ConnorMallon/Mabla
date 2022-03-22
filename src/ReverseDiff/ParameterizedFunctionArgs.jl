struct ParameterizedFunctionArgs
  interpolation_space::FESpace
  func_of_p_and_x::Function
end

function (p_f_args::ParameterizedFunctionArgs)(params)
  p(x) = p_f_args.func_of_p_and_x(params, x)
  Ph = p_f_args.interpolation_space
  free_vals = Vector{eltype(params)}(undef, num_free_dofs(Ph))
  fixed_vals = Vector{eltype(params)}(undef, num_dirichlet_dofs(Ph))
  return interpolate_everywhere!(p, free_vals, fixed_vals, Ph)
end

function ChainRulesCore.rrule(p_f_args::ParameterizedFunctionArgs, params)
  ph = p_f_args(params)
  function p_to_ph_pullback(p̄h)
    function cell_params_to_dofs(cell_params)
      get_cell_dof_values(p_f_args(cell_params.value))
    end

    cell_params = Fill(params, num_cells(ph))
    cell_params_jac = autodiff_array_jacobian(cell_params_to_dofs, cell_params)
    p̄ = sum(lazy_map(*, lazy_map(transpose, cell_params_jac), p̄h))
    p_f_args_tangent = Tangent{ParameterizedFunctionArgs}(;
      interpolation_space=NoTangent(),
      func_of_p_and_x=NoTangent())
    return p_f_args_tangent, p̄
  end

  return ph, p_to_ph_pullback
end
