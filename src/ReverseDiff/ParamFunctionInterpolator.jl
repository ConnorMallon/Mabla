struct ParamFunctionInterpolator
  interpolation_space::FESpace
  func_of_p_and_x::Function
end

function (p_f_args::ParamFunctionInterpolator)(params)
  p(x) = p_f_args.func_of_p_and_x(params, x)
  Ph = p_f_args.interpolation_space
  free_vals = Vector{eltype(params)}(undef, num_free_dofs(Ph))
  fixed_vals = Vector{eltype(params)}(undef, num_dirichlet_dofs(Ph))
  cell_vals = _cell_vals(Ph, p)
  gather_free_and_dirichlet_values!(free_vals, fixed_vals, Ph, cell_vals)
  return free_vals
end

function ChainRulesCore.rrule(interpolator::ParamFunctionInterpolator, params)
  ph = interpolator(params)
  function p_to_ph_pullback(p̄f)
    ∂pf_∂p = Gridap.gradient(p -> VectorValue(interpolator(p)), VectorValue(params))
    ∂pf_∂p_mat = zeros(size(∂pf_∂p))
    for i in eachindex(∂pf_∂p)
      ∂pf_∂p_mat[i] = ∂pf_∂p[i]
    end
    p̄ = ∂pf_∂p_mat * p̄f
    interpolator_tangent = Tangent{ParamFunctionInterpolator}(;
      interpolation_space=NoTangent(),
      func_of_p_and_x=NoTangent())
    return interpolator_tangent, p̄
  end

  return ph, p_to_ph_pullback
end
