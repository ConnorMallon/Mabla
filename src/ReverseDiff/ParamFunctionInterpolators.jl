struct ParamFunctionInterpolator
  interpolation_space::FESpace
  func_of_p_and_x::Function
end

"""
Given parameter `p`, discretize the parametrized function, and return the free dof values.
"""
function (interpolator::ParamFunctionInterpolator)(p)
  func_of_x(x) = interpolator.func_of_p_and_x(p, x)
  Ph = interpolator.interpolation_space
  free_vals = Vector{eltype(p)}(undef, num_free_dofs(Ph))
  fixed_vals = Vector{eltype(p)}(undef, num_dirichlet_dofs(Ph))
  cell_vals = _cell_vals(Ph, func_of_x)
  gather_free_and_dirichlet_values!(free_vals, fixed_vals, Ph, cell_vals)
  return free_vals
end

function ChainRulesCore.rrule(interpolator::ParamFunctionInterpolator, p)
  ph = interpolator(p)

  function p_to_ph_pullback(p̄h)
    jac_raw = Gridap.gradient(p -> VectorValue(interpolator(p)), VectorValue(p))
    jac_mat = zeros(size(jac_raw))
    for i in eachindex(jac_raw)
      jac_mat[i] = jac_raw[i]
    end
    p̄ = jac_mat * p̄h
    interpolator_tangent = Tangent{ParamFunctionInterpolator}(;
      interpolation_space=NoTangent(),
      func_of_p_and_x=NoTangent())
    return interpolator_tangent, p̄
  end

  return ph, p_to_ph_pullback
end
