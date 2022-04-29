"""
Store the ingredients for interpolating a parametrized function

# Fields
- interpolation_space: The FE space on which interpolates the function.
- func_of_p_and_x: The parametrized function with parameters as first argument and spatial variable the second.
"""
struct ParamFuncFEInterpolator{A<:FESpace,B}
  interpolation_space::A
  func_of_p_and_x::B
end

"""
Discretize the parametrized function, and return the free dof values.

# Arguments
- p: A vector of parameters.
"""
function (interpolator::ParamFuncFEInterpolator)(p)
  func_of_x(x) = interpolator.func_of_p_and_x(p, x)
  Ph = interpolator.interpolation_space
  free_values = Vector{eltype(p)}(undef, num_free_dofs(Ph))
  diri_values = Vector{eltype(p)}(undef, num_dirichlet_dofs(Ph))
  interpolate_everywhere!(func_of_x, free_values, diri_values, Ph)
  return free_values
end

function ChainRulesCore.rrule(interpolator::ParamFuncFEInterpolator, p)
  ph_free_vals = interpolator(p)

  function p_to_ph_free_vals_pullback(p̄h_free_vals)
    jac_raw = Gridap.gradient(p -> VectorValue(interpolator(p)), VectorValue(p))
    jac = zeros(eltype(jac_raw), size(jac_raw))
    for i in eachindex(jac_raw)
      jac[i] = jac_raw[i]
    end
    p̄ = jac * p̄h_free_vals
    interpolator_tangent = Tangent{ParamFuncFEInterpolator}(;
      interpolation_space=NoTangent(), func_of_p_and_x=NoTangent())
    return interpolator_tangent, p̄
  end

  return ph_free_vals, p_to_ph_free_vals_pullback
end
