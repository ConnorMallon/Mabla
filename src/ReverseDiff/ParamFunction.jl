abstract type ParamFunctionType end

# types of parameterisation (so far)

# domain
# Function # p and x to u
# Array    # Free DOF values

# range
# FEFunction # result is a FE Function

struct ParamFunction{R,D} #,T} where T <: ParamFunctionType
  p_x_to_u::R # domain
  u_space::D  # range
end

"""
Given parameter `p`, discretize the parametrized function, and return the free dof values.
"""
function (interpolator::ParamFunction{Function,FESpace})(p)
  p_x_to_u(x) = interpolator.p_x_to_u(p, x)
  Ph = interpolator.fe_space
  uh = interpolate_everywhere(Ph,p_x_to_u)
  return uh
end

function (interpolator::ParamFunction{Array})(u_free)
  uh = FEFunction(u.u_space, u_free)
  return uh
end

function ChainRulesCore.rrule(interpolator::ParamFunction{Function,FESpace}, p)
  ph = interpolator(p)

  function p_to_ph_pullback(p̄h)
    jac_raw = Gridap.gradient(p -> VectorValue(interpolator(p)), VectorValue(p))
    jac_mat = zeros(size(jac_raw))
    for i in eachindex(jac_raw)
      jac_mat[i] = jac_raw[i]
    end
    p̄ = jac_mat * p̄h
    p̄_assembled = assemble_vector(p̄, interpolator.fe_space)
    interpolator_tangent = Tangent{ParamFunctionInterpolator}(;
      interpolation_space=NoTangent(),
      func_of_p_and_x=NoTangent())
    return interpolator_tangent, p̄_assembled
  end

  return ph, p_to_ph_pullback
end

function ChainRulesCore.rrule(interpolator::ParamFunction{Function,Array}, u_free)
  uh = interpolator(u_free)

  function u_to_uh_pullback(ū)
    ūfree = assemble_vector(ūh, u.fe_space)
    interpolator_tangent = Tangent{FEFunctionInstantiator}(;
      fe_space=NoTangent())
    return interpolator_tangent, ūfree
  end

  return uh, u_to_uh_pullback
end
