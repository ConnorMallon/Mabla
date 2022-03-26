struct FEFunctionInstantiator
  fe_space::FESpace
end

function (instantiator::FEFunctionInstantiator)(u)
  return FEFunction(instantiator.fe_space, u)
end

function ChainRulesCore.rrule(instantiator::FEFunctionInstantiator, u)
  uh = instantiator(u)
  function u_to_uh_pullback(ūh)
    ū = assemble_vector(ūh, instantiator.fe_space)
    instantiator_tangent = Tangent{FEFunctionInstantiator}(;
      fe_space=NoTangent())
    return instantiator_tangent, ū
  end

  return uh, u_to_uh_pullback
end
