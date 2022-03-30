struct FEFunctionInstantiator
  fe_space::FESpace
end

function (instantiator::FEFunctionInstantiator)(free_vals)
  return FEFunction(instantiator.fe_space, free_vals)
end

function (instantiator::FEFunctionInstantiator)(free_vals, dirichlet_vals)
  return FEFunction(instantiator.fe_space, free_vals, dirichlet_vals)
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

function ChainRulesCore.rrule(instantiator::FEFunctionInstantiator, free_vals, dirichlet_vals)
  uh = instantiator(free_vals, dirichlet_vals)
  function uf_ud_to_uh_pullback(ūh)
    ūf = assemble_vector(ūh, instantiator.fe_space)
    ūd = assemble_vector(ūh, DirichletFESpace(instantiator.fe_space))
    instantiator_tangent = Tangent{FEFunctionInstantiator}(;
      fe_space=NoTangent())
    return instantiator_tangent, ūf, ūd
  end

  return uh, uf_ud_to_uh_pullback
end
