struct FEFunctionInstantiator
  fe_space::FESpace
end


"""
Instantiate an FE function.
  `ufree` is the free dof values.
"""
function (instantiator::FEFunctionInstantiator)(ufree)
  return FEFunction(instantiator.fe_space, ufree)
end

"""
Instantiate an FE function.
  `ufree` is the free dof values,
  `udiri` is the dof values on Dirichlet boundary.
"""
function (instantiator::FEFunctionInstantiator)(ufree, udiri)
  return FEFunction(instantiator.fe_space, ufree, udiri)
end

function ChainRulesCore.rrule(instantiator::FEFunctionInstantiator, ufree)
  uh = instantiator(ufree)

  function ufree_to_uh_pullback(ūh)
    ūfree = assemble_vector(ūh, instantiator.fe_space)
    instantiator_tangent = Tangent{FEFunctionInstantiator}(;
      fe_space=NoTangent())
    return instantiator_tangent, ūfree
  end

  return uh, ufree_to_uh_pullback
end

function ChainRulesCore.rrule(instantiator::FEFunctionInstantiator, ufree, udiri)
  uh = instantiator(ufree, udiri)

  function ufree_udiri_to_uh_pullback(ūh)
    ūfree = assemble_vector(ūh, instantiator.fe_space)
    ūdiri = assemble_vector(ūh, DirichletFESpace(instantiator.fe_space))
    instantiator_tangent = Tangent{FEFunctionInstantiator}(;
      fe_space=NoTangent())
    return instantiator_tangent, ūfree, ūdiri
  end

  return uh, ufree_udiri_to_uh_pullback
end
