struct ResidualAssemblyArgs
  assembly_space::FESpace
end

function (res_assem_args::ResidualAssemblyArgs)(rh)
  assemble_vector(rh, res_assem_args.assembly_space)
end

function ChainRulesCore.rrule(res_assem_args::ResidualAssemblyArgs, rh)
  function rh_to_r_pullback(r̄)
    r̄h = get_cell_dof_values(FEFunction(res_assem_args.assembly_space, r̄))
    return Tangent{ResidualAssemblyArgs}(; assembly_space=NoTangent()), r̄h
  end

  return res_assem_args(rh), rh_to_r_pullback
end
