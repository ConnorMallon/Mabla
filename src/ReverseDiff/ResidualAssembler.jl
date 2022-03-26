struct ResidualAssembler
  assembly_space::FESpace
end

function (assem::ResidualAssembler)(rh)
  assemble_vector(rh, assem.assembly_space)
end

function ChainRulesCore.rrule(assem::ResidualAssembler, rh)
  function rh_to_r_pullback(r̄)
    rh_assem = FEFunction(assem.assembly_space, r̄)
    cell_dof_vals = get_cell_dof_values(rh_assem)
    r̄h = DomainContribution()
    for trian in get_domains(rh)
      cell_ids = _compute_cell_ids(rh_assem, trian)
      add_contribution!(r̄h, trian, cell_dof_vals[cell_ids])
    end
    assem_tangent = Tangent{ResidualAssembler}(; assembly_space=NoTangent())
    return assem_tangent, r̄h
  end

  return assem(rh), rh_to_r_pullback
end
