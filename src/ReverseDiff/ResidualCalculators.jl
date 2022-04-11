struct ResidualCalculator
  compute_unassembled_residual::Function
  assembly_fe_space::FESpace
end

"""
Compute the PDE residual vector.
  `uh` is the discretized PDE objective function,
  `phs` are the discretized parameterized functions.
"""
function (cal::ResidualCalculator)(uh, phs...)
  rh = cal.compute_unassembled_residual(uh, phs...)
  assemble_vector(rh, assembly_fe_space)
end

function ChainRulesCore.rrule(cal::ResidualCalculator, uh, phs...)
  uh_phs_to_rh = cal.compute_unassembled_residual
  rh = uh_phs_to_rh(uh, phs...)
  triangulations = get_domains(rh)
  residual = assemble_vector(rh, cal.assembly_fe_space)

  function uh_phs_to_residual_pullback(r̄)
    r̄h = disassemble_residual_pullback(r̄, cal.assembly_fe_space, triangulations)
    ujac = jacobian(u -> uh_phs_to_rh(u, phs...), uh)
    pjac(i) = jacobian(p -> uh_phs_to_rh(uh, phs[1:i-1]..., p, phs[i+1:end]...), phs[i])
    pjacs = map(pjac, 1:length(phs))
    ūh, p̄hs = DomainContribution(), map(_ -> DomainContribution(), phs)
    for trian in triangulations
      ucont = lazy_map(*, lazy_map(transpose, ujac[trian]), r̄h[trian])
      add_contribution!(ūh, trian, ucont)
      for i in eachindex(pjacs)
        pcont = lazy_map(*, lazy_map(transpose, pjacs[i][trian]), r̄h[trian])
        add_contribution!(p̄hs[i], trian, pcont)
      end
    end
    cal_tangent = Tangent{ResidualCalculator}(;
      compute_unassembled_residual=NoTangent(), assembly_fe_space=NoTangent())
    return cal_tangent, ūh, p̄hs...
  end

  return residual, uh_phs_to_residual_pullback
end

function disassemble_residual_pullback(r̄, fe_space, triangulations)
  r̄h_func = FEFunction(fe_space, r̄)
  cell_dof_vals = get_cell_dof_values(r̄h_func)
  r̄h = DomainContribution()
  for trian in triangulations
    cell_ids = _compute_cell_ids(r̄h_func, trian)
    add_contribution!(r̄h, trian, cell_dof_vals[cell_ids])
  end
  return r̄h
end
