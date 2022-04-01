struct ResidualCalculator
  compute_meshed_residual::Function
  assembly_fe_space::FESpace
end

"""
Compute the PDE residual vector.
  `uh` is the discretized PDE objective function.
"""
function (cal::ResidualCalculator)(uh)
  rh = cal.compute_meshed_residual(uh)
  assemble_vector(rh, assembly_fe_space)
end

function ChainRulesCore.rrule(cal::ResidualCalculator, uh)
  uh_to_rh = cal.compute_meshed_residual
  rh = uh_to_rh(uh)
  triangulations = get_domains(rh)
  residual = assemble_vector(rh, cal.assembly_fe_space)

  function uh_to_residual_pullback(r̄)
    r̄h = disassemble_residual_pullback(r̄, cal.assembly_fe_space, triangulations)
    ūh = DomainContribution()
    jac = jacobian(uh_to_rh, uh)
    for trian in triangulations
      cont = lazy_map(*, lazy_map(transpose, jac[trian]), r̄h[trian])
      add_contribution!(ūh, trian, cont)
    end
    cal_tangent = Tangent{ResidualCalculator}(;
      compute_meshed_residual=NoTangent(), assembly_fe_space=NoTangent())
    return cal_tangent, ūh
  end

  return residual, uh_to_residual_pullback
end

"""
Compute the PDE residual vector.
  `uh` is the discretized PDE objective function,
  `ph` is the discretized parameterized function.
"""
function (cal::ResidualCalculator)(uh, ph)
  rh = cal.compute_meshed_residual(uh, ph)
  assemble_vector(rh, cal.assembly_fe_space)
end

function ChainRulesCore.rrule(cal::ResidualCalculator, uh, ph)
  uh_to_rh(u) = cal.compute_meshed_residual(u, ph)
  ph_to_rh(p) = cal.compute_meshed_residual(uh, p)
  rh = cal.compute_meshed_residual(uh, ph)
  triangulations = get_domains(rh)
  residual = assemble_vector(rh, cal.assembly_fe_space)

  function uh_ph_to_residual_pullback(r̄)
    r̄h = disassemble_residual_pullback(r̄, cal.assembly_fe_space, triangulations)
    ujac, pjac = jacobian(uh_to_rh, uh), jacobian(ph_to_rh, ph)
    ūh, p̄h = DomainContribution(), DomainContribution()
    for trian in triangulations
      ucont = lazy_map(*, lazy_map(transpose, ujac[trian]), r̄h[trian])
      pcont = lazy_map(*, lazy_map(transpose, pjac[trian]), r̄h[trian])
      add_contribution!(ūh, trian, ucont)
      add_contribution!(p̄h, trian, pcont)
    end
    cal_tangent = Tangent{ResidualCalculator}(;
      compute_meshed_residual=NoTangent(), assembly_fe_space=NoTangent())
    return cal_tangent, ūh, p̄h
  end

  return residual, uh_ph_to_residual_pullback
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
