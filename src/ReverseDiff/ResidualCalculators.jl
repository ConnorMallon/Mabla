struct ResidualCalculator
  assembly_space::FESpace
  interpolation_spaces::Tuple{Vararg{FESpace}}
  compute_unassembled_residual::Function
end

"""
Compute the PDE residual vector.
  `pfrees` are vectors of free dof values of the discretized functions.
"""
function (cal::ResidualCalculator)(pfrees...)
  phs = _get_fe_functions(cal.interpolation_spaces, pfrees...)
  rh = cal.compute_unassembled_residual(phs...)
  assemble_vector(rh, cal.assembly_space)
end

function ChainRulesCore.rrule(cal::ResidualCalculator, pfrees...)
  phs = _get_fe_functions(cal.interpolation_spaces, pfrees...)
  phs_to_rh = cal.compute_unassembled_residual
  rh = phs_to_rh(phs...)
  triangulations = get_domains(rh)
  residual = assemble_vector(rh, cal.assembly_space)

  function pfrees_to_residual_pullback(r̄)
    r̄h = _restrict_cell_wise_residual(r̄, cal.assembly_space, triangulations)
    cal_jac(i) = jacobian(p -> phs_to_rh(phs[1:i-1]..., p, phs[i+1:end]...), phs[i])
    pjacs = [cal_jac(i) for i in eachindex(phs)]
    p̄hs = [DomainContribution() for _ in eachindex(phs)]
    for trian in triangulations, i in eachindex(pjacs)
      pcont = lazy_map(*, lazy_map(transpose, pjacs[i][trian]), r̄h[trian])
      add_contribution!(p̄hs[i], trian, pcont)
    end
    p̄s = [assemble_vector(p̄hs[i], cal.interpolation_spaces[i]) for i in eachindex(p̄hs)]
    cal_tangent = Tangent{ResidualCalculator}(; interpolation_spaces=NoTangent(),
      assembly_space=NoTangent(), compute_unassembled_residual=NoTangent())
    return cal_tangent, p̄s...
  end

  return residual, pfrees_to_residual_pullback
end

function _restrict_cell_wise_residual(r̄, fe_space, triangulations)
  r̄h_func = FEFunction(fe_space, r̄)
  cell_dof_vals = get_cell_dof_values(r̄h_func)
  r̄h = DomainContribution()
  for trian in triangulations
    cell_ids = _compute_cell_ids(r̄h_func, trian)
    add_contribution!(r̄h, trian, cell_dof_vals[cell_ids])
  end
  return r̄h
end

function _get_fe_functions(param_fe_spaces, pfrees...)
  @assert length(param_fe_spaces) == length(pfrees) "num of interpolation spaces must equal to num of free dofs vectors"

  phs = Vector{FEFunction}(undef, length(pfrees))
  for i in eachindex(pfrees)
    phs[i] = FEFunction(param_fe_spaces[i], pfrees[i])
  end
  return phs
end
