struct ResidualCalculator
  residual_function::Function
end

function (cal::ResidualCalculator)(uh)
  cal.residual_function(uh)
end

function ChainRulesCore.rrule(cal::ResidualCalculator, uh)
  uh_to_rh = cal.residual_function
  residual = cal.residual_function(uh)
  function uh_to_rh_pullback(r̄h)
    jac = jacobian(u -> uh_to_rh(u), uh)
    ūh = DomainContribution()
    for trian in get_domains(r̄h)
      cont = lazy_map(*, lazy_map(transpose, jac[trian]), r̄h[trian])
      add_contribution!(ūh, trian, cont)
    end
    cal_tangent = Tangent{ResidualCalculator}(; residual_function=NoTangent())
    return cal_tangent, ūh
  end

  return residual, uh_to_rh_pullback
end

function (cal::ResidualCalculator)(uh, ph)
  cal.residual_function(uh, ph)
end

function ChainRulesCore.rrule(cal::ResidualCalculator, uh, ph)
  uh_ph_to_rh = cal.residual_function
  residual = uh_ph_to_rh(uh, ph)
  function uh_ph_to_rh_pullback(r̄h)
    ujac = jacobian(u -> uh_ph_to_rh(u, ph), uh)
    pjac = jacobian(p -> uh_ph_to_rh(uh, p), ph)
    ūh, p̄h = DomainContribution(), DomainContribution()
    for trian in get_domains(r̄h)
      ucont = lazy_map(*, lazy_map(transpose, ujac[trian]), r̄h[trian])
      pcont = lazy_map(*, lazy_map(transpose, pjac[trian]), r̄h[trian])
      add_contribution!(ūh, trian, ucont)
      add_contribution!(p̄h, trian, pcont)
    end
    cal_tangent = Tangent{ResidualCalculator}(; residual_function=NoTangent())
    return cal_tangent, ūh, p̄h
  end

  return residual, uh_ph_to_rh_pullback
end
