struct ResidualCalculatorArgs
  residual_func_of_uh_and_ph::Function
end

function (res_cal_args::ResidualCalculatorArgs)(uh, ph)
  res_cal_args.residual_func_of_uh_and_ph(uh, ph)
  return FEFunction(trial_func_args.fe_space, u)
end

function ChainRulesCore.rrule(res_cal_args::ResidualCalculatorArgs, uh, ph)
  uh_ph_to_rh = res_cal_args.residual_func_of_uh_and_ph
  residual = uh_ph_to_rh(uh, ph)
  function uh_ph_to_rh_pullback(r̄h)
    ujac = get_array(jacobian(u -> uh_ph_to_rh(u, ph), uh))
    ūh = lazy_map(*, lazy_map(transpose, ujac), r̄h)
    pjac = get_array(jacobian(p -> uh_ph_to_rh(uh, p), ph))
    p̄h = lazy_map(*, lazy_map(transpose, pjac), r̄h)
    res_cal_args_tangent = Tangent{ResidualCalculatorArgs}(;
      residual_func_of_uh_and_ph=NoTangent())
    return res_cal_args_tangent, ūh, p̄h
  end

  return residual, uh_ph_to_rh_pullback
end
