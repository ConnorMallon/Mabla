struct TrialFunctionArgs
  trial_fe_space::TrialFESpace
end

function (trial_func_args::TrialFunctionArgs)(u)
  return FEFunction(trial_func_args.trial_fe_space, u)
end

function ChainRulesCore.rrule(trial_f_args::TrialFunctionArgs, u)
  uh = trial_f_args(u)
  function u_to_uh_pullback(ūh)
    Ω, V0 = uh.cell_field.trian, uh.fe_space.space
    term = DomainContribution()
    add_contribution!(term, Ω, ūh)
    trial_f_args_tangent = Tangent{TrialFunctionArgs}(;
      trial_fe_space=NoTangent())
    return trial_f_args_tangent, assemble_vector(term, V0)
  end

  return uh, u_to_uh_pullback
end
