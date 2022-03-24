struct TrialFunctionArgs
  trial_fe_space::TrialFESpace
end

function (trial_func_args::TrialFunctionArgs)(u)
  return FEFunction(trial_func_args.trial_fe_space, u)
end

function ChainRulesCore.rrule(trial_f_args::TrialFunctionArgs, u)
  uh = trial_f_args(u)
  function u_to_uh_pullback(ūh)
    Ω, V0 = get_triangulation(uh), get_fe_space(uh).space
    term = DomainContribution()
    add_contribution!(term, Ω, ūh)
    trial_f_args_tangent = Tangent{TrialFunctionArgs}(;
      trial_fe_space=NoTangent())
    return trial_f_args_tangent, assemble_vector(term, V0)
  end

  return uh, u_to_uh_pullback
end
