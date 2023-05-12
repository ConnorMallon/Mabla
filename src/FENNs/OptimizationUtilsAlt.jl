module OptimizationUtilsAlt

using StaticArrays

# ideally we would like to provide various options for AD

# use args and kwargs to pass options to Optimisers or Optim
# check Optimization.jl for future shift, but check if flexible
# enough for our use case, there is also NLSolve.jl ...

# The internal AD is not controlled here and can be chosen
# in the loss construction
# FiniteDifferences are cheap and easy to do AD through them
# so we can possibly start with FD and shift to others
# if we use FD, we could possibly use Zygote as well
# we would want this to work with Lux.jl as well
using Mabla
using ReverseDiff
using Gridap
using ForwardDiff
using FiniteDifferences
using Zygote
using Flux
using Optim
using ParameterSchedulers

"""
This is something similar to and inspired from that of Optim.jl's
Options but has fields only relevant to our use case, we do not use
Optim.Options due to unavailability of options we need, for
example, just storing the trace of parameters but not other traces,
which by default is possible through extended_trace option, and we would
required to use callback. We also want to reduce the use effort in
writing the callback, but may be we should be flexible to allow
user defined callbacks as well

some options are not included in below, which we set to be fixed inside
for Optim.jl, we always store the history.

We assume callback function accepts parameters of the optimization problem
"""
struct OptimizationOptions{T,TCallback}
  θ_abstol::T
  θ_reltol::T
  f_abstol::T
  f_reltol::T
  g_abstol::T
  g_reltol::T
  max_epochs::Int
  show_every::Int # this is for f and g_norm, also shown with cb
  store_trace_f::Bool
  store_trace_gnorm::Bool
  store_every::Int # minimum store_every and cb_freq (if > 0)
  store_trace_θ::Bool
  store_θ_every::Int # store_x_every in store_every sequence
  callback::TCallback # this for provided cb validations
  cb_freq::Int # this is with respect to the store_θ_every, so as to align
  show_cb::Bool
  store_trace_cb::Bool
end

function OptimizationOptions(;
  θ_abstol::Real = 0.0,
  θ_reltol::Real = 0.0,
  f_abstol::Real = 0.0,
  f_reltol::Real = 0.0,
  g_abstol::Real = 1.0e-8,
  g_reltol::Real = 1.0e-8,
  max_epochs::Int = 1000,
  show_every::Int = 1,
  store_trace_f::Bool = true,
  store_trace_gnorm::Bool = true,
  store_every::Int = 1,
  store_trace_θ::Bool = false,
  store_θ_every::Int = store_every*store_trace_θ,
  callback::TCallback = nothing,
  cb_freq::Int = 1,
  show_cb::Bool = true,
  store_trace_cb::Bool = true)

  # for now we don't have constraints between abstol and reltol pairs
  # changing the given values for consistency among each other
  # can be done here if deemed necessary downstream

  cb_bool = !(TCallback === Nothing)
  cb_freq = cb_bool*cb_freq
  show_cb = cb_bool && show_cb
  store_trace_cb = cb_bool && store_trace_cb

  OptimizationOptions(promote(
    θ_abstol,
    θ_reltol,
    f_abstol,
    f_reltol,
    g_abstol,
    g_reltol,
    max_epochs,
    show_every,
    store_trace_f,
    store_trace_gnorm,
    store_every,
    store_trace_θ,
    store_θ_every,
    callback,
    cb_freq,
    show_cb,
    store_trace_cb))
end

function optimize!(
  f::GenericLoss,
  g!::Function,
  θ::Vector{T},
  opt::Flux.Optimise.AbstractRule;
  options::OptimizationOptions{T,TCallback}
  ) where {T,TCallback}

  sch = ParameterSchedulers.Constant(opt.η)
  opt_sch = ParameterSchedulers.Scheduler(sch, opt)

  optimize!(f, g!, θ, opt_sch, options)
end

function optimize!(
  f::GenericLoss,
  g!::Function,
  θ::Vector{T},
  opt::ParameterSchedulers.Scheduler;
  options::OptimizationOptions{T,TCallback}
  ) where {T,TCallback}

  cb_bool = !(TCallback === Nothing)
  num_params = length(θ)
  name_opt = structname(opt)
  max_cb_calls = num_callbacks(options.max_epochs, options.cb_freq)

  max_loss_history = num_callbacks(options.max)


end

function optimize!(
  f::GenericLoss,
  g!::Function,
  θ::Vector{T},
  opt::Optim.AbstractOptimizer,
  options::OptimizationOptions{T,TCallback}
  ) where {T,TCallback}




end



end # module
