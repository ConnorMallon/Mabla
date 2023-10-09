abstract type OptimizationPkg <: MablaType end

struct OptimJL <: OptimizationPkg end
struct FluxJL <: OptimizationPkg end

abstract type AbstractOptimizer <: MablaType end

"""
  N - order of the optimizer
  M - optimizer or optimization method
  P - Pkg identifier
"""
struct GenericOptimizer{N,M,P} <: AbstractOptimizer
  opt::M
  name::String
  function GenericOptimizer(opt)
    name = optname(opt)
    N = get_opt_order(opt)
    M = typeof(opt)
    P = get_opt_pkg_identifier(opt)
    new{N,M,P}(opt,name)
  end
end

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

One challenge is having the flexibility for a user defined callback, that
works optimizers from Optimisers.jl and Optim.jl

Another challenge is the choice and handling the frequencies of storing the
trace

We need to wrap the callback into a struct which accepts both θ and uh, and
also has the expected return type (but this is not necessary and probably too
restrictive for the floating point types). Same thing should be probably be
done for the loss as well.
"""
struct OptimizationOptions{T,TCallback} <: MablaType
  x_abstol::T
  x_reltol::T
  f_abstol::T
  f_reltol::T
  g_abstol::T
  g_reltol::T
  max_epochs::Int
  show_trace::Bool
  show_every::Int
  store_trace::Bool
  store_every::Int # minimum of store_every and cb_freq (if > 0)
  store_trace_x::Bool
  store_x_every::Int # store_x_every in store_every sequence
  callback::TCallback # this for provided cb validations
  cb_freq::Int # this is with respect to the store_every
  time_limit::Float64
end

function OptimizationOptions(;
  x_abstol::Real = 0.0,
  x_reltol::Real = 0.0,
  f_abstol::Real = 0.0,
  f_reltol::Real = 0.0,
  g_abstol::Real = 1.0e-8,
  g_reltol::Real = 1.0e-8,
  max_epochs::Int = 10_000,
  show_trace::Bool = true,
  show_every::Int = 1,
  store_trace::Bool = true,
  store_every::Int = 1,
  store_trace_x::Bool = false,
  store_x_every::Int = 1,
  callback::TCallback = nothing,
  cb_freq::Int = 1,
  time_limit::Float64 = NaN) where TCallback

  # for now we don't have constraints between abstol and reltol pairs
  # changing the given values for consistency among each other
  # can be done here if deemed necessary downstream

  OptimizationOptions(promote(
    x_abstol,
    x_reltol,
    f_abstol,
    f_reltol,
    g_abstol,
    g_reltol)...,
    max_epochs,
    show_trace,
    show_every,
    store_trace,
    store_every,
    store_trace_x,
    store_x_every,
    callback,
    cb_freq,
    time_limit)
end

struct ToleranceState{T} <: MablaType
  x_abschange::T
  x_relchange::T
  x_abstol::T
  x_reltol::T
  x_converged::Bool
  f_abschange::T
  f_relchange::T
  f_abstol::T
  f_reltol::T
  f_converged::Bool
  g_residual::T
  g_abstol::T
  g_converged::Bool
  time_elapsed::T
  time_limit::T
  num_epochs::Int
  max_epochs::Int
end

struct CallBackTrace{T1,T2,T3,T4} <: MablaType
  iteration::Int
  time_elapsed::Float64
  value::T1
  g_norm::T2
  x::AbstractArray{T3}
  grad::AbstractArray{T4}
end

function return_convergence_status(
  x_converged::Bool,
  f_converged::Bool,
  g_converged::Bool,
  stopped_by_callback::Bool,
  max_iterations_reached::Bool,
  time_limit_exceeded::Bool)

  if x_converged || f_converged || g_converged || stopped_by_callback || max_iterations_reached || time_limit_exceeded

    stopped_by = (x_converged=x_converged,
      f_converged=f_converged,
      g_converged=g_converged,
      stopped_by_callback=stopped_by_callback,
      max_iterations_reached=max_iterations_reached,
      time_limit_exceeded=time_limit_exceeded)

    exit_here = true

    if x_converged || f_converged || g_converged
      convergence_success = true
    else
      convergence_success = false
    end

    return exit_here, stopped_by, convergence_success
  end

  stopped_by = (x_converged=false,
    f_converged=false,
    g_norm_converged=false,
    stopped_by_callback=false,
    max_iterations_reached=false,
    time_limit_exceeded=false)

  exit_here = false
  convergence_success = false

  return exit_here, stopped_by, convergence_success
end

function check_tol_and_update(
  options::OptimizationOptions,
  x::AbstractArray,
  x_prev::AbstractArray,
  f::AbstractFloat,
  f_prev::AbstractFloat,
  g_norm::AbstractFloat,
  iter::Int,
  time_elapsed::Float64,
  stopped_by_callback::Bool)

  x_abschange = norminf(x - x_prev)
  x_relchange = x_abschange/norminf(x_prev)
  x_converged = (x_abschange ≤ options.x_abstol) || (x_relchange ≤ options.x_reltol)
  f_abschange = abs(f - f_prev)
  f_relchange = f_abschange/abs(f_prev)
  f_converged = (f_abschange ≤ options.f_abstol) || (f_relchange ≤ options.f_reltol)
  g_converged = g_norm ≤ options.g_abstol
  max_iterations_reached = (iter == options.max_epochs)
  time_limit_exceeded = (time_elapsed > options.time_limit)

  state =
    ToleranceState(
      x_abschange,
      x_relchange,
      options.x_abstol,
      options.x_reltol,
      x_converged,
      f_abschange,
      f_relchange,
      options.f_abstol,
      options.f_reltol,
      f_converged,
      g_norm,
      options.g_abstol,
      g_converged,
      time_elapsed,
      options.time_limit,
      iter,
      options.max_epochs)

  exit_here, stopped_by, convergence_success =
    return_convergence_status(
      x_converged,
      f_converged,
      g_converged,
      stopped_by_callback,
      max_iterations_reached,
      time_limit_exceeded)

  return exit_here, stopped_by, convergence_success, state
end

"""
  To check initial state of tolerances, similar to that of Optim.jl approach
"""
function check_tol_and_update(
  options::OptimizationOptions,
  x::AbstractArray,
  f::AbstractFloat,
  g_norm::AbstractFloat,
  time_elapsed::Float64,
  stopped_by_callback::Bool)

  x_abschange = NaN
  x_relchange = NaN
  f_abschange = NaN
  f_relchange = NaN

  num_epochs = 0

  g_converged = !isfinite(f) || !isfinite(g_norm)
  f_converged = (g_norm ≤ options.g_abstol)
  time_limit_exceeded = (time_elapsed > options.time_limit)
  max_iterations_reached = (options.max_epochs == num_epochs)
  x_converged = false

  state =
    ToleranceState(
      x_abschange,
      x_relchange,
      options.x_abstol,
      options.x_reltol,
      x_converged,
      f_abschange,
      f_relchange,
      options.f_abstol,
      options.f_reltol,
      f_converged,
      g_norm,
      options.g_abstol,
      g_converged,
      time_elapsed,
      options.time_limit,
      num_epochs,
      options.max_epochs)

  exit_here, stopped_by, convergence_success =
    return_convergence_status(
      x_converged,
      f_converged,
      g_converged,
      stopped_by_callback,
      max_iterations_reached,
      time_limit_exceeded)

  return exit_here, stopped_by, convergence_success, state
end

"""
This should bundle all the required results from NN approximation via
optimization, so we that we can analyze the results and plot the variables
of interest.

This should have all features of the process of optimization. Along with the
OptimizerSetupCache and the OptimizationOptions, it should be a complete
reproducible model. Probably we will have a vector of traces and caches and
options depending on how many we use. The trace should have enough info
to pass it to the visualization tools from Gridap or of our choice, that will
be in the PostprocUtils.jl, so the design is to provide a vector of Opts with
all the parameter choices.

We note that the Vectors are not affected by rebinding when repeatedly using
push! inside a Struct (immutable)

Consult along with OptimizationOptions
"""
struct OptimizationResults{
  F,V<:AbstractArray,M,S<:NamedTuple,T,TCallback} <: MablaType
  history_iter::Vector{Int}
  history_f::Vector{F}
  history_g_norm::Vector{F}
  history_x::Vector{V}
  method::M
  x_abschange::T
  x_relchange::T
  x_abstol::T
  x_reltol::T
  x_converged::Bool
  f_abschange::T
  f_relchange::T
  f_abstol::T
  f_reltol::T
  f_converged::Bool
  g_residual::T
  g_abstol::T
  g_converged::Bool
  time_elapsed::Float64
  time_limit::Float64
  total_num_epochs::Int
  max_epochs::Int
  stopped_by::S
  convergence_success::Bool
  callback::TCallback
end

function OptimizationResults(
  history_iter::Vector{Int},
  history_f::Vector{F},
  history_g_norm::Vector{F},
  history_x::Vector{V},
  method::M,
  tol_state::ToleranceState{T},
  stopped_by::S,
  convergence_success::Bool,
  options::OptimizationOptions) where {F,V,M,T,S<:NamedTuple}

  OptimizationResults{F,V,M,T,S}(
    history_iter,
    history_f,
    history_g_norm,
    history_x,
    method,
    tol_state.x_abschange,
    tol_state.x_relchange,
    tol_state.x_abstol,
    tol_state.x_reltol,
    tol_state.x_converged,
    tol_state.f_abschange,
    tol_state.f_relchange,
    tol_state.f_abstol,
    tol_state.f_reltol,
    tol_state.f_converged,
    tol_state.g_residual,
    tol_state.g_abstol,
    tol_state.g_converged,
    tol_state.time_elapsed,
    tol_state.time_limit,
    tol_state.num_epochs,
    tol_state.max_epochs,
    stopped_by,
    convergence_success,
    options.callback)
end

function initial_x(res::OptimizationResults)
  deepcopy(res.history_x[1])
end

function minima(res::OptimizationResults)
  res.history_f[end]
end

function minimizer(res::OptimizationResults)
  deepcopy(res.history_x[end])
end

"""
We dispatch the method based on the type of optimizer.
The GradientFunction provides the gradient function whose usage g!(G,θ)
The gradient cache - G needed to be provided depends on the type of
DiffTool used.
"""
function optimize!(
  prob::OptimizationProblem,
  ∇::GradientFunction{D},
  θ::AbstractArray,
  optimizer::GenericOptimizer{1,M},
  options::OptimizationOptions{T,TCallback} = OptimizationOptions()
  ) where {D,M,T,TCallback}

  G = return_cache(∇,θ,optimizer)
  x = deepcopy(θ)
  g! = get_gradient_function(∇)
  f = get_loss_function(prob)

  res = _optimize!(f,g!,x,G,optimizer,options)
  res
end

# we have to be careful with parentmodule as it gives even the submodule names
# and not the pkg name
# for example for CartesianDiscreteModel it returns Gridap.Geometry
function get_opt_pkg_identifier(opt)
  parent_module_name = String(Symbol(Base.parentmodule(typeof(opt))))
  pkg = first(split(parent_module_name,"."))
  pkgname = pkg*"JL"
  eval(Symbol(pkgname))
end

function get_opt_pkg_identifier(opt::ParameterSchedulers.Scheduler)
  opt = opt.optim
  get_opt_pkg_identifier(opt)
end

# can replace both the below by String(Base.nameof(typeof(obj)))
"""
Extracting the name of struct from its instance
"""
function optname(opt)
  return String(typeof(opt).name.name)
end

function optname(opt::ParameterSchedulers.Scheduler)
  return String(typeof(opt.optim).name.name)
end

function get_opt_type(opt)
  typeof(opt)
end

function get_opt_type(opt::ParameterSchedulers.Scheduler)
  typeof(opt.optim)
end

"""
Extracting the order of the optimizer. We follow that optimizer order is
the order of derivatives require in the update step.
"""
function get_opt_order(opt::O) where O <: Optim.AbstractOptimizer
  if O <: Optim.FirstOrderOptimizer
    return 1
  elseif O <: Optim.SecondOrderOptimizer
    return 2
  elseif O <: Optim.ZerothOrderOptimizer
    return 0
  else
    println("Currently the provided optimizer is not supported here")
  end
end

"""
Assuming that all of Flux.jl or Optimisers.jl optimizers are gradient-based.
Also the ParameterSchedulers based on them.
"""
function get_opt_order(opt::O) where O <: Flux.Optimise.AbstractOptimiser
  return 1
end
