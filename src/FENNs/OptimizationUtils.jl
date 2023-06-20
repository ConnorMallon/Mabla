using Gridap
using StaticArrays
using Gridap.Arrays
using ReverseDiff
using ForwardDiff
using DiffResults
using FiniteDifferences
using Flux
using Optim
using LinearAlgebra
using FillArrays

abstract type DiffTool <: MablaType end
abstract type ADTool <: DiffTool end

"""
  C - denotes true or false for compilation in ReverseDiff.jl
"""
struct ReverseDiffJL{C} <: ADTool
  function ReverseDiffJL(;compile::Bool=true)
    new{compile}()
  end
end

"""
  N - denotes the chunk size to be used in ForwardDiff.jl
"""
struct ForwardDiffJL{N} <: ADTool end

abstract type FDTool <: DiffTool end

"""
  M - denotes the method (need to have a relevant supertype)
  N - order of the finite difference
"""
struct FiniteDifferencesJL{M,N} <: FDTool end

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
  Defining an Optimization problem, provided to hide GenericLoss construction
  and to provide a translation of the high-level mathematical abstraction
"""
abstract type OptimizationProblem <: MablaType end

struct UnconstrainedOptimizationProblem{
  L<:AbstractLoss,
  V<:AbstractArray} <: OptimizationProblem

  ℓ::L
  θ::V
end

function OptimizationProblem(ℓ::L,θ::AbstractArray) where L <: GenericLoss
  UnconstrainedOptimizationProblem(ℓ,θ)
end

function OptimizationProblem(
  f::Function,uh::Gridap.FESpaces.FEFunction,fargs...;fkwargs...)

  U = Gridap.FESpaces.get_fe_space(uh)
  θ = get_params(uh)
  OptimizationProblem(f,U,θ,fargs...;fkwargs...)
end

function OptimizationProblem(op::WeakResidualOperator, p, θ)
  function loss(uh)
    r = op(uh)
    norm(r,p)
  end
  OptimizationProblem(loss,op.trialspace,θ)
end

function get_params(prob::OptimizationProblem)
  prob.θ
end

function UnconstrainedOptimizationProblem(
  f::Function,
  U::S,
  θ::AbstractArray,
  fargs...;
  fkwargs...) where S <: Union{Gridap.FESpace, Mabla.GenericParametricSpace}

  ℓ = GenericLoss(f,U,fargs...;fkwargs...)
  uh = U(θ)
  @assert ℓ(uh) == ℓ(θ)
  UnconstrainedOptimizationProblem(ℓ,θ)
end

function rebuild(
  prob::UnconstrainedOptimizationProblem,
  θ::AbstractArray,
  fargs...;
  fkwargs...)

  ℓ = rebuild(prob.ℓ,fargs...;fkwargs...)
  uh = ℓ.space(θ)
  @assert ℓ(uh) == ℓ(θ)
  UnconstrainedOptimizationProblem(ℓ,θ)
end

function rebuild(
  prob::UnconstrainedOptimizationProblem,
  U::S,
  θ::AbstractArray,
  fargs...;
  fkwargs...) where S <: Union{Gridap.FESpace, Mabla.GenericParametricSpace}

  ℓ = rebuild(prob.ℓ,U,fargs...;fkwargs...)
  uh = ℓ.space(θ)
  @assert ℓ(uh) == ℓ(θ)
  UnconstrainedOptimizationProblem(ℓ,θ)
end

function OptimizationProblem(
  f::Function,
  U::S,
  θ::AbstractArray,
  fargs...;
  fkwargs...) where S <: Union{Gridap.FESpace, Mabla.NNSpace}

  UnconstrainedOptimizationProblem(f,U,θ,fargs...;fkwargs...)
end

function OptimizationProblem(
  f::WeakResidualOperator,
  θ::AbstractArray,
  fargs...;
  fkwargs...)

  UnconstrainedOptimizationProblem(f,θ,fargs...;fkwargs...)
end

function UnconstrainedOptimizationProblem(
  op::WeakResidualOperator,
  θ::AbstractArray{T}) where T

  weights = Fill(T(1.0),length(θ))
  p = T(2.0)

  UnconstrainedOptimizationProblem(op,θ,weights,p;apply_root=true)
end

function UnconstrainedOptimizationProblem(
  op::WeakResidualOperator,
  θ::AbstractArray{T},
  weights::AbstractArray,
  p::AbstractFloat;
  apply_root::Bool = true) where T

  ℓ = WeakResidualLoss(op,weights,p;apply_root=apply_root)
  UnconstrainedOptimizationProblem(ℓ,θ)
end

"""
F - signature of object whose derivative we hold
D - signature of the DiffTool tool used
"""
struct GradientFunction{D,G,F}
  grad!::G
  function GradientFunction(g!,f,δ::DF) where DF <: DiffTool
    D = typeof(δ)
    G = typeof(g!)
    F = typeof(f)
    new{D,G,F}(g!)
  end
end

function GradientFunction(prob::OptimizationProblem, δ::ReverseDiffJL{true})
  GradientFunction(prob.ℓ, prob.θ, δ)
end

function GradientFunction(ℓ, x::AbstractArray, δ::ReverseDiffJL{true})
  tape = ReverseDiff.GradientTape(ℓ, x)
  compiled_tape = ReverseDiff.compile(tape)
  function g!(G,θ)
    ReverseDiff.gradient!(G, compiled_tape, θ)
  end
  GradientFunction(g!,ℓ,δ)
end

"""
when we have the cache as DiffResults, its means g! is capable of
extracting both gradient and the value at once, if using FiniteDifferences,
we have to make sure g! is written such that it complies similarly or use
a simple gradient cache. Checks not performed currently.
"""
function valgrad!(
  G::DiffResults.MutableDiffResult,
  g!::Function,
  f::GenericLoss,
  θ::AbstractArray)

  g!(G,θ)
  val = DiffResults.value(G)
  grad = DiffResults.gradient(G)
  val, grad
end

function Gridap.Arrays.return_cache(
  G::GradientFunction{D},
  θ::AbstractArray,
  opt::GenericOptimizer{N,M,:Optim}) where {D,N,M}

  nothing
end

function Gridap.Arrays.return_cache(
  G::GradientFunction{D},
  θ::AbstractArray,
  opt::GenericOptimizer{N,M,FluxJL}
  ) where {D<:Union{ReverseDiffJL,ForwardDiffJL},N,M}

  DiffResults.GradientResult(θ)
end

function get_loss_function(prob::OptimizationProblem)
  prob.ℓ
end

function get_gradient_function(∇::GradientFunction)
  ∇.grad!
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
struct OptimizationOptions{T,TCallback}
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

struct ToleranceState{T}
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

struct CallBackTrace{T1,T2,T3,T4}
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
struct OptimizationResults{V<:AbstractArray,M,S<:NamedTuple}
  history_iter::Vector{Int}
  history_f::Vector{Float64}
  history_g_norm::Vector{Float64}
  history_x::Vector{V}
  method::M
  x_abschange::Float64
  x_relchange::Float64
  x_abstol::Float64
  x_reltol::Float64
  x_converged::Bool
  f_abschange::Float64
  f_relchange::Float64
  f_abstol::Float64
  f_reltol::Float64
  f_converged::Bool
  g_residual::Float64
  g_abstol::Float64
  g_converged::Bool
  time_elapsed::Float64
  time_limit::Float64
  total_num_epochs::Int
  max_epochs::Int
  stopped_by::S
  convergence_success::Bool
end

function OptimizationResults(
  history_iter::Vector{Int},
  history_f::Vector{Float64},
  history_g_norm::Vector{Float64},
  history_x::Vector{V},
  method::M,
  tol_state::ToleranceState{T},
  stopped_by::S,
  convergence_success::Bool) where {V,M,S<:NamedTuple,T}

  OptimizationResults{V,M,S}(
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
    convergence_success)
end

function initial_x(res::OptimizationResults)
  deepcopy(res.X[1])
end

function minima(res::OptimizationResults)
  res.history_loss[end]
end

function minimizer(res::OptimizationResults)
  deepcopy(res.X[end])
end

"""
We dispatch the method based on the type of optimizer.
The GradientFunction provides the gradient function whose usage g!(G,θ)
The gradient cache - G needed to be provided depends on the type of
DiffTool used.
"""
function optimize!(
  prob::OptimizationProblem,
  ∇::GradientFunction,
  optimizer::GenericOptimizer{1,M},
  options::OptimizationOptions{T,TCallback} = OptimizationOptions()
  ) where {M,T,TCallback}

  G = return_cache(∇,prob.θ,optimizer)
  x = deepcopy(get_params(prob))
  g! = get_gradient_function(∇)
  f = get_loss_function(prob)

  res = _optimize!(f,x,g!,G,optimizer,options)
  res
end

"""
This is the method for optimizers from the FluxML family
"""
function _optimize!(
  f::AbstractLoss,
  x::AbstractArray,
  g!::Function,
  G::Union{AbstractArray,DiffResults.MutableDiffResult},
  optimizer::GenericOptimizer{1,M},
  options::OptimizationOptions{T,TCallback}
  ) where {M<:Flux.Optimise.AbstractOptimiser,T,TCallback}

  time_start = time()
  method = optimizer.opt
  optname = optimizer.name
  println("Starting optimization with $(optname)...")

  val,grad = valgrad!(G,g!,f,x)
  history_iter = [0,]
  history_f = [val]
  g_norm = norminf(grad)
  history_g_norm = [g_norm,]
  history_x = [deepcopy(x)]
  x_prev = similar(x)

  printoptstatus(history_iter[1], history_f[1], history_g_norm[1])

  # setting up the storage to store the trace #
  cb_bool = !(TCallback === Nothing)
  cb_bool || (stopped_by_callback = false)

  if options.store_trace
    max_storage_calls = num_callbacks(options.max_epochs, options.store_every)
    sizehint!(history_iter, max_storage_calls)
    sizehint!(history_f, max_storage_calls)
    sizehint!(history_g_norm, max_storage_calls)
  end

  if options.store_trace_x
    max_x_storage_calls = num_callbacks(options.max_epochs, options.  store_x_every*options.store_every)
    sizehint!(history_x, max_x_storage_calls)
  end

  time_elapsed = time() - time_start

  if cb_bool
    tr = CallBackTrace(0,time_elapsed,val,g_norm,x,grad)
    stopped_by_callback = options.callback(tr)
  end

  # checking the tolerances for stopping
  exit_here, stopped_by, convergence_success, tol_state =
    check_tol_and_update(options,x,val,g_norm,time_elapsed,stopped_by_callback)

  if exit_here
    println("Exiting as a stopping condition has been satisfied!")
    return OptimizationResults(
      history_f,
      history_g_norm,
      history_x,
      method,
      tol_state,
      stopped_by,
      convergence_success)
  end

  for i in 1:options.max_epochs

    # parameter update with the optimizer #
    x_prev .= x
    Flux.Optimise.update!(method, x, grad)
    val_prev = val
    val,grad = valgrad!(G,g!,f,x)
    g_norm = norminf(grad)

    time_elapsed = time() - time_start

    # user callback #
    if cb_bool && (rem(i-1,options.cb_freq) == 0)
      # build the trace for the user callback #
      tr = CallBackTrace(i,time_elapsed,val,g_norm,x,grad)
      stopped_by_callback = options.callback(tr)
    end

    # checking the tolerences #
    exit_here, stopped_by, convergence_success, tol_state =
      check_tol_and_update(
        options,
        x,
        x_prev,
        val,
        val_prev,
        g_norm,
        i,
        time_elapsed,
        stopped_by_callback)

    # main callback #
    if exit_here || (options.show_trace && rem(i-1,options.show_every) == 0)
      printoptstatus(i,val,g_norm)
    end

    if exit_here || (options.store_trace && rem(i-1,options.store_every) == 0)
      push!(history_iter,i)
      push!(history_f,val)
      push!(history_g_norm,g_norm)
      if exit_here || (options.store_trace_x && rem(i-1,options.store_x_every) == 0)
        push!(history_x,deepcopy(x))
      end
    end

    if exit_here
      println("Exiting as a stopping condition has been satisfied!")
      return OptimizationResults(
        history_iter,
        history_f,
        history_g_norm,
        history_x,
        method,
        tol_state,
        stopped_by,
        convergence_success)
    end

  end
end

function _optimize!(
  f::AbstractLoss,
  x::AbstractArray,
  g!::Function,
  G::Union{Nothing,AbstractArray,DiffResults.MutableDiffResult},
  optimizer::GenericOptimizer{1,M},
  options::OptimizationOptions{T,TCallback}
  ) where {M<:Optim.AbstractOptimizer,T,TCallback}

  method = optimizer.opt
  optname = optimizer.name
  println("Starting optimization with $(optname)...")

  val = f(x)
  grad = similar(x)
  g!(grad,x)
  g_norm = norminf(grad)
  history_iter = Vector{Int}()
  history_f = Vector{typeof(val)}()
  history_g_norm = Vector{typeof(g_norm)}()
  history_x = Vector{typeof(x)}()

  if options.store_trace
    max_storage_calls = num_callbacks(options.max_epochs, options.store_every)
    sizehint!(history_iter, max_storage_calls)
    sizehint!(history_f, max_storage_calls)
    sizehint!(history_g_norm, max_storage_calls)
  end

  if options.store_trace_x
    max_x_storage_calls = num_callbacks(options.max_epochs, options.  store_x_every*options.store_every)
    sizehint!(history_x, max_x_storage_calls)
  end

  cb_bool = !(TCallback === Nothing)

  # need to use tr[end] if store_trace=true, which we are not using here
  function cb(tr)
    if options.show_trace && rem(tr.iteration, options.show_every) == 0
      printoptstatus(tr.iteration, tr.value, tr.g_norm)
    end

    if options.store_trace && rem(tr.iteration,options.store_every) == 0
      push!(history_iter, tr.iteration)
      push!(history_f, tr.value)
      push!(history_g_norm, tr.g_norm)

      if options.store_trace_x && rem(tr.iteration,options.store_x_every) == 0
        push!(history_x, tr.metadata["x"])
      end
    end

    if cb_bool && rem(tr.iteration,options.cb_freq) == 0
      tr =
        CallBackTrace(
          tr.iteration,
          tr.metadata["time"],
          tr.value,
          tr.g_norm,
          tr.metadata["x"],
          tr.metadata["g(x)"])

      stopped_by_callback = options.callback(tr)
      return stopped_by_callback
    end

    return false
  end

  # transferring the optimization options to optim options
  # first we have the default options
  # tolerance checking is done by optim
  optim_options = Optim.Options(
    show_trace = false,
    store_trace = false,
    extended_trace = true,
    callback = cb,
    iterations = options.max_epochs,
    x_abstol = options.x_abstol,
    x_reltol = options.x_reltol,
    f_abstol = options.f_abstol,
    f_reltol = options.f_reltol,
    g_abstol = options.g_abstol,
    g_reltol = options.g_reltol,
    time_limit = options.time_limit)

  res = Optim.optimize(f, g!, x, method, optim_options)

  if options.show_trace && rem(res.iterations,options.show_every) ≠ 0
    printoptstatus(res.iterations,res.minimum,res.g_residual)
  end

  if options.store_trace
    if rem(res.iterations,options.store_every) ≠ 0
      push!(history_iter,res.iterations)
      push!(history_f,res.minimum)
      push!(history_f,res.g_residual)
    end
  else
    push!(history_iter, 0)
    push!(history_iter,res.iterations)
    push!(history_f, val)
    push!(history_f, res.minimum)
    push!(history_g_norm, grad)
    push!(history_g_norm, res.g_residual)
  end

  if options.store_trace_x
    if rem(res.iterations,options.store_x_every) ≠ 0
      push!(history_x,res.minimizer)
    end
  else
    push!(history_x, res.initial_x)
    push!(history_x, res.minimizer)
  end

  stopped_by = (x_converged=res.x_converged,
    f_converged=res.f_converged,
    g_converged=res.g_converged,
    stopped_by_callback=res.stopped_by[:callback],
    max_iterations_reached=res.iteration_converged,
    time_limit_exceeded=res.stopped_by[:time_limit])

  # construct the optimization result
  res =
    OptimizationResults(
      history_iter,
      history_f,
      history_g_norm,
      history_x,
      method,
      res.x_abschange,
      res.x_relchange,
      res.x_abstol,
      res.x_reltol,
      res.x_converged,
      res.f_abschange,
      res.f_relchange,
      res.f_abstol,
      res.f_reltol,
      res.f_converged,
      res.g_residual,
      res.g_abstol,
      res.g_converged,
      res.time_run,
      res.time_limit,
      res.iterations,
      options.max_epochs,
      stopped_by,
      res.ls_success)

end

export GenericOptimizer
export OptimizationProblem
export GradientFunction
export rebuild
export CallBackTrace
export optimize!
export OptimizationResults
export minima
export minimizer
export FluxJL
export OptimJL

# end # module
