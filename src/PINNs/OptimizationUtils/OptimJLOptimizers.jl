
"""
  This is Optim.jl first order optimizers
"""
function _optimize!(
  f::AbstractLoss,
  g!::Function,
  x::AbstractArray,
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
      res.ls_success,
      options.callback)

end
