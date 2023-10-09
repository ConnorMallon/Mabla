"""
This is the method for optimizers from the FluxML family
"""
function _optimize!(
  f::AbstractLoss,
  g!::Function,
  x::AbstractArray,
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

  end
end
