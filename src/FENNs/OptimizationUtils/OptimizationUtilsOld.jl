module OptimizationUtils

using StaticArrays
using ReverseDiff

"""
The first optimiser is fixed (its ADAM) and with the second optimizer we would
be interested in experimenting with Optim's first order optimizers LBFGS and
BFGS. For now we won't be experimenting with the parameter `m` in LBFGS. Study
of the effect of optimizers is left to an other experimentation.

This optimize! function is aimed at other tunable parameter free `loss` function.
This is because with current implementation LBFGS or BFGS cannot allow changes
in other parameters. A constant steps based scheduling of β and restarting LBFGS/
BFGS could be done, we must note that this also requires on re-computation of the
priors for ReverseDiff.

In future we could split the optimization loops of ADAM and QNOptim if required.
To do this we will have to compute the priors for ReverseDiff outside and feed
it to the optimization functions, so as to avoid recomputation of ReverseDiff
tape and its compilation. Better to do this, so as to easily adapt to other
optimizer choices. Ofcourse, this is has to be upstreamed to `Mabla.jl`.

For now the losses are not stochastic but deterministic, and hence the
optimization is also deterministic in nature.
"""
function optimize!(
  θ::Vector{T}, # done
  loss::Function, # done
  validation_loss::Function, # into the cb
  validation_measures::SVector{D,<:Function} = SVector{0,Function}(); # into cb
  cb_freq::Int = 0, # into cb options
  store_trace_θ::Bool = false, # into cb options
  α_start_ADAM::Float64 = 0.1, # done, into opt
  ADAM_scheduler::ParameterSchedulers.Scheduler = ParameterSchedulers.Scheduler(Step(λ = α_start_ADAM, γ = 0.2, step_sizes = [50,50,100,100,200,500,1000]), Flux.ADAM()) # done into opt,
  max_epochs_ADAM::Int = 0, # into cb options
  QNOptim::Optim.FirstOrderOptimizer, # Quasi-Newton Optimiser BFGS or LBFGS
  # done, into opt
  max_epochs_QNOptim::Int = 2000 # into cb options
  ) where {D,T}

  @assert cb_freq ≥ 0 && cb_freq < min(max_epochs_ADAM, max_epochs_QNOptim) "Please provide `cb_freq` in the right range or set cb_freq = 0, if validation errors need not be calculated!"

  vld_measures_bool = (D != 0) # !iszero(D)
  # here we go with the decision that we always provide a validation_loss
  # it is also a good practice to have validation loss to quantify the progress
  # of learning, and to ensure there are no overfitting situations

  cb_bool = (cb_freq != 0)
  store_trace_θ = cb_bool && store_trace_θ
  # irrespective of the above we store θ_init and θ_final of the optimization

  num_params = length(θ) # we assume this remains fixed, also crucial for
  # ReverseDiff with tape compilation

  QNOptimName = structname(QNOptim) # this has to be added to the results as well

  max_ADAM_cb_calls = num_callbacks(max_epochs_ADAM, cb_freq)
  # this doesn't count the exit validation loss, but is included in cb calls
  # this is done to avoid repeatition of cb_calls for ADAM end and QNOptim
  # start epochs

  loss_grad_result = DiffResults.GradientResult(θ)
  loss_tape = ReverseDiff.GradientTape(loss, θ)
  compiled_loss_tape = ReverseDiff.compile(loss_tape)

  # these include the initial loss with initial θ and without the final update
  history_loss = zeros(Float64, max_epochs_ADAM)
  history_g_norm = zeros(Float64, max_epochs_ADAM)

  history_loss_validation = zeros(Float64, max_ADAM_cb_calls)
  history_vld_measures = zeros(MVector{D,Float64}, max_ADAM_cb_calls*vld_measures_bool)

  history_θ = zeros(T,0)
  sizehint!(history_θ, 2*num_params) # for initial and final θ

  if store_trace_θ && (max_ADAM_cb_calls != 0)
    sizehint!(history_θ, num_params*(max_ADAM_cb_calls+1))
    # for now the above assumes θ remains the same length
  end
  history_ADAM_epochs = Vector{NTuple{2,Int}}()
  history_QNOptim_epochs = Vector{NTuple{2,Int}}()

  θ_prev = deepcopy(θ)
  ϵ = eltype(θ)(1.0e-6)

  cb_counter = 0

  # ADAM iterations
  if max_epochs_ADAM != 0
    println("starting ADAM iterations...")
  else
    println("ADAM not scheduled, starting with $(QNOptimName)...")
  end

  # store θ_init even if store_trace_θ is set to false
  if !store_trace_θ
    append!(history_θ,θ)
  end
  # if store_trace_θ is true, initial θ is added before the first epoch update
  # inside the cb calls

  tmp_mvec = zeros(MVector{D,Float64})
  num_epochs_ADAM = max_epochs_ADAM

  for i in 1:max_epochs_ADAM
    ReverseDiff.gradient!(loss_grad_result, compiled_loss_tape, θ)
    grad = DiffResults.gradient(loss_grad_result)
    history_loss[i] = DiffResults.value(loss_grad_result)
    history_g_norm[i] = norm(grad)
    println("loss and g_norm at ADAM epoch (", i-1, "): ", history_loss[i], ", ", history_g_norm[i])
    if cb_bool && (rem(i-1,cb_freq) == 0) # callback probe
      cb_counter += 1
      validation_loss = validation_loss(θ)
      evaluate!(tmp_mvec, validation_measures, θ)
      history_loss_validation[cb_counter] = validation_loss
      history_vld_measures[cb_counter] .= tmp_mvec
      println("validation loss (", cb_counter-1, "): ", history_loss_validation[cb_counter])
      # probably can have a real-time loss and validation loss plot with UnicodePlots.jl
      if store_trace_θ
        append!(history_θ,θ)
      end
    end

    # all the above are for storing losses before current optimization update
    θ_prev .= θ
    Flux.Optimise.update!(ADAM_scheduler, θ, grad)
    if normdiff(θ,θ_prev) < ϵ # probably should have some condition on grad and loss like Optim.jl
      if i != max_epochs_ADAM
        num_epochs_ADAM = i
        resize!(history_loss,i)
        resize!(history_g_norm,i)
        resize!(history_loss_validation,cb_counter)
        resize!(history_vld_measures,cb_counter)
        println("ADAM stuck, jumping to $(QNOptimName), if scheduled!")
      end
      break
    end
  end

  @assert cb_counter == num_callbacks(num_epochs_ADAM, cb_freq)
  push!(history_ADAM_epochs, (1,num_epochs_ADAM))

  if max_epochs_QNOptim == 0
    ReverseDiff.gradient!(loss_grad_result, compiled_loss_tape, θ)
    push!(history_loss, DiffResults.value(loss_grad_result))
    push!(history_g_norm, norm(DiffResults.gradient(loss_grad_result)))
    # irrespective of what cb_freq is we always store the final state
    append!(history_θ,θ)
    cb_counter += 1
    validation_loss = validation_loss(θ)
    evaluate!(tmp_mvec, validation_measures, θ)
    push!(history_loss_validation, validation_loss)
    push!(history_vld_measures, tmp_mvec)

    println("loss and g_norm at ADAM epoch (", num_epochs_ADAM, "): ", history_loss[num_epochs_ADAM+1], ", ", history_g_norm[num_epochs_ADAM+1])
    println("validation loss (", cb_counter, "): ", history_loss_validation[cb_counter+1])
    total_num_epochs = num_epochs_ADAM
    return history_θ, history_loss, history_g_norm, history_loss_validation, history_L2error, history_H1error, history_ADAM_epochs, history_QNOptim_epochs, total_num_epochs, cb_freq
    # here instead we need to have approximation results struct
  end

  max_QNOptim_cb_calls = num_callbacks(max_epochs_QNOptim, cb_freq)

  sizehint!(history_loss, num_epochs_ADAM + max_epochs_QNOptim + 1)
  sizehint!(history_g_norm, num_epochs_ADAM + max_epochs_QNOptim + 1)

  sizehint!(history_loss_validation, cb_counter + max_QNOptim_cb_calls + 1)
  sizehint!(history_L2error, cb_counter + max_QNOptim_cb_calls + 1)
  sizehint!(history_H1error, cb_counter + max_QNOptim_cb_calls + 1)

  if store_trace_θ
    sizehint!(history_θ,length(history_θ) + num_params*(max_QNOptim_cb_calls + 1))
  end

  println("starting $(QNOptimName) iterations...")

  # BFGS/LBFGS iterations with energy, L2 and H1 errors over fine quadrature

  function g!(G, θ)
    ReverseDiff.gradient!(G, compiled_loss_tape, θ)
  end

  # resetting the callback counter for the new optimizer
  cb_counter = 0

  function cb(tr)
    θ_epoch = tr.metadata["x"]
    println("loss and g_norm at $(QNOptimName) epoch (", tr.iteration, "): ", tr.value, ", ", tr.g_norm)
    epoch = tr.iteration
    if cb_bool && (rem(epoch,cb_freq) == 0) # callback probe
      cb_counter += 1
      validation_loss = validation_loss(θ_epoch)
      evaluate!(tmp_mvec, validation_measures, θ_epoch)
      push!(history_loss_validation, validation_loss)
      push!(history_vld_measures, tmp_mvec)
      println("validation loss (", cb_counter-1, "): ", history_loss_validation[end])
      # probably can have a real-time loss and validation loss plot with UnicodePlots.jl
      if store_trace_θ
        append!(history_θ,θ_epoch)
      end
    end
    false
  end

  if !store_trace_θ
    append!(history_θ,θ)
  end

  res = Optim.optimize(loss, g!, θ, QNOptim, Optim.Options(callback = cb,iterations = max_epochs_QNOptim, show_trace=false, store_trace=false, extended_trace=true))

  @assert cb_counter == num_callbacks(res.iterations, cb_freq)

  θ_final = Optim.minimizer(res) # or else final θ is not updated

  # the final status is always part of the callback
  append!(history_θ, θ_final)
  validation_loss = validation_loss(θ_final)
  evaluate!(tmp_mvec, validation_measures, θ_final)
  push!(history_loss_validation, validation_loss)
  push!(history_vld_measures, tmp_mvec)

  push!(history_QNOptim_epochs, (num_epochs_ADAM + 1, num_epochs_ADAM + res.iterations))

  total_num_epochs = num_epochs_ADAM + res.iterations

  return history_θ, history_loss, history_g_norm, history_loss_validation, history_L2error, history_H1error, history_ADAM_epochs, history_QNOptim_epochs, total_num_epochs, cb_freq
end

end # module
