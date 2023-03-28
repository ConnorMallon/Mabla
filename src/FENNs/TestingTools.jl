using Gridap.ReferenceFEs
using Gridap
using Flux
using DiffResults
using ReverseDiff
using Optim
using FillArrays
using StaticArrays
using Optimisers
using ParameterSchedulers
using LinearAlgebra








# this is when exact boundary imposition is not considered
struct ApproxResultsWithBCsLosses{
  F<:AbstractFloat, U<:CellField, T<:Triangulation}

  uh::U
  Ω::T
  θ_init::Vector{F}
  θ::Vector{F}
  history_loss::Vector{Float64}
  history_domain_loss::Vector{Float64}
  history_boundary_loss::Vector{Float64}
  history_loss_validation::Vector{Float64}
  history_domain_validation_loss::Vector{Float64}
  history_boundary_validation_loss::Vector{Float64}
  history_L2error::Vector{Float64}
  history_boundary_L2error::Vector{Float64}
  history_H1error::Vector{Float64}
  history_boundary_H1error::Vector{Float64}
end

# for the loss complex we have to divide it into 3 generic parts
# train loss, validation loss, auxillary errors like L2 or H1
# and then test error, auxillary errors come under test but we are
# going to include them into validation case
# all these are functions of flattened parameter vector, θ
struct LossComplex{L<:Function,V<:Function,T<:Function}
  loss::L
  validation_losses::V
  test_losses::T
end

function optimize!(
  loss::Function, # energy loss
  validation_errors::Function,
  θ::Vector{T};
  max_epochs_ADAM = 0,
  α_start_ADAM = 0.1,
  max_epochs_LBFGS = 2000) where T

  # this can be input as well for the generality
  opt = ParameterSchedulers.Scheduler(Step(λ = α_start_ADAM, γ = 0.2, step_sizes = [50,50,100,100,200,500,1000]), Flux.ADAM())

  grad_result = DiffResults.GradientResult(θ)
  j_tape = ReverseDiff.GradientTape(loss, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)

  history_loss = zeros(Float64, max_epochs_ADAM)
  history_g_norm = zeros(Float64, max_epochs_ADAM)
  history_loss_validation = zeros(Float64, max_epochs_ADAM)
  history_L2error = zeros(Float64, max_epochs_ADAM)
  history_H1error = zeros(Float64, max_epochs_ADAM)
  history_ADAM_epochs = Vector{NTuple{2,Int}}()
  history_LBFGS_epochs = Vector{NTuple{2,Int}}()

  θ_prev = deepcopy(θ)
  ϵ = eltype(θ)(1.0e-6)

  # ADAM iterations
  if max_epochs_ADAM != 0
    println("starting ADAM iterations...")
  end

  for i in 1:max_epochs_ADAM
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    grad = DiffResults.gradient(grad_result)
    history_loss[i] = DiffResults.value(grad_result)
    history_g_norm[i] = norm(grad)
    energy_validation, L2err, H1err = validation_errors(θ)
    history_loss_validation[i] = energy_validation
    history_L2error[i] = L2err
    history_H1error[i] = H1err
    println("loss and g_norm at ADAM epoch (", i-1, "): ", history_loss[i], ", ", history_g_norm[i])
    θ_prev .= θ
    Flux.Optimise.update!(opt, θ, grad)
    if normdiff(θ,θ_prev) < ϵ
      if i != max_epochs_ADAM
          max_epochs_ADAM = i
          resize!(history_loss,i)
          resize!(history_g_norm,i)
          resize!(history_loss_validation,i)
          resize!(history_L2error,i)
          resize!(history_H1error,i)
      end
      println("ADAM stuck, jumping to LBFGS, if scheduled!")
      break
    end
  end

  push!(history_ADAM_epochs, (1,max_epochs_ADAM))

  sizehint!(history_loss_validation, max_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_L2error, max_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_H1error, max_epochs_ADAM + max_epochs_LBFGS + 1)

  if max_epochs_LBFGS == 0
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    push!(history_loss, DiffResults.value(grad_result))
    push!(history_g_norm, norm(DiffResults.gradient(grad_result)))
    energy_validation, L2err, H1err = validation_errors(θ)
    push!(history_loss_validation, energy_validation)
    push!(history_L2error, L2err)
    push!(history_H1error, H1err)
    println("loss and g_norm at ADAM epoch (", max_epochs_ADAM, "): ", history_loss[max_epochs_ADAM+1], ", ", history_g_norm[max_epochs_ADAM+1])
    return θ, history_loss
  end

  println("starting LBFGS iterations...")

  # LBFGS iterations with energy, L2 and H1 errors over fine MC

  function g!(G, θ)
    ReverseDiff.gradient!(G, compiled_j_tape, θ)
  end

  function cb(tr)
    t = tr[end]
    θ_epoch = t.metadata["x"]
    println("loss and g_norm at LBFGS epoch (", t.iteration, "): ", t.value, ", ", t.g_norm)
    energy_validation, L2err, H1err = validation_errors(θ_epoch)
    push!(history_loss_validation, energy_validation)
    push!(history_L2error, L2err)
    push!(history_H1error, H1err)
    false # for now we don't stop the optimization process based onto
    # the validation errors
  end

  res = Optim.optimize(loss, g!, θ, LBFGS(), Optim.Options(callback = cb,iterations = max_epochs_LBFGS, show_trace=false, store_trace=true, extended_trace=true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  tr = Optim.trace(res)

  history_loss = Float64[history_loss..., [iteration.value for iteration in tr]...]

  history_g_norm = Float64[history_g_norm..., [iteration.g_norm for iteration in tr]...]

  push!(history_LBFGS_epochs, (max_epochs_ADAM + 1, max_epochs_ADAM + length(tr)-1))

  total_num_epochs = max_epochs_ADAM + length(tr) - 1

  return history_loss, history_g_norm, history_loss_validation, history_L2error, history_H1error, history_ADAM_epochs, history_LBFGS_epochs, total_num_epochs
end


function LossComplexDeepRitz(
  dsnn::Optimisers.Restructure,
  β::AbstractFloat, # Dirichlet Penalization parameter
  p::AbstractFloat, # Dirichlet loss L^p norm
  u_exact::Function,
  quad::QuadratureComplex{T}) where T

  β = T(β)

  f(x) = -Δ(u_exact,x,0)
  a(u,v,dΩ) = ∫(∇(u)⋅∇(v))*dΩ
  l(v,dΩ) = ∫(f*v)*dΩ
  E(v,dΩ,dΓ) = sum(0.5*a(v,v,dΩ) - l(v,dΩ)) + β*∫((u-u_exact)^p)*dΓ

  E_mc(v) = E(v, quad.dΩ_mc, quad.dΓ_mc)
  E_mc_fine(v) = E(v, quad.dΩ_mc_fine, quad.dΓ_mc_fine)
  E_mc_test(v) = E(v, quad.dΩ_mc_test, quad.dΓ_mc_fine)

  ucf = CellField(u_exact,quad.Ω)
  energy_optimal = E_mc_test(ucf)
  println("optimal energy value = ", energy_optimal)

  function energy_exact_diri(θ)
    nnansatz = dsnn(θ)
    E_mc(nnansatz)
  end

  function energy_fine_exact_diri(θ)
    nnansatz = dsnn(θ)
    E_mc_fine(nnansatz)
  end

  function energy_test_exact_diri(θ)
    nnansatz = dsnn(θ)
    E_mc_test(nnansatz)
  end

  function L2error(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_fine)
  end

  function L2error(θ::Vector)
    nnansatz = dsnn(θ)
    L2error(nnansatz)
  end

  function H1error(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*quad.dΩ_mc_fine)
  end

  function H1error(θ::Vector)
    nnansatz = dsnn(θ)
    H1error(nnansatz)
  end

  function validation_losses(θ::Vector)
    nnansatz = dsnn(θ)
    E_mc_fine(nnansatz), L2error(nnansatz), H1error(nnansatz)
  end

  function L2error_test(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_test)
  end

  function L2error_test(θ::Vector)
    nnansatz = dsnn(θ)
    L2error_test(nnansatz)
  end

  function H1error_test(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*quad.dΩ_mc_test)
  end

  function H1error_test(θ::Vector)
    nnansatz = dsnn(θ)
    H1error_test(nnansatz)
  end

  function test_losses(θ)
    nnansatz = dsnn(θ)
    E_mc_test(nnansatz), L2error_test(nnansatz), H1error_test(nnansatz)
  end

  energy_optimal, LossComplex(energy_exact_diri,validation_losses,test_losses)
end



### Deep Ritz and Deep Nitsche Loss complexes and drivers ###
# β has to be an input to the LossComplex constructors
# we have to use dsnn as a constructor of the neural network
# which like above returns an NN CellField
# ApproxResultsWithBCsLosses needs to be updated, with inclusion of β
# a strategy would be modify β based on the status the validation loss
# may be something like if it keeps increasing for more than 10 iterations
# then increase β
# In case of LBFGS we will have to restart the optimization process
# would be good have a strategy to to initialize ADAM from LBFGS
