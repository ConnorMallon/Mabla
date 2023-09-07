using Test
using Mabla
using Gridap
using Gridap.ReferenceFEs
using Flux
using DiffResults
using ReverseDiff
using Optim
using FillArrays
using StaticArrays
using Optimisers
using ParameterSchedulers
using Plots
using DrWatson

function optimize!(
  loss::Function,
  validation_errors::Function,
  θ::Vector{T};
  num_epochs_ADAM = 0,
  α_start_ADAM = 0.2,
  max_epochs_LBFGS = 1000) where T

  opt = ParameterSchedulers.Scheduler(Step(λ = α_start_ADAM, γ = 0.2, step_sizes = [50,50,100,100]), Flux.ADAM())

  grad_result = DiffResults.GradientResult(θ)
  j_tape = ReverseDiff.GradientTape(loss, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)

  history_loss = zeros(Float64, num_epochs_ADAM)
  history_loss_validation = zeros(Float64, num_epochs_ADAM)
  history_L2error = zeros(Float64, num_epochs_ADAM)
  history_H1error = zeros(Float64, num_epochs_ADAM)

  θ_prev = deepcopy(θ)
  ϵ = eltype(θ)(1.0e-6)

  # ADAM iterations

  println("starting ADAM iterations...")

  for i in 1:num_epochs_ADAM
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    grad = DiffResults.gradient(grad_result)
    history_loss[i] = DiffResults.value(grad_result)
    energy_validation, L2err, H1err = validation_errors(θ)
    history_loss_validation[i] = energy_validation
    history_L2error[i] = L2err
    history_H1error[i] = H1err
    println("loss at epoch (", i-1, "): ", history_loss[i])
    θ_prev .= θ
    Flux.Optimise.update!(opt, θ, grad)
    if normdiff(θ,θ_prev) < ϵ
      if i != num_epochs_ADAM
          num_epochs_ADAM = i
          resize!(history_loss,i)
          resize!(history_loss_validation,i)
          resize!(history_L2error,i)
          resize!(history_H1error,i)
      end
      println("ADAM stuck, jumping to LBFGS, if scheduled!")
      break
    end
  end

  sizehint!(history_loss_validation, num_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_L2error, num_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_H1error, num_epochs_ADAM + max_epochs_LBFGS + 1)

  if max_epochs_LBFGS == 0
    push!(history_loss, loss(θ))
    energy_validation, L2err, H1err = validation_errors(θ)
    push!(history_loss_validation, energy_validation)
    push!(history_L2error, L2err)
    push!(history_H1error, H1err)
    println("loss at epoch (", num_epochs_ADAM, "): ", history_loss[num_epochs_ADAM+1])
    return θ, history_loss
  end

  println("starting LBFGS iterations...")

  # LBFGS iterations with energy, L2 and H1 errors over fine MC

  function g!(G, θ)
    ReverseDiff.gradient!(G, compiled_j_tape, θ)
    # G .= DiffResults.gradient(grad_result)
  end

  # callback function to get various errors in real-time
  function cb(tr)
    θ_epoch = tr[end].metadata["x"]
    energy_validation, L2err, H1err = validation_errors(θ_epoch)
    push!(history_loss_validation, energy_validation)
    push!(history_L2error, L2err)
    push!(history_H1error, H1err)
    false # for now we don't stop the optimization process based onto
    # the validation errors
  end

  res = Optim.optimize(loss, g!, θ, LBFGS(), Optim.Options(callback = cb,iterations=max_epochs_LBFGS, show_trace=true, store_trace=true, extended_trace=true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  history_loss = [history_loss..., [iteration.value for iteration in Optim.trace(res)]...]

  return history_loss, history_loss_validation, history_L2error, history_H1error
end

# For Dirichlet problem
function PINNLossComplexManufacturedSol(
  dsnn::Optimisers.Restructure,
  u_exact::Function,
  quad::QuadratureComplex)

  f(x) = -Δ(u_exact,x,0)

  function domain_res(u,dΩ)
    res = f + Δ(u)
    sqres = res*res
    ∫(sqres)*dΩ
  end

  function boundary_res(u,dΓ)
    res = u - u_exact
    sqres = res*res
    ∫(sqres)*dΓ
  end

  function pinn_loss_mc(u::CellField,β)
    domain_res(u,quad.dΩ_mc) + β*boundary_res(u,quad.dΓ_mc)
  end

  function pinn_domain_loss_fine(u::CellField)
    domain_res(u,quad.dΩ_mc_fine)
  end

  function pinn_domain_loss_test(u::CellField)
    domain_res(u,quad.dΩ_mc_test)
  end

  function pinn_loss(θ,β)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,quad.Ω)
    sum(pinn_loss_mc(nncf,β))
  end

  function pinn_domain_loss_fine(θ)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,quad.Ω)
    sum(pinn_domain_loss_fine(nncf))
  end

  function pinn_domain_loss_test(θ)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,quad.Ω)
    sum(pinn_domain_loss_test(nncf))
  end

  function L2error(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*t.dΩ_mc_fine)
  end

  function L2error(θ::Vector)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,quad.Ω)
    L2error(nncf)
  end

  function H1error(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*t.dΩ_mc_fine)
  end

  function H1error(θ::Vector)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,quad.Ω)
    H1error(nncf)
  end

  function validation_losses(θ::Vector)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,quad.Ω)
    E_mc_fine(nncf), L2error(nncf), H1error(nncf)
  end

  function L2error_test(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*t.dΩ_mc_test)
  end

  function L2error_test(θ::Vector)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,quad.Ω)
    L2error_test(nncf)
  end

  function H1error_test(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*t.dΩ_mc_test)
  end

  function H1error_test(θ::Vector)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,quad.Ω)
    H1error_test(nncf)
  end

  function test_losses(θ)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,quad.Ω)
    E_mc_test(nncf), L2error_test(nncf), H1error_test(nncf)
  end

  LossComplex(pinn_loss,validation_losses,test_losses)
end

function PINNTraining()

end
