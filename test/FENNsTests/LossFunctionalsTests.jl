# module LossFunctionalsTests

using Test
using Mabla
using Gridap
using Gridap.ReferenceFEs
using Flux
using DiffResults
using ReverseDiff
using Optim
using Optimisers
using ParameterSchedulers
using Plots

domain = (0.,1.)
partition = (1,)
model = CartesianDiscreteModel(domain,partition)

Ω = Triangulation(model)
Γ = BoundaryTriangulation(model)

N_Ω = 100
N_Γ = 1
quad_Ω = Quadrature(montecarlo,N_Ω)
quad_Γ = Quadrature(montecarlo,N_Γ)
dΩ = Measure(Ω, quad_Ω)
dΓ = Measure(Γ, quad_Γ)

refnn = buildFluxNN(model,[3],[tanh],1,Float32) # replicates below
# refnn = f64(Flux.Chain(Flux.Dense(length(partition),3,tanh),Flux.Dense(3,1)))
refnnfunc(x) = sum(refnn(get_array(x)))

θ, nnparammap = FluxNNParamMap(refnn)
cell_refnne = ReferenceNNE(model,nnparammap)
N = NNSpace(model,cell_refnne)

# for now every cell has same neural network 
θ_global = repeat(θ,num_cells(Ω))
uh = FEFunction(N,θ)

u(x) = sin(π*x[1]) + x[1]
f(x) = π*π*sin(π*x[1])
g(x) = x[1]

# Vanilla PINN loss for Poisson problem for Dirichlet boundary conditions
function loss(uh,dΩ,dΓ,β)
  res_Ω = f + Δ(uh)
  res_Γ = uh - g
  ∫(res_Ω*res_Ω)*dΩ + β*(∫(res_Γ*res_Γ)*dΓ)
end

pinn_loss = GenericPINNLoss(N,loss)
@test sum(pinn_loss(uh,dΩ,dΓ,1.0)) == pinn_loss(θ,dΩ,dΓ,1.0) == sum(loss(uh,dΩ,dΓ,1.0))

# low-level learning/training/optimization NN, TO DO: high-level API
# TO DO: include a scheduler for β inside the PINN loss
# possibly also extend to Neumann or mixed boundary conditions
# Haven't tested for MultiField cases, perhaps have to specialize
# for MultiField case based on the typeof(U)

function optimize!(
  loss::NNLoss,
  θ::Vector{T};
  num_epochs_ADAM = 0,
  α_start_ADAM = 0.2,
  max_epochs_LBFGS = 1000) where T

  j(θ) = loss(θ,dΩ,dΓ,200.0)

  opt = ParameterSchedulers.Scheduler(Step(λ = α_start_ADAM, γ = 0.2, step_sizes = [100,150,250,250]), Flux.ADAM())

  grad_result = DiffResults.GradientResult(θ)
  j_tape = ReverseDiff.GradientTape(j, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)

  history_loss = zeros(Float64, num_epochs_ADAM)

  for i in 1:num_epochs_ADAM
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    grad = DiffResults.gradient(grad_result)
    history_loss[i] = DiffResults.value(grad_result)
    println("loss at epoch (", i-1, "): ", history_loss[i])
    Flux.Optimise.update!(opt, θ, grad)
  end

  if max_epochs_LBFGS == 0
    push!(history_loss, j(θ))
    println("loss at epoch (", num_epochs, "): ", history_loss[num_epochs+1])
    return θ, history_loss
  end

  # LBFGS iterations

  function g!(G, θ)
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    G .= DiffResults.gradient(grad_result)
  end

  res = Optim.optimize(j, g!, θ, LBFGS(), Optim.Options(iterations=max_epochs_LBFGS, show_trace=true, store_trace=true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  history_loss = [history_loss..., [iteration.value for iteration in Optim.trace(res)]...]
  return res, history_loss
end

res, history_loss = optimize!(pinn_loss, θ; num_epochs_ADAM=500, α_start_ADAM=0.2, max_epochs_LBFGS=1000)

# TO DO: mimic the error trace from Optim.jl for the Optimisers.jl part of
# the optimization

uh = FEFunction(N,θ)
L2error = sqrt(sum(∫((u - uh)*(u-uh))*dΩ))

# simple plotting for 1D
u_plot(x) = u(Point(x))
uh_plot(x) = uh(Point(x))
err(x) = u_plot(x) - uh_plot(x)

x = domain[1]:0.001:domain[2]
uvals = u_plot.(x)
uhvals = uh_plot.(x)
errvals = err.(x)

plot(x,uvals,label="exact");
plot!(x,uhvals,label="pinnaprox",legend=:bottomright)

plot(x,errvals,label="pointwise_error", legend=:bottomright)

plot(1:length(history_loss), history_loss, xscale=:log10, yscale=:log10, minorgrid=true, label=false, xlabel="epochs", ylabel="pinn_loss")

# end
