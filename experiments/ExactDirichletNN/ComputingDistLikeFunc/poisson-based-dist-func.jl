using Test
using Gridap
using Mabla
using Flux
using DiffResults
using ReverseDiff
using Optim
using Optimisers
using ParameterSchedulers
using Plots
using DrWatson

domain = (0.,1.,0.,1.)
partition = (5,5)
model = CartesianDiscreteModel(domain,partition)

nn = buildFluxNN(model,[5,5],[tanh,tanh],1)
θ,dsnn = Flux.destructure(nn)
nnfunc(x) = nn(get_array(x))[1]
Ω = Triangulation(model)
Γ = BoundaryTriangulation(model)
n̂ = get_normal_vector(Γ)

N_Ω_mc = 50
N_Γ_mc = 20
quad_Ω_mc = Quadrature(montecarlo,N_Ω_mc,T=Float32)
quad_Γ_mc = Quadrature(montecarlo,N_Γ_mc,T=Float32)
dΩ_mc = Measure(Ω, quad_Ω_mc)
dΓ_mc = Measure(Γ, quad_Γ_mc)

N_Ω_mc_fine = 100
N_Γ_mc_fine = 100
quad_Ω_mc_fine = Quadrature(montecarlo,N_Ω_mc,T=Float32)
quad_Γ_mc_fine = Quadrature(montecarlo,N_Γ_mc,T=Float32)
dΩ_mc_fine = Measure(Ω, quad_Ω_mc)
dΓ_mc_fine = Measure(Γ, quad_Γ_mc)

order = 2
N = 2*order
dΩ = Measure(Ω,N)
dΓ = Measure(Γ,N)

f(x) = 1.0
reffe = ReferenceFE(lagrangian,Float64,order)
a(u,v) = ∫(∇(u)⋅∇(v))*dΩ
l(v) = ∫(f*v)*dΩ
V = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
U = TrialFESpace(V,0.0)
op = AffineFEOperator(a,l,U,V)
u_fe = solve(op)

a_mc(u,v) = ∫(∇(u)⋅∇(v))*dΩ_mc
l_mc(v) = ∫(f*v)*dΩ_mc

E(v) = 0.5*a_mc(v,v) - l_mc(v)
β = 20
E_DeepNitsche(v) = E(v) + β*(∫(v*v)*dΓ_mc) -
                   ∫(v*∇(v)⋅n̂)*dΓ_mc

function energy_loss_DeepNitsche(θ)
  nn = dsnn(θ)
  nnfunc(x) = nn(get_array(x))[1]
  nncf = CellField(nnfunc,Ω,ReferenceDomain())
  sum(E_DeepNitsche(nncf))
end

function L2error(uh)
  err = uh - u
  sum(∫(err*err)*dΩ_mc_fine)
end

function E_fine(v)
  0.5(∫(∇(u)⋅∇(v))*dΩ_mc_fine) - ∫(f*v)*dΩ_mc_fine
end

function H1error(uh)
  err = uh - u
  ∇err = ∇(err)
  sum(∫(err*err + ∇err⋅∇err)*dΩ_mc_fine)
end

function optimize!(
  j::Function,
  θ::Vector{T};
  num_epochs_ADAM = 0,
  α_start_ADAM = 0.2,
  max_epochs_LBFGS = 1000) where T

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

energy_optimal = sum(0.5*a(u_fe,u_fe) - l(u_fe))

θ_DeepNitsche = deepcopy(θ)
res_DeepNitsche, history_loss_DeepNitsche = optimize!(energy_loss_DeepNitsche, θ_DeepNitsche; num_epochs_ADAM=200, α_start_ADAM=0.2, max_epochs_LBFGS=1500)
