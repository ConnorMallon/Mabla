#=
Here we experiment whether having a P1 Finite Element equivalent of the
distance or distance-like function for exact imposition of boundary conditions
for PINNs is good enough

Actually there is no requirement of being a distance function, just that it
has to be positive and with a concave shape overall so that the slope is not
close to zero at the boundary or else where

In this case, we just have a homogeneous Dirichlet data case

We can check how things change based on refinement of the grid
and the neural network depth and width, and the order FE which we
are projecting to.

There might be cases if not careful with β the energy can go unbounded
and go towards negative infinity, we have to have a scheduler for β,
have to check if a Scheduling mechanism is available for LBFGS. For now
having β as a constant

parameters that we have are cell-size, order, MC points and dimension
=#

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
using DrWatson

domain = (0.0,1.0,0.0,1.0)
partition = (4,4)
model = CartesianDiscreteModel(domain,partition)

ϕ_exact(x) = x[1]*(1-x[1])*x[2]*(1-x[2])
u(x) = sin(π*x[1])*sin(π*x[2])
f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])

nn = buildFluxNN(model,[5,5],[tanh,tanh],1)
θ,dsnn = Flux.destructure(nn)
nnfunc(x) = nn(get_array(x))[1]

order = 1
reffe = ReferenceFE(lagrangian,Float64,order)
# reffe = ReferenceFE(lagrangian,Float32,order) # using Float32 throws
# an error when we evaluate E(ϕ_h) but not when E(ϕ_cf), this is even when
# the domain is taken as Float32 tuple
V = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
U = TrialFESpace(V,0.0)
Ω = Triangulation(model)
Γ = BoundaryTriangulation(model)
n̂ = get_normal_vector(Γ)

ϕ_h = interpolate_everywhere(ϕ_exact, U)
ϕ_cf = CellField(ϕ_exact,Ω,ReferenceDomain())

N = 4*order
dΩ = Measure(Ω,N,T=Float32)
dΓ = Measure(Γ,N,T=Float32)
N_Ω_mc = 30
N_Γ_mc = 10
quad_Ω_mc = Quadrature(montecarlo,N_Ω_mc,T=Float32)
quad_Γ_mc = Quadrature(montecarlo,N_Γ_mc,T=Float32)
dΩ_mc = Measure(Ω, quad_Ω_mc)
dΓ_mc = Measure(Γ, quad_Γ_mc)

N_Ω_mc_fine = 100
N_Γ_mc_fine = 50
quad_Ω_mc_fine = Quadrature(montecarlo,N_Ω_mc,T=Float32)
quad_Γ_mc_fine = Quadrature(montecarlo,N_Γ_mc,T=Float32)
dΩ_mc_fine = Measure(Ω, quad_Ω_mc)
dΓ_mc_fine = Measure(Γ, quad_Γ_mc)

a(u,v) = ∫(∇(u)⋅∇(v))*dΩ
l(v) = ∫(f*v)*dΩ

a_mc(u,v) = ∫(∇(u)⋅∇(v))*dΩ_mc
l_mc(v) = ∫(f*v)*dΩ_mc

# ideally should be inside a struct
β_DeepRitz = 200
β_DeepNitsche = 200

E(v) = 0.5*a_mc(v,v) - l_mc(v)
E_DeepRitz(v) = E(v) + β_DeepRitz*(∫((v - u)*(v - u))*dΓ_mc)
E_DeepNitsche(v) = E(v) + β_DeepNitsche*(∫((v - u)*(v - u))*dΓ_mc) -
                   ∫((v-u)*∇(v)⋅n̂)*dΓ_mc

function energy_loss_exact_diri(θ)
  nn = dsnn(θ)
  nnfunc(x) = nn(get_array(x))[1]
  nncf = CellField(nnfunc,Ω,ReferenceDomain())
  nnansatz = nncf * ϕ_cf
  sum(E(nnansatz))
end

function energy_loss_exact_fe_diri(θ)
  nn = dsnn(θ)
  nnfunc(x) = nn(get_array(x))[1]
  nncf = CellField(nnfunc,Ω,ReferenceDomain())
  nnansatz = nncf * ϕ_h
  sum(E(nnansatz))
end

function energy_loss_DeepRitz(θ)
  nn = dsnn(θ)
  nnfunc(x) = nn(get_array(x))[1]
  nncf = CellField(nnfunc,Ω,ReferenceDomain())
  sum(E_DeepRitz(nncf))
end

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

ucf = CellField(u,Ω,ReferenceDomain())
energy_optimal = sum(E(ucf))

θ_exact_diri = deepcopy(θ)
θ_exact_fe_diri = deepcopy(θ)
θ_DeepRitz = deepcopy(θ)
θ_DeepNitsche = deepcopy(θ)

res_exact_diri, history_loss_exact_diri = optimize!(energy_loss_exact_diri, θ_exact_diri; num_epochs_ADAM=200, α_start_ADAM=0.2, max_epochs_LBFGS=1500)

res_exact_fe_diri, history_loss_exact_fe_diri = optimize!(energy_loss_exact_fe_diri, θ_exact_fe_diri; num_epochs_ADAM=200, α_start_ADAM=0.2, max_epochs_LBFGS=1500)

res_DeepRitz, history_loss_DeepRitz = optimize!(energy_loss_DeepRitz, θ_DeepRitz; num_epochs_ADAM=200, α_start_ADAM=0.2, max_epochs_LBFGS=1500)

res_DeepNitsche, history_loss_DeepNitsche = optimize!(energy_loss_DeepNitsche, θ_DeepNitsche; num_epochs_ADAM=200, α_start_ADAM=0.2, max_epochs_LBFGS=1500)

# with MonteCarlo quadrature
op = AffineFEOperator(a_mc,l_mc,U,V)
uh = solve(op)
energy_uh = sum(E_fine(uh))
uh_L2error = L2error(uh)
uh_H1error = H1error(uh)

# with Gauss quadrature
op = AffineFEOperator(a,l,U,V)
uh = solve(op)
energy_uh = sum(E_fine(uh))
uh_L2error = L2error(uh)
uh_H1error = H1error(uh)

nn_exact_diri = dsnn(θ_exact_diri)
nnfunc_exact_diri(x) = nn_exact_diri(get_array(x))[1]
nncf_exact_diri = CellField(nnfunc_exact_diri,Ω,ReferenceDomain())
uh_exact_diri = ϕ_cf*nncf_exact_diri
energy_exact_diri = sum(E_fine(uh_exact_diri))
L2err_exact_diri = L2error(uh_exact_diri)
H1err_exact_diri = H1error(uh_exact_diri)

nn_exact_fe_diri = dsnn(θ_exact_fe_diri)
nnfunc_exact_fe_diri(x) = nn_exact_fe_diri(get_array(x))[1]
nncf_exact_fe_diri = CellField(nnfunc_exact_fe_diri,Ω,ReferenceDomain())
uh_exact_fe_diri = ϕ_h*nncf_exact_fe_diri
energy_exact_fe_diri = sum(E_fine(uh_exact_fe_diri))
L2err_exact_fe_diri = L2error(uh_exact_fe_diri)
H1err_exact_fe_diri = H1error(uh_exact_fe_diri)

nn_DeepRitz = dsnn(θ_DeepRitz)
nnfunc_DeepRitz(x) = nn_DeepRitz(get_array(x))[1]
nncf_DeepRitz = CellField(nnfunc_DeepRitz,Ω,ReferenceDomain())
energy_DeepRitz = sum(E_fine(nncf_DeepRitz))
L2err_DeepRitz = L2error(nncf_DeepRitz)
H1err_DeepRitz = H1error(nncf_DeepRitz)

nn_DeepNitsche = dsnn(θ_DeepNitsche)
nnfunc_DeepNitsche(x) = nn_DeepNitsche(get_array(x))[1]
nncf_DeepNitsche = CellField(nnfunc_DeepNitsche,Ω,ReferenceDomain())
energy_DeepNitsche = sum(E_fine(nncf_DeepNitsche))
L2err_DeepNitsche = L2error(nncf_DeepNitsche)
H1err_DeepNitsche = H1error(nncf_DeepNitsche)

# CellWiseFEBasis + NN over the whole domain an be explored
# CellWiseNN and CellWiseNN + FEBasis
# can we have enriched MonteCarlo quadrature such that there is exact
# integration of polynomials but has the stability of MonteCarlo in approx
# of possibly non-smooth functions
# the non-rigid adaptivity is where NN shines, but it requires good quadrature
