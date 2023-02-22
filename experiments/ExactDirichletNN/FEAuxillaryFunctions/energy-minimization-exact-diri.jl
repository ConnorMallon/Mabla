#=
Here we experiment whether having a Finite Element support function
is good enough for exact dirichlet boundary condition enforcement

Actually there is no requirement of being a distance function, just that it
has to be positive and with a concave shape overall so that the slope is not
close to zero at the boundary and value is not close to zero else where

In this case, we just have a homogeneous Dirichlet data case

We can check how things change based on refinement of the grid
and the neural network depth and width, and the order FE which we
are projecting to.
=#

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

# for when an analytical solution is available
struct SimpleTestFEAssistedNNAnalytical{
  D<:Tuple, P<:Function, G<:Function, S<:Function}

  domain::D
  ϕ::P # support function
  ḡ::G # lifting of dirichlet data
  u::S # Exact solution
  N_mc_fine::Int
end

# good to have included the start neural network and end θ
struct ApproximationResults{
  F<:AbstractFloat, U<:CellField, T<:Triangulation, R}

  uh::U
  Ω::T
  L2error::F
  H1error::F
  RelEnergyError::F
  OptResult::R
  OptHistory::Vector{F}
end

# This is for Dirichlet only BVP of Poisson problem
# neural network we choose is with tanh activation function
# Float32 only for the quadrature
# best to have a nn inputed to the test and all the once that repeat
# precomputed so that we don't repeat them during the tests
function (t::SimpleTestFEAssistedNNAnalytical)(
  num_cells_per_axis, fe_order, total_N_Ω_mc, total_N_Γ_mc, neurons_per_layer, num_hidden_layers; fptype = Float32)

  # we have to maintain the total number of quadrature points same
  # we assume Cartesian meshes on rectangular domains
  D = length(t.domain) ÷ 2
  total_num_cells = num_cells_per_axis^D
  num_Γ_partitions = 2*D*num_cells_per_axis^(D-1)
  N_Ω_mc = total_N_Ω_mc ÷ total_num_cells
  N_Γ_mc = total_N_Γ_mc ÷ num_Γ_partitions

  println("number of MC points per cell in Ω: ", N_Ω_mc)
  println("number of MC points per cell in Γ: ", N_Γ_mc)

  u_exact = t.u # the exact solution
  f(x) = -Δ(u_exact,x,0)

  partition = ntuple(i->num_cells_per_axis,D)
  model = CartesianDiscreteModel(t.domain,partition)

  nn = buildFluxNN(model,Fill(neurons_per_layer,num_hidden_layers),Fill(tanh,num_hidden_layers),1)
  θ,dsnn = Flux.destructure(nn)
  nnfunc(x) = nn(get_array(x))[1]

  θ_exact_diri = deepcopy(θ)
  θ_exact_fe_diri = deepcopy(θ)
  θ_DeepRitz = deepcopy(θ)
  θ_DeepNitsche = deepcopy(θ)

  reffe = ReferenceFE(lagrangian,Float64,fe_order)
  V = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
  U = TrialFESpace(V,0.0)
  Ω = Triangulation(model)
  Γ = BoundaryTriangulation(model)
  n̂ = get_normal_vector(Γ)

  N = 4*fe_order
  dΩ = Measure(Ω,N,T=fptype)
  dΓ = Measure(Γ,N,T=fptype)

  quad_Ω_mc = Quadrature(montecarlo,N_Ω_mc,T=fptype)
  quad_Γ_mc = Quadrature(montecarlo,N_Γ_mc,T=fptype)
  dΩ_mc = Measure(Ω, quad_Ω_mc)
  dΓ_mc = Measure(Γ, quad_Γ_mc)

  quad_Ω_mc_fine = Quadrature(montecarlo,t.N_mc_fine,T=fptype)
  dΩ_mc_fine = Measure(Ω, quad_Ω_mc_fine)

  ϕ_h = interpolate_everywhere(t.ϕ, U)
  ϕ_cf = CellField(t.ϕ,Ω,ReferenceDomain())

  ḡ_h = interpolate_everywhere(t.ḡ, U)
  ḡ_cf = CellField(t.ḡ,Ω,ReferenceDomain())

  a(u,v) = ∫(∇(u)⋅∇(v))*dΩ
  l(v) = ∫(f*v)*dΩ
  E(v) = 0.5*a(v,v) - l(v)

  a_mc(u,v) = ∫(∇(u)⋅∇(v))*dΩ_mc
  l_mc(v) = ∫(f*v)*dΩ_mc
  E_mc(v) = 0.5*a_mc(v,v) - l_mc(v)

  a_mc_fine(u,v) = ∫(∇(u)⋅∇(v))*dΩ_mc_fine
  l_mc_fine(v) = ∫(f*v)*dΩ_mc_fine
  E_mc_fine(v) = 0.5*a_mc_fine(v,v) - l_mc_fine(v)

  β_DeepRitz = 1000
  β_DeepNitsche = 1000

  E_DeepRitz(v) = E_mc(v) + β_DeepRitz*(∫((v - u_exact)*(v - u_exact))*dΓ_mc)
  E_DeepNitsche(v) = E_mc(v) + β_DeepNitsche*(∫((v - u_exact)*(v - u_exact))*dΓ_mc) -
                    ∫((v-u_exact)*∇(v)⋅n̂)*dΓ_mc

  function energy_loss_exact_diri(θ)
    nn = dsnn(θ)
    nnfunc(x) = nn(get_array(x))[1]
    nncf = CellField(nnfunc,Ω,ReferenceDomain())
    nnansatz = nncf * ϕ_cf + ḡ_cf
    sum(E_mc(nnansatz))
  end

  function energy_loss_exact_fe_diri(θ)
    nn = dsnn(θ)
    nnfunc(x) = nn(get_array(x))[1]
    nncf = CellField(nnfunc,Ω,ReferenceDomain())
    nnansatz = nncf * ϕ_h # + ḡ_h
    sum(E_mc(nnansatz))
  end

  function energy_DeepRitz(θ)
    nn = dsnn(θ)
    nnfunc(x) = nn(get_array(x))[1]
    nncf = CellField(nnfunc,Ω,ReferenceDomain())
    sum(E_DeepRitz(nncf))
  end

  function energy_DeepNitsche(θ)
    nn = dsnn(θ)
    nnfunc(x) = nn(get_array(x))[1]
    nncf = CellField(nnfunc,Ω,ReferenceDomain())
    sum(E_DeepNitsche(nncf))
  end

  function L2error(uh)
    err = uh - u_exact
    sum(∫(err*err)*dΩ_mc_fine)
  end

  function H1error(uh)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*dΩ_mc_fine)
  end

  ucf = CellField(u_exact,Ω,ReferenceDomain())
  energy_optimal = sum(E_mc_fine(ucf))
  println("optimal energy value = ", energy_optimal)

  println("running exact analytical dirichlet enforcement...")

  res_exact_diri, history_loss_exact_diri = optimize!(energy_loss_exact_diri, θ_exact_diri; num_epochs_ADAM=100, α_start_ADAM=0.2, max_epochs_LBFGS=100)

  println("running exact FE dirichlet enforcement...")

  res_exact_fe_diri, history_loss_exact_fe_diri = optimize!(energy_loss_exact_fe_diri, θ_exact_fe_diri; num_epochs_ADAM=100, α_start_ADAM=0.2, max_epochs_LBFGS=100)

  # println("running Deep Ritz...")

  # res_DeepRitz, history_DeepRitz = optimize!(energy_DeepRitz, θ_DeepRitz; num_epochs_ADAM=500, α_start_ADAM=0.2, max_epochs_LBFGS=3000)

  # println("running Deep Nitsche...")

  # res_DeepNitsche, history_DeepNitsche = optimize!(energy_DeepNitsche, θ_DeepNitsche; num_epochs_ADAM=500, α_start_ADAM=0.2, max_epochs_LBFGS=3000)

  # results of assisted exact dirichlet enforcement
  nn_exact_diri = dsnn(θ_exact_diri)
  nnfunc_exact_diri(x) = nn_exact_diri(get_array(x))[1]
  nncf_exact_diri = CellField(nnfunc_exact_diri,Ω,ReferenceDomain())
  uh_exact_diri = ϕ_cf*nncf_exact_diri + ḡ_cf
  rel_energy_exact_diri = sum(E_mc_fine(uh_exact_diri)) - energy_optimal
  L2err_exact_diri = L2error(uh_exact_diri)
  H1err_exact_diri = H1error(uh_exact_diri)
  results_exact_diri = ApproximationResults(uh_exact_diri, Ω, L2err_exact_diri, H1err_exact_diri, rel_energy_exact_diri, res_exact_diri, history_loss_exact_diri)

  # results of fe assisted exact dirichlet enforcement
  nn_exact_fe_diri = dsnn(θ_exact_fe_diri)
  nnfunc_exact_fe_diri(x) = nn_exact_fe_diri(get_array(x))[1]
  nncf_exact_fe_diri = CellField(nnfunc_exact_fe_diri,Ω,ReferenceDomain())
  uh_exact_fe_diri = ϕ_h*nncf_exact_fe_diri + ḡ_h
  rel_energy_exact_fe_diri = sum(E_mc_fine(uh_exact_fe_diri)) - energy_optimal
  L2err_exact_fe_diri = L2error(uh_exact_fe_diri)
  H1err_exact_fe_diri = H1error(uh_exact_fe_diri)
  results_exact_fe_diri = ApproximationResults(uh_exact_fe_diri, Ω, L2err_exact_fe_diri, H1err_exact_fe_diri, rel_energy_exact_fe_diri, res_exact_fe_diri, history_loss_exact_fe_diri)

  # # results of DeepRitz
  # nn_DeepRitz = dsnn(θ_DeepRitz)
  # nnfunc_DeepRitz(x) = nn_DeepRitz(get_array(x))[1]
  # nncf_DeepRitz = CellField(nnfunc_DeepRitz,Ω,ReferenceDomain())
  # rel_energy_DeepRitz = sum(E_mc_fine(nncf_DeepRitz)) - energy_optimal
  # L2err_DeepRitz = L2error(nncf_DeepRitz)
  # H1err_DeepRitz = H1error(nncf_DeepRitz)
  # results_DeepRitz = ApproximationResults(nncf_DeepRitz, Ω, L2err_DeepRitz, H1err_DeepRitz, rel_energy_DeepRitz, res_DeepRitz, history_DeepRitz)

  # # results of Deep Nitsche
  # nn_DeepNitsche = dsnn(θ_DeepNitsche)
  # nnfunc_DeepNitsche(x) = nn_DeepNitsche(get_array(x))[1]
  # nncf_DeepNitsche = CellField(nnfunc_DeepNitsche,Ω,ReferenceDomain())
  # rel_energy_DeepNitsche = sum(E_mc_fine(nncf_DeepNitsche)) - energy_optimal
  # L2err_DeepNitsche = L2error(nncf_DeepNitsche)
  # H1err_DeepNitsche = H1error(nncf_DeepNitsche)
  # results_DeepNitsche = ApproximationResults(nncf_DeepNitsche, Ω, L2err_DeepNitsche, H1err_DeepNitsche, rel_energy_DeepNitsche, res_DeepNitsche, history_DeepNitsche)

  # FE with MonteCarlo quadrature
  op = AffineFEOperator(a_mc,l_mc,U,V)
  uh_mc = solve(op)
  rel_energy_uh_mc = sum(E_mc_fine(uh_mc)) - energy_optimal
  uh_mc_L2error = L2error(uh_mc)
  uh_mc_H1error = H1error(uh_mc)
  results_fe_mc = ApproximationResults(uh_mc, Ω, uh_mc_L2error, uh_mc_H1error, rel_energy_uh_mc, nothing, zeros(typeof(uh_mc_L2error),0))

  # with Gauss quadrature
  op = AffineFEOperator(a,l,U,V)
  uh = solve(op)
  rel_energy_uh = sum(E_mc_fine(uh)) - energy_optimal
  uh_L2error = L2error(uh)
  uh_H1error = H1error(uh)
  results_fe = ApproximationResults(uh, Ω, uh_L2error, uh_H1error, rel_energy_uh, nothing, zeros(typeof(uh_L2error),0))

  results_exact_diri, results_exact_fe_diri, results_fe_mc, results_fe
  #results_DeepRitz, results_DeepNitsche

end

domain = (0.,1.,0.,1.)

# for rectangular domain distance function is like a pyramid
# but it doesn't have to be a distance function to support the neural network

# symmetric support functions and symmetric target function
ϕ_1(x) = x[1]*(1-x[1])*x[2]*(1-x[2])
ϕ_2(x) = sin(x[1]*(1-x[1]))*sin(x[2]*(1-x[2]))
u(x) = sin(π*x[1])*sin(π*x[2])
f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
g(x) = 0.0

# symmetric support functions and non-symmetric target function
# to see if the neural network is struggling with the (non-) inductive bias
# and check if increasing the size of the neural network helps

N_mc_fine = 1000
assisted_nn = SimpleTestFEAssistedNNAnalytical(domain, ϕ_1, g, u, N_mc_fine)

results = assisted_nn(4, 1, 16*16, 16*16, 5, 2; fptype = Float32)
