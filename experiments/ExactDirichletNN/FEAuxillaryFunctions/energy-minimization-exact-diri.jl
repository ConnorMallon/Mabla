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

For testing to be uniform, for given quadrature points and neural network
to start with we would like to compare between various approaches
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
  T,
  M,
  O<:Triangulation,
  B<:BoundaryTriangulation,
  P<:Function,
  G<:Function,
  E<:Function,
  F<:Function,
  M_Ω,
  M_Γ,
  MF_Ω,
  MF_Γ}

  model::M
  Ω::O
  Γ::B
  ϕ::P # support function
  ḡ::G # lifting of dirichlet data
  u::E # Exact solution
  f::F # forcing term of Poisson problem
  dΩ_mc::M_Ω
  dΓ_mc::M_Γ
  dΩ_mc_fine::MF_Ω
  dΓ_mc_fine::MF_Γ
end

# we want to include MC quadrature here as we want to have the same set of
# monte carlo quadrature points for comparison
function SimpleTestFEAssistedNNAnalytical(
  domain::Tuple,
  num_cells_per_axis::Int, # same in all axis, later see effects of skewness
  ϕ::Function,
  ḡ::Function,
  u::Function,
  total_N_Ω_mc::Int,
  total_N_Γ_mc::Int,
  N_Ω_mc_fine::Int,
  N_Γ_mc_fine::Int;
  T = Float32)

  # we have to maintain the total number of quadrature points same
  # we assume Cartesian meshes on rectangular domains
  D = length(domain) ÷ 2
  total_num_cells = num_cells_per_axis^D
  num_Γ_partitions = 2*D*num_cells_per_axis^(D-1)
  N_Ω_mc = total_N_Ω_mc ÷ total_num_cells
  N_Γ_mc = total_N_Γ_mc ÷ num_Γ_partitions

  println("number of MC points per cell in Ω: ", N_Ω_mc)
  println("number of MC points per cell in Γ: ", N_Γ_mc)

  f(x) = -Δ(u,x,0)

  partition = ntuple(i->num_cells_per_axis,D)
  model = CartesianDiscreteModel(domain,partition)

  Ω = Triangulation(model)
  Γ = BoundaryTriangulation(model)
  # n̂ = get_normal_vector(Γ)

  quad_Ω_mc = Quadrature(montecarlo,N_Ω_mc,T=T)
  quad_Γ_mc = Quadrature(montecarlo,N_Γ_mc,T=T)
  dΩ_mc = Measure(Ω, quad_Ω_mc)
  dΓ_mc = Measure(Γ, quad_Γ_mc)

  quad_Ω_mc_fine = Quadrature(montecarlo,N_Ω_mc_fine,T=T)
  quad_Γ_mc_fine = Quadrature(montecarlo,N_Γ_mc_fine,T=T)
  dΩ_mc_fine = Measure(Ω, quad_Ω_mc_fine)
  dΓ_mc_fine = Measure(Ω, quad_Γ_mc_fine)

  M = typeof(model)
  O = typeof(Ω)
  B = typeof(Γ)
  P = typeof(ϕ)
  G = typeof(ḡ)
  E = typeof(u)
  F = typeof(f)
  M_Ω = typeof(dΩ_mc)
  M_Γ = typeof(dΓ_mc)
  MF_Ω = typeof(dΩ_mc_fine)
  MF_Γ = typeof(dΓ_mc_fine)

  SimpleTestFEAssistedNNAnalytical{
    T,M,O,B,P,G,E,F,M_Ω,M_Γ,MF_Ω,MF_Γ}(
      model,Ω,Γ,ϕ,ḡ,u,f,dΩ_mc,dΓ_mc,dΩ_mc_fine,dΓ_mc_fine)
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

# CellField won't accept this
# struct ScalarValuedNNFunction{F}
#   nn::F
# end
# (nnfunc::ScalarValuedNNFunction)(x) = t.nn(get_array(x))[1]

function ScalarValuedNNFunction(nn)
  nnfunc(x) = nn(get_array(x))[1]
  nnfunc
end

# This is for Dirichlet only BVP of Poisson problem
# neural network we choose is with tanh activation function
# Float32 only for the quadrature
# best to have a nn inputed to the test and all the once that repeat
# precomputed so that we don't repeat them during the tests
# nn = buildFluxNN(model,Fill(neurons_per_layer,num_hidden_layers),Fill(tanh,num_hidden_layers),1)

function (t::SimpleTestFEAssistedNNAnalytical{T})(input_nn) where T
  u_exact = t.u # better to write a getter
  f = t.f

  θ,dsnn = Flux.destructure(input_nn)
  nnfunc = ScalarValuedNNFunction(input_nn)

  θ_exact_diri = deepcopy(θ)

  ϕ_cf = CellField(t.ϕ,t.Ω,ReferenceDomain())
  ḡ_cf = CellField(t.ḡ,t.Ω,ReferenceDomain())

  a(u,v) = ∫(∇(u)⋅∇(v))*dΩ
  l(v) = ∫(f*v)*dΩ
  E(v) = 0.5*a(v,v) - l(v)

  a_mc(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc
  l_mc(v) = ∫(f*v)*t.dΩ_mc
  E_mc(v) = 0.5*a_mc(v,v) - l_mc(v)

  a_mc_fine(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc_fine
  l_mc_fine(v) = ∫(f*v)*t.dΩ_mc_fine
  E_mc_fine(v) = 0.5*a_mc_fine(v,v) - l_mc_fine(v)

  function energy_loss_exact_diri(θ)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,t.Ω,ReferenceDomain())
    nnansatz = nncf * ϕ_cf + ḡ_cf
    sum(E_mc(nnansatz))
  end

  function L2error(uh)
    err = uh - u_exact
    sum(∫(err*err)*t.dΩ_mc_fine)
  end

  function H1error(uh)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*t.dΩ_mc_fine)
  end

  ucf = CellField(u_exact,t.Ω,ReferenceDomain())
  energy_optimal = sum(E_mc_fine(ucf))
  println("optimal energy value = ", energy_optimal)

  println("running exact analytical dirichlet enforcement...")

  res_exact_diri, history_loss_exact_diri = optimize!(energy_loss_exact_diri, θ_exact_diri; num_epochs_ADAM=100, α_start_ADAM=0.2, max_epochs_LBFGS=100)

  # results of assisted exact dirichlet enforcement
  nn_exact_diri = dsnn(θ_exact_diri)
  nnfunc_exact_diri(x) = nn_exact_diri(get_array(x))[1]
  nncf_exact_diri = CellField(nnfunc_exact_diri,t.Ω,ReferenceDomain())
  uh_exact_diri = ϕ_cf*nncf_exact_diri + ḡ_cf
  rel_energy_exact_diri = sum(E_mc_fine(uh_exact_diri)) - energy_optimal
  L2err_exact_diri = L2error(uh_exact_diri)
  H1err_exact_diri = H1error(uh_exact_diri)
  results_exact_diri = ApproximationResults(uh_exact_diri, t.Ω, L2err_exact_diri, H1err_exact_diri, rel_energy_exact_diri, res_exact_diri, history_loss_exact_diri)

  results_exact_diri
end

function (t::SimpleTestFEAssistedNNAnalytical{T})(input_nn, fe_order::Int) where T
  u_exact = t.u # better to write a getter
  f = t.f

  θ,dsnn = Flux.destructure(input_nn)
  nnfunc = ScalarValuedNNFunction(input_nn)

  θ_exact_fe_diri = deepcopy(θ)

  reffe = ReferenceFE(lagrangian,Float64,fe_order)
  V = TestFESpace(t.model,reffe;conformity=:H1,dirichlet_tags="boundary")
  U = TrialFESpace(V,0.0)

  N = 4*fe_order
  dΩ = Measure(t.Ω,N,T=T)
  dΓ = Measure(t.Γ,N,T=T)

  ϕ_h = interpolate_everywhere(t.ϕ, U)
  ḡ_h = interpolate_everywhere(t.ḡ, U)

  a(u,v) = ∫(∇(u)⋅∇(v))*dΩ
  l(v) = ∫(f*v)*dΩ
  E(v) = 0.5*a(v,v) - l(v)

  a_mc(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc
  l_mc(v) = ∫(f*v)*t.dΩ_mc
  E_mc(v) = 0.5*a_mc(v,v) - l_mc(v)

  a_mc_fine(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc_fine
  l_mc_fine(v) = ∫(f*v)*t.dΩ_mc_fine
  E_mc_fine(v) = 0.5*a_mc_fine(v,v) - l_mc_fine(v)

  # this can be inside the SimpleTestFEAssistedNNAnalytical constructor
  ucf = CellField(u_exact,t.Ω,ReferenceDomain())
  energy_optimal = sum(E_mc_fine(ucf))
  println("optimal energy value = ", energy_optimal)

  function energy_loss_exact_fe_diri(θ)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,t.Ω,ReferenceDomain())
    nnansatz = nncf * ϕ_h + ḡ_h
    sum(E_mc(nnansatz))
  end

  function L2error(uh)
    err = uh - u_exact
    sum(∫(err*err)*t.dΩ_mc_fine)
  end

  function H1error(uh)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*t.dΩ_mc_fine)
  end

  println("running exact FE dirichlet enforcement...")

  res_exact_fe_diri, history_loss_exact_fe_diri = optimize!(energy_loss_exact_fe_diri, θ_exact_fe_diri; num_epochs_ADAM=100, α_start_ADAM=0.2, max_epochs_LBFGS=100)


  # results of fe assisted exact dirichlet enforcement
  nn_exact_fe_diri = dsnn(θ_exact_fe_diri)
  nnfunc_exact_fe_diri(x) = nn_exact_fe_diri(get_array(x))[1]
  nncf_exact_fe_diri = CellField(nnfunc_exact_fe_diri,t.Ω,ReferenceDomain())
  uh_exact_fe_diri = ϕ_h*nncf_exact_fe_diri + ḡ_h
  rel_energy_exact_fe_diri = sum(E_mc_fine(uh_exact_fe_diri)) - energy_optimal
  L2err_exact_fe_diri = L2error(uh_exact_fe_diri)
  H1err_exact_fe_diri = H1error(uh_exact_fe_diri)
  results_exact_fe_diri = ApproximationResults(uh_exact_fe_diri, t.Ω, L2err_exact_fe_diri, H1err_exact_fe_diri, rel_energy_exact_fe_diri, res_exact_fe_diri, history_loss_exact_fe_diri)

  # FE with MonteCarlo quadrature
  op = AffineFEOperator(a_mc,l_mc,U,V)
  uh_mc = solve(op)
  rel_energy_uh_mc = sum(E_mc_fine(uh_mc)) - energy_optimal
  uh_mc_L2error = L2error(uh_mc)
  uh_mc_H1error = H1error(uh_mc)
  results_fe_mc = ApproximationResults(uh_mc, t.Ω, uh_mc_L2error, uh_mc_H1error, rel_energy_uh_mc, nothing, zeros(typeof(uh_mc_L2error),0))

  # with Gauss quadrature
  op = AffineFEOperator(a,l,U,V)
  uh = solve(op)
  rel_energy_uh = sum(E_mc_fine(uh)) - energy_optimal
  uh_L2error = L2error(uh)
  uh_H1error = H1error(uh)
  results_fe = ApproximationResults(uh, t.Ω, uh_L2error, uh_H1error, rel_energy_uh, nothing, zeros(typeof(uh_L2error),0))

  results_exact_fe_diri, results_fe_mc, results_fe
end

function DeepRitz(nn,quadrature,opt_scheduler)
  # # results of DeepRitz
  # nn_DeepRitz = dsnn(θ_DeepRitz)
  # nnfunc_DeepRitz(x) = nn_DeepRitz(get_array(x))[1]
  # nncf_DeepRitz = CellField(nnfunc_DeepRitz,Ω,ReferenceDomain())
  # rel_energy_DeepRitz = sum(E_mc_fine(nncf_DeepRitz)) - energy_optimal
  # L2err_DeepRitz = L2error(nncf_DeepRitz)
  # H1err_DeepRitz = H1error(nncf_DeepRitz)
  # results_DeepRitz = ApproximationResults(nncf_DeepRitz, Ω, L2err_DeepRitz, H1err_DeepRitz, rel_energy_DeepRitz, res_DeepRitz, history_DeepRitz)

  # res_DeepNitsche, history_DeepNitsche = optimize!(energy_DeepNitsche, θ_DeepNitsche; num_epochs_ADAM=500, α_start_ADAM=0.2, max_epochs_LBFGS=3000)

  # E_DeepRitz(v) = E_mc(v) + β_DeepRitz*(∫((v - u_exact)*(v - u_exact))*dΓ_mc)

  # function energy_DeepRitz(θ)
  #   nn = dsnn(θ)
  #   nnfunc = ScalarValuedNNFunction(nn)
  #   nncf = CellField(nnfunc,Ω,ReferenceDomain())
  #   sum(E_DeepRitz(nncf))
  # end
end

function DeepNitsche(nn,quadrature,opt_scheduler)
  # # results of Deep Nitsche
  # nn_DeepNitsche = dsnn(θ_DeepNitsche)
  # nnfunc_DeepNitsche(x) = nn_DeepNitsche(get_array(x))[1]
  # nncf_DeepNitsche = CellField(nnfunc_DeepNitsche,Ω,ReferenceDomain())
  # rel_energy_DeepNitsche = sum(E_mc_fine(nncf_DeepNitsche)) - energy_optimal
  # L2err_DeepNitsche = L2error(nncf_DeepNitsche)
  # H1err_DeepNitsche = H1error(nncf_DeepNitsche)
  # results_DeepNitsche = ApproximationResults(nncf_DeepNitsche, Ω, L2err_DeepNitsche, H1err_DeepNitsche, rel_energy_DeepNitsche, res_DeepNitsche, history_DeepNitsche)

  # res_DeepRitz, history_DeepRitz = optimize!(energy_DeepRitz, θ_DeepRitz; num_epochs_ADAM=500, α_start_ADAM=0.2, max_epochs_LBFGS=3000)

  # E_DeepNitsche(v) = E_mc(v) + β_DeepNitsche*(∫((v - u_exact)*(v - u_exact))*dΓ_mc) - ∫((v-u_exact)*∇(v)⋅n̂)*dΓ_mc

  # function energy_DeepNitsche(θ)
  #   nn = dsnn(θ)
  #   nnfunc = ScalarValuedNNFunction(nn)
  #   nncf = CellField(nnfunc,Ω,ReferenceDomain())
  #   sum(E_DeepNitsche(nncf))
  # end
end


# for rectangular domain distance function is like a pyramid
# but it doesn't have to be a distance function to support the neural network

# symmetric support functions and non-symmetric target function
# to see if the neural network is struggling with the (non-) inductive bias
# and check if increasing the size of the neural network helps

# symmetric support functions and symmetric target function
ϕ_1(x) = x[1]*(1-x[1])*x[2]*(1-x[2])
ϕ_2(x) = sin(x[1]*(1-x[1]))*sin(x[2]*(1-x[2]))
u(x) = sin(π*x[1])*sin(π*x[2])
f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
g(x) = 0.0

domain = (0.,1.,0.,1.)
num_cells_per_axis = 4
total_N_Ω_mc = 64*64
total_N_Γ_mc = 32*32
N_Ω_mc_fine = 1000
N_Γ_mc_fine = 200

assisted_nn = SimpleTestFEAssistedNNAnalytical(domain,
                                               num_cells_per_axis,
                                               ϕ_2,
                                               g,
                                               u,
                                               total_N_Ω_mc,
                                               total_N_Γ_mc,
                                               N_Ω_mc_fine,
                                               N_Γ_mc_fine,
                                               T = Float32)

neurons_per_layer = 10
num_hidden_layers = 2
nn = buildFluxNN(assisted_nn.model,Fill(neurons_per_layer,num_hidden_layers),Fill(tanh,num_hidden_layers),1)

results_exact_1 = assisted_nn(nn)
results_1_order1 = assisted_nn(nn,1)
results_1_order2 = assisted_nn(nn,2)

# -2.467401217467604 optimal
# -2.421063 exact
# -2.401769 order = 1
# -2.421071 order = 2

# results_exact_1
# RelEnergyError = 0.04437006178127323
# L2error = 0.0008806152954856326
# H1error = 0.08926695768827593

# results_1_order_1
# RelEnergyError = 0.06719295919593371
# L2error = 0.0008117063371020501
# H1error = 0.13589289528047527
## just FE
# RelEnergyError = 0.03145152414793184
# L2error = 5.761179174049499e-5
# H1error = 0.06366642410117257

# results_1_order_2
# RelEnergyError = 0.04437164141198968
# L2error = 0.0008804391945413062
# H1error = 0.08927387587443178
## just FE
# RelEnergyError = 0.0019011447392509595
# L2error = 4.114138333654771e-5
# H1error = 0.035314048226503365


domain = (0.,1.,0.,1.)
num_cells_per_axis = 8
total_N_Ω_mc = 64*64
total_N_Γ_mc = 32*32
N_Ω_mc_fine = 1000
N_Γ_mc_fine = 200

assisted_nn = SimpleTestFEAssistedNNAnalytical(domain,
                                               num_cells_per_axis,
                                               ϕ_2,
                                               g,
                                               u,
                                               total_N_Ω_mc,
                                               total_N_Γ_mc,
                                               N_Ω_mc_fine,
                                               N_Γ_mc_fine,
                                               T = Float32)

results_exact_2 = assisted_nn(nn)
results_2_order1 = assisted_nn(nn,1)
results_2_order2 = assisted_nn(nn,2)

# -2.4674012174676054 optimal
# -2.428566 exact
# -2.395815 order = 1
# -2.428551 order = 2

# results_exact_2
# RelEnergyError = 0.04385783889149719
# L2error = 0.0008597534399854902
# H1error = 0.0890875770605009

# results_2_order_1
# RelEnergyError = 0.06761426020298122
# L2error = 0.0008115987763592946
# H1error = 0.13503589989534678
## just FE
# RelEnergyError = 0.03188432780565087
# L2error = 5.788509215725107e-5
# H1error = 0.06280779022681278

# results_2_order_2
# RelEnergyError = 0.043860808890928915
# L2error = 0.0008596351743822517
# H1error = 0.08908847022799435
## just FE
# RelEnergyError = 0.04047740016272838
# L2error = 8.733277927746711e-5
# H1error = 0.081275671694262

# possible causes higher quadratre requirement due to product
# higher nn architecture due compensate for ϕ, even the exact case
# reason for very sudden convergence with LBFGS, which is not even the
# the case for function approximation
# are some nodes or weights left out in the dark outside the domain?
# how can we make sure that they are inside the domain?

# better to separate quadrature from the exact support functions

# have to plot these in paraview and check
