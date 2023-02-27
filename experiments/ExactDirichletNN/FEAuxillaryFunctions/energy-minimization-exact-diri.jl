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

We can also test the function approximation case and play around with the
initialization of the neural network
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

function normdiff(x::Vector{T},y::Vector{T}) where T <: AbstractFloat
  @assert length(x) == length(y)
  tmp = zero(T)
  for i in eachindex(x)
    @inbounds tmp += (x[i] - y[i])^2
  end
  sqrt(tmp)
end

# included L2errCalc and H1errCalc as function arguments
# ofcourse this is only applicable if we have an exact solution
# along with energy_fine, which acts as a validation sample
# port later to the Optimization.jl, if it offers anything more
function optimize!(
  energy::Function,
  θ::Vector{T};
  num_epochs_ADAM = 0,
  α_start_ADAM = 0.2,
  max_epochs_LBFGS = 1000,
  energy_fine::Function,
  L2error::Function,
  H1error::Function) where T

  opt = ParameterSchedulers.Scheduler(Step(λ = α_start_ADAM, γ = 0.2, step_sizes = [100,150,250,250]), Flux.ADAM())

  grad_result = DiffResults.GradientResult(θ)
  j_tape = ReverseDiff.GradientTape(energy, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)

  history_energy = zeros(Float64, num_epochs_ADAM)
  history_L2error = zeros(Float64, num_epochs_ADAM)
  history_H1error = zeros(Float64, num_epochs_ADAM)
  history_energy_fine = zeros(Float64, num_epochs_ADAM)

  θ_prev = deepcopy(θ)
  ϵ = eltype(θ)(1.0e-6)

  # ADAM iterations

  for i in 1:num_epochs_ADAM
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    grad = DiffResults.gradient(grad_result)
    history_energy[i] = DiffResults.value(grad_result)
    history_energy_fine[i] = energy_fine(θ)
    history_L2error[i] = L2error(θ)
    history_H1error[i] = H1error(θ)
    println("loss at epoch (", i-1, "): ", history_energy[i])
    θ_prev .= θ
    Flux.Optimise.update!(opt, θ, grad)
    if normdiff(θ,θ_prev) < ϵ
      if i != num_epochs_ADAM
          num_epochs_ADAM = i
          resize!(history_energy,i)
          resize!(history_L2error,i)
          resize!(history_H1error,i)
          resize!(history_energy_fine,i)
      end
      println("ADAM stuck, jumping to LBFGS, if scheduled!")
      break
    end
  end

  if max_epochs_LBFGS == 0
    push!(history_energy, energy(θ))
    push!(history_energy_fine, energy_fine(θ))
    push!(history_L2error, L2error(θ))
    push!(history_H1error, H1error(θ))
    println("loss at epoch (", num_epochs_ADAM, "): ", history_energy[num_epochs_ADAM+1])
    return θ, history_energy
  end

  # LBFGS iterations with energy, L2 and H1 errors over fine MC

  sizehint!(history_energy_fine, num_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_L2error, num_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_H1error, num_epochs_ADAM + max_epochs_LBFGS + 1)

  function g!(G, θ)
    ReverseDiff.gradient!(G, compiled_j_tape, θ)
    # G .= DiffResults.gradient(grad_result)
  end

  function cb(tr) -> begin
    push!(xs, tr[end].metadata["x"])
    false
  end

  res = Optim.optimize(energy, g!, θ, LBFGS(), Optim.Options(callback = cb,iterations=max_epochs_LBFGS, show_trace=true, store_trace=true, extended_trace=true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  history_loss = [history_energy..., [iteration.value for iteration in Optim.trace(res)]...]
  return res, history_loss
end

# for when an analytical solution is available, based on the domain
# this should be actually associated with Ω and Γ_D
struct ExactDiriAnalyticalAuxFuncs{P<:Function,G<:Function}
  ϕ::P # support function
  ḡ::G # lifting of dirichlet data
end

function QuadratureComplex(
  domain::Tuple,
  num_cells_per_axis::Int, # same in all axis, later see effects of skewness
  N_Ω_mc::Int,
  N_Γ_mc::Int,
  N_Ω_mc_fine::Int, # validation set, a little finer
  N_Γ_mc_fine::Int,
  N_Ω_mc_test::Int, # test set, very fine
  N_Γ_mc_test::Int;
  T = Float32)

  partition = ntuple(i->num_cells_per_axis,D)
  model = CartesianDiscreteModel(domain,partition)

  Ω = Triangulation(model)
  Γ = BoundaryTriangulation(model)
  n̂ = get_normal_vector(Γ)

  quad_Ω_mc = Quadrature(montecarlo,N_Ω_mc,T=T)
  quad_Γ_mc = Quadrature(montecarlo,N_Γ_mc,T=T)
  dΩ_mc = Measure(Ω, quad_Ω_mc)
  dΓ_mc = Measure(Γ, quad_Γ_mc)

  quad_Ω_mc_fine = Quadrature(montecarlo,N_Ω_mc_fine,T=T)
  quad_Γ_mc_fine = Quadrature(montecarlo,N_Γ_mc_fine,T=T)
  dΩ_mc_fine = Measure(Ω, quad_Ω_mc_fine)
  dΓ_mc_fine = Measure(Ω, quad_Γ_mc_fine)

  quad_Ω_mc_test = Quadrature(montecarlo,N_Ω_mc_test,T=T)
  quad_Γ_mc_test = Quadrature(montecarlo,N_Γ_mc_test,T=T)
  dΩ_mc_test = Measure(Ω, quad_Ω_mc_test)
  dΓ_mc_test = Measure(Ω, quad_Γ_mc_test)

  M = typeof(model)
  O = typeof(Ω)
  B = typeof(Γ)
  M_Ω = typeof(dΩ_mc)
  M_Γ = typeof(dΓ_mc)
  MF_Ω = typeof(dΩ_mc_fine)
  MF_Γ = typeof(dΓ_mc_fine)
  MT_Ω = typeof(dΩ_mc_test)
  MT_Γ = typeof(dΓ_mc_test)
  N = typeof(n̂)

  ExactDiriAuxFuncs{
    T,M,O,B,M_Ω,M_Γ,MF_Ω,MF_Γ,N}(model,Ω,Γ,dΩ_mc,dΓ_mc,dΩ_mc_fine,dΓ_mc_fine,n̂)
end

# good to have the L2 and H1 error history as well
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

function (t::ExactDiriAuxFuncs{T})(input_nn) where T
  u_exact = t.u # better to write a getter
  f = t.f

  θ,dsnn = Flux.destructure(input_nn)
  nnfunc = ScalarValuedNNFunction(input_nn)

  θ_exact_diri = deepcopy(θ)

  ϕ_cf = CellField(t.ϕ,t.Ω,ReferenceDomain())
  ḡ_cf = CellField(t.ḡ,t.Ω,ReferenceDomain())

  function assisted_nn(θ)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,t.Ω,ReferenceDomain())
    nncf * ϕ_cf + ḡ_cf
  end

  a_mc(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc
  l_mc(v) = ∫(f*v)*t.dΩ_mc
  E_mc(v) = sum(0.5*a_mc(v,v) - l_mc(v))

  a_mc_fine(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc_fine
  l_mc_fine(v) = ∫(f*v)*t.dΩ_mc_fine
  E_mc_fine(v) = sum(0.5*a_mc_fine(v,v) - l_mc_fine(v))

  a_mc_test(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc_test
  l_mc_test(v) = ∫(f*v)*t.dΩ_mc_test
  E_mc_test(v) = sum(0.5*a_mc_test(v,v) - l_mc_test(v))

  function energy_exact_diri(θ)
    nnansatz = assisted_nn(θ)
    E_mc(nnansatz)
  end

  function energy_fine_exact_diri(θ)
    nnansatz = assisted_nn(θ)
    E_mc_fine(nnansatz)
  end

  function energy_test_exact_diri(θ)
    nnansatz = assisted_nn(θ)
    E_mc_test(nnansatz)
  end

  function L2error(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*t.dΩ_mc_fine)
  end

  function L2error(θ::Vector)
    nnansatz = assisted_nn(θ)
    L2error(nnansatz)
  end

  function H1error(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*t.dΩ_mc_fine)
  end

  function H1error(θ::Vector)
    nnansatz = assisted_nn(θ)
    H1error(nnansatz)
  end

  function validation_errors(θ)
    nnansatz = assisted_nn(θ)
    energy_fine_exact_diri(nnansatz), L2error(nnansatz), H1error(nnansatz)
  end

  function L2error_test(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*t.dΩ_mc_test)
  end

  function L2error_test(θ::Vector)
    nnansatz = assisted_nn(θ)
    L2error_test(nnansatz)
  end

  function H1error_test(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*t.dΩ_mc_test)
  end

  function H1error_test(θ::Vector)
    nnansatz = assisted_nn(θ)
    H1error_test(nnansatz)
  end

  function test_errors(θ)
    nnansatz = assisted_nn(θ)
    energy_test_exact_diri(nnansatz), L2error_test(nnansatz), H1error_test(nnansatz)
  end

  ucf = CellField(u_exact,t.Ω,ReferenceDomain())
  energy_optimal = E_mc_fine(ucf)
  println("optimal energy value = ", energy_optimal)

  println("running exact analytical dirichlet enforcement...")

  res_exact_diri, history_loss_exact_diri = optimize!(energy_exact_diri, θ_exact_diri; num_epochs_ADAM=100, α_start_ADAM=0.2, max_epochs_LBFGS=100)

  # results of assisted exact dirichlet enforcement
  uh_exact_diri = assisted_nn(θ_exact_diri)
  rel_energy_exact_diri = E_mc_fine(uh_exact_diri) - energy_optimal
  L2err_exact_diri = L2error(uh_exact_diri)
  H1err_exact_diri = H1error(uh_exact_diri)
  results_exact_diri = ApproximationResults(uh_exact_diri, t.Ω, L2err_exact_diri, H1err_exact_diri, rel_energy_exact_diri, res_exact_diri, history_loss_exact_diri)

  results_exact_diri
end

function (t::ExactDiriAuxFuncs{T})(input_nn, fe_order::Int) where T
  u_exact = t.u # better to write a getter
  f = t.f

  θ,dsnn = Flux.destructure(input_nn)
  nnfunc = ScalarValuedNNFunction(input_nn)

  θ_exact_fe_diri = deepcopy(θ)

  reffe = ReferenceFE(lagrangian,Float64,fe_order)
  V = TestFESpace(t.model,reffe;conformity=:H1,dirichlet_tags="boundary")
  U = TrialFESpace(V,0.0)

  ϕ_h = interpolate_everywhere(t.ϕ, U)
  ḡ_h = interpolate_everywhere(t.ḡ, U)

  function assisted_nn(θ)
    nn = dsnn(θ)
    nnfunc = ScalarValuedNNFunction(nn)
    nncf = CellField(nnfunc,t.Ω,ReferenceDomain())
    nncf * ϕ_h + ḡ_h
  end

  a_mc(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc
  l_mc(v) = ∫(f*v)*t.dΩ_mc
  E_mc(v) = sum(0.5*a_mc(v,v) - l_mc(v))

  a_mc_fine(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc_fine
  l_mc_fine(v) = ∫(f*v)*t.dΩ_mc_fine
  E_mc_fine(v) = sum(0.5*a_mc_fine(v,v) - l_mc_fine(v))

  a_mc_test(u,v) = ∫(∇(u)⋅∇(v))*t.dΩ_mc_test
  l_mc_test(v) = ∫(f*v)*t.dΩ_mc_test
  E_mc_test(v) = sum(0.5*a_mc_test(v,v) - l_mc_test(v))

  # this can be inside the SimpleTestFEAssistedNNAnalytical constructor
  ucf = CellField(u_exact,t.Ω,ReferenceDomain())
  energy_optimal = E_mc_fine(ucf)
  println("optimal energy value = ", energy_optimal)

  function energy_exact_diri(θ)
    nnansatz = assisted_nn(θ)
    E_mc(nnansatz)
  end

  function energy_fine_exact_diri(θ)
    nnansatz = assisted_nn(θ)
    E_mc_fine(nnansatz)
  end

  function energy_test_exact_diri(θ)
    nnansatz = assisted_nn(θ)
    E_mc_test(nnansatz)
  end

  function L2error(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*t.dΩ_mc_fine)
  end

  function L2error(θ::Vector)
    nnansatz = assisted_nn(θ)
    L2error(nnansatz)
  end

  function H1error(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*t.dΩ_mc_fine)
  end

  function H1error(θ::Vector)
    nnansatz = assisted_nn(θ)
    H1error(nnansatz)
  end

  function validation_errors(θ)
    nnansatz = assisted_nn(θ)
    energy_fine_exact_diri(nnansatz), L2error(nnansatz), H1error(nnansatz)
  end

  function L2error_test(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*t.dΩ_mc_test)
  end

  function L2error_test(θ::Vector)
    nnansatz = assisted_nn(θ)
    L2error_test(nnansatz)
  end

  function H1error_test(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*t.dΩ_mc_test)
  end

  function H1error_test(θ::Vector)
    nnansatz = assisted_nn(θ)
    H1error_test(nnansatz)
  end

  function test_errors(θ)
    nnansatz = assisted_nn(θ)
    energy_test_exact_diri(nnansatz), L2error_test(nnansatz), H1error_test(nnansatz)
  end

  println("running exact FE dirichlet enforcement...")

  res_exact_fe_diri, history_loss_exact_fe_diri = optimize!(energy_exact_fe_diri, θ_exact_fe_diri; num_epochs_ADAM=100, α_start_ADAM=0.2, max_epochs_LBFGS=100)


  # results of fe assisted exact dirichlet enforcement
  nn_exact_fe_diri = dsnn(θ_exact_fe_diri)
  nnfunc_exact_fe_diri(x) = nn_exact_fe_diri(get_array(x))[1]
  nncf_exact_fe_diri = CellField(nnfunc_exact_fe_diri,t.Ω,ReferenceDomain())
  uh_exact_fe_diri = ϕ_h*nncf_exact_fe_diri + ḡ_h
  rel_energy_exact_fe_diri = sum(E_mc_fine(uh_exact_fe_diri)) - energy_optimal
  L2err_exact_fe_diri = L2error(uh_exact_fe_diri)
  H1err_exact_fe_diri = H1error(uh_exact_fe_diri)
  results_exact_fe_diri = ApproximationResults(uh_exact_fe_diri, t.Ω, L2err_exact_fe_diri, H1err_exact_fe_diri, rel_energy_exact_fe_diri, res_exact_fe_diri, history_loss_exact_fe_diri)


  results_exact_fe_diri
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

assisted_nn

neurons_per_layer = 10
num_hidden_layers = 2
nn = buildFluxNN(assisted_nn.model,Fill(neurons_per_layer,num_hidden_layers),Fill(tanh,num_hidden_layers),1)

results_exact_1 = assisted_nn(nn)
results_1_order1 = assisted_nn(nn,1)
results_1_order2 = assisted_nn(nn,2)

domain = (0.,1.,0.,1.)
num_cells_per_axis = 8
total_N_Ω_mc = 64*64
total_N_Γ_mc = 32*32
N_Ω_mc_fine = 1000
N_Γ_mc_fine = 200

assisted_nn

results_exact_2 = assisted_nn(nn)
results_2_order1 = assisted_nn(nn,1)
results_2_order2 = assisted_nn(nn,2)


# possible causes higher quadratre requirement due to product
# higher nn architecture due compensate for ϕ, even the exact case
# reason for very sudden convergence with LBFGS, which is not even the
# the case for function approximation
# are some nodes or weights left out in the dark outside the domain?
# how can we make sure that they are inside the domain?

# better to separate quadrature from the exact support functions

# have to plot these in paraview and check
