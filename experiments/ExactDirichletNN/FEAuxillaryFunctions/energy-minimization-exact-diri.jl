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


function optimize!(
  energy::Function, # energy loss
  validation_errors::Function,
  θ::Vector{T};
  num_epochs_ADAM = 0,
  α_start_ADAM = 0.2,
  max_epochs_LBFGS = 1000) where T

  opt = ParameterSchedulers.Scheduler(Step(λ = α_start_ADAM, γ = 0.2, step_sizes = [50,50,100,100]), Flux.ADAM())

  grad_result = DiffResults.GradientResult(θ)
  j_tape = ReverseDiff.GradientTape(energy, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)

  history_energy = zeros(Float64, num_epochs_ADAM)
  history_energy_validation = zeros(Float64, num_epochs_ADAM)
  history_L2error = zeros(Float64, num_epochs_ADAM)
  history_H1error = zeros(Float64, num_epochs_ADAM)

  θ_prev = deepcopy(θ)
  ϵ = eltype(θ)(1.0e-6)

  # ADAM iterations

  println("starting ADAM iterations...")

  for i in 1:num_epochs_ADAM
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    grad = DiffResults.gradient(grad_result)
    history_energy[i] = DiffResults.value(grad_result)
    energy_validation, L2err, H1err = validation_errors(θ)
    history_energy_validation[i] = energy_validation
    history_L2error[i] = L2err
    history_H1error[i] = H1err
    println("loss at epoch (", i-1, "): ", history_energy[i])
    θ_prev .= θ
    Flux.Optimise.update!(opt, θ, grad)
    if normdiff(θ,θ_prev) < ϵ
      if i != num_epochs_ADAM
          num_epochs_ADAM = i
          resize!(history_energy,i)
          resize!(history_energy_validation,i)
          resize!(history_L2error,i)
          resize!(history_H1error,i)
      end
      println("ADAM stuck, jumping to LBFGS, if scheduled!")
      break
    end
  end

  sizehint!(history_energy_validation, num_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_L2error, num_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_H1error, num_epochs_ADAM + max_epochs_LBFGS + 1)

  if max_epochs_LBFGS == 0
    push!(history_energy, energy(θ))
    energy_validation, L2err, H1err = validation_errors(θ)
    push!(history_energy_validation, energy_validation)
    push!(history_L2error, L2err)
    push!(history_H1error, H1err)
    println("loss at epoch (", num_epochs_ADAM, "): ", history_energy[num_epochs_ADAM+1])
    return θ, history_energy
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
    push!(history_energy_validation, energy_validation)
    push!(history_L2error, L2err)
    push!(history_H1error, H1err)
    false # for now we don't stop the optimization process based onto
    # the validation errors
  end

  res = Optim.optimize(energy, g!, θ, LBFGS(), Optim.Options(callback = cb,iterations=max_epochs_LBFGS, show_trace=true, store_trace=true, extended_trace=true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  history_loss = [history_energy..., [iteration.value for iteration in Optim.trace(res)]...]

  return history_loss, history_energy_validation, history_L2error, history_H1error
end

struct DirichletAssistedNN{
  D<:Optimisers.Restructure,
  P<:CellField,
  G<:CellField}

  dsnn::D
  ϕ::P # these can be even _h, chose a CellField for generality
  ḡ::G
  Ω::Gridap.BodyFittedTriangulation
end
# the to-be constructor should be based on our Exact imposition strategy

# this function is an artifact combining usage of analytical auxillary
# functions and their nodal projection onto requested FESpace
function DirichletAssistedNN(
  dsnn::Optimisers.Restructure,
  Φ::AnalyticalExactDiriAuxFuncs,
  domain::ComputationalDomain,
  num_fe_cells_per_axis::Int,
  Φ_approx_fe_order::Int)

  model_Φ = domain(num_fe_cells_per_axis)
  Ω = Triangulation(model_Φ)
  if Φ_approx_fe_order == -1
    ϕ_cf = CellField(Φ.ϕ,Ω)
    ḡ_cf = CellField(Φ.ḡ,Ω)
    return DirichletAssistedNN(dsnn,ϕ_cf,ḡ_cf,Ω)
  else
    reffe = ReferenceFE(lagrangian,Float64,Φ_approx_fe_order)
    V = TestFESpace(model_Φ,reffe;conformity=:H1,dirichlet_tags="boundary")
    U = TrialFESpace(V,0.0)
    # better to use just interpolate as Ω might not be conformal with the
    # original boundary of the domain being considered
    ϕ_h = interpolate_everywhere(Φ.ϕ, U)
    ḡ_h = interpolate_everywhere(Φ.ḡ, U)
    return DirichletAssistedNN(dsnn,ϕ_h,ḡ_h,Ω)
  end
end

function (ednn::DirichletAssistedNN)(θ)
  nn = ednn.dsnn(θ)
  nnfunc = ScalarValuedNNFunction(nn)
  # nncf = CellField(nnfunc,ednn.Ω)
  # nncf * ednn.ϕ_cf + ednn.ḡ_cf
  assisted_nn(x) = nnfunc(x) * ednn.ϕ(x) + ednn.ḡ(x)
  assisted_nn_cf = CellField(assisted_nn,ednn.Ω)
  assisted_nn_cf
end

function LossComplexManufacturedSolEnergyMin(
  ednn::DirichletAssistedNN,
  u_exact::Function,
  quad::QuadratureComplex)

  f(x) = -Δ(u_exact,x,0)
  a(u,v,dΩ) = ∫(∇(u)⋅∇(v))*dΩ
  l(v,dΩ) = ∫(f*v)*dΩ
  E(v,dΩ) = sum(0.5*a(v,v,dΩ) - l(v,dΩ))

  E_mc(v) = E(v,quad.dΩ_mc)
  E_mc_fine(v) = E(v,quad.dΩ_mc_test)
  E_mc_test(v) = E(v,quad.dΩ_mc_test)

  ucf = CellField(u_exact,quad.Ω)
  energy_optimal = E_mc_test(ucf)
  println("optimal energy value = ", energy_optimal)

  function energy_exact_diri(θ)
    nnansatz = ednn(θ)
    E_mc(nnansatz)
  end

  function energy_fine_exact_diri(θ)
    nnansatz = ednn(θ)
    E_mc_fine(nnansatz)
  end

  function energy_test_exact_diri(θ)
    nnansatz = ednn(θ)
    E_mc_test(nnansatz)
  end

  function L2error(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*t.dΩ_mc_fine)
  end

  function L2error(θ::Vector)
    nnansatz = ednn(θ)
    L2error(nnansatz)
  end

  function H1error(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*t.dΩ_mc_fine)
  end

  function H1error(θ::Vector)
    nnansatz = ednn(θ)
    H1error(nnansatz)
  end

  function validation_losses(θ::Vector)
    nnansatz = ednn(θ)
    E_mc_fine(nnansatz), L2error(nnansatz), H1error(nnansatz)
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

  function test_losses(θ)
    nnansatz = assisted_nn(θ)
    E_mc_test(nnansatz), L2error_test(nnansatz), H1error_test(nnansatz)
  end

  energy_optimal, LossComplex(energy_exact_diri,validation_losses,test_losses)
end


# what are aspects we want modify to test and what do we want to keep fixed
# domain is fixed
# quad is fixed
# input_nn to test for various initilizations and architectures
# fe_order to change and see the effects
# various Φ support functions
# various exact solutions

# struct ExactDiriNNTest
# end

function ExactDiriNNTest(
  input_nn::Flux.Chain,
  Φ::AnalyticalExactDiriAuxFuncs,
  u_exact::Function,
  quad::QuadratureComplex,
  domain::ComputationalDomain,
  num_fe_cells_per_axis::Int,
  fe_order::Int)

  θ,dsnn = Flux.destructure(input_nn)
  θ_init = deepcopy(θ)
  θ_exact_diri = deepcopy(θ)

  ednn = DirichletAssistedNN(dsnn,Φ,domain,num_fe_cells_per_axis,fe_order)
  energy_optimal, losscomplex = LossComplexManufacturedSolEnergyMin(ednn,u_exact,quad)

  history_energy, history_L2error, history_H1error, history_energy_validation = optimize!(losscomplex.loss, losscomplex.validation_loss,θ_exact_diri; num_epochs_ADAM=200, α_start_ADAM=0.2, max_epochs_LBFGS=1500)

  uh = ednn(θ_exact_diri)


  approx_results = ApproximationResults(uh,
                                       quad.Ω,
                                       θ_init,
                                       θ_exact_diri,
                                       energy_optimal,
                                       history_energy,
                                       history_energy_validation,
                                       history_L2error,
                                       history_H1error)

  approx_results
end

# for rectangular domain distance function is like a pyramid
# but it doesn't have to be a distance function to support the neural network

# symmetric support functions and non-symmetric target function
# to see if the neural network is struggling with the (non-) inductive bias
# and check if increasing the size of the neural network helps

# symmetric support functions and symmetric target function

# testing the functions
# let's start with 1D

domain = ComputationalDomain((0,1))
quad_cells_per_axis = 1

model_quad = domain(quad_cells_per_axis)
Ω_quad = Triangulation(model_quad)
Γ_quad = BoundaryTriangulation(model_quad)
n̂_quad = get_normal_vector(Γ_quad)

# now the quadrature is on the full domain cell and the Dirichlet
# assited neural network is evaluated as a function this is expensive
# but being done to perform fair comparisons

# ϕ_1(x) = x[1]*(1-x[1])
ϕ(x) = sin(π*x[1])
u(x) = sin(2*π*x[1])
g(x) = 0.0

neurons_per_layer = 5
num_hidden_layers = 2
nn = buildFluxNN(model_quad,Fill(neurons_per_layer,num_hidden_layers),Fill(tanh,num_hidden_layers),1)
θ,dsnn = Optimisers.destructure(nn)

num_fe_cells_per_axis = 2
quad = QuadratureComplex(Ω_quad,Γ_quad,n̂_quad,100,2,200,2,500,2,T=Float64)
Φ = AnalyticalExactDiriAuxFuncs(ϕ,g)
approx_results = ExactDiriNNTest(nn,Φ,u,quad,domain,num_fe_cells_per_axis,-1)
