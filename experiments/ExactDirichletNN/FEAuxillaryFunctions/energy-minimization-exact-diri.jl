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
using LinearAlgebra
using UnicodePlots

function optimize!(
  loss::Function, # energy loss
  validation_errors::Function,
  θ::Vector{T};
  num_epochs_ADAM = 0,
  α_start_ADAM = 0.2,
  max_epochs_LBFGS = 1000) where T

  # this can be input as well for the generality
  opt = ParameterSchedulers.Scheduler(Step(λ = α_start_ADAM, γ = 0.2, step_sizes = [50,50,100,100,200,500,1000]), Flux.ADAM())

  grad_result = DiffResults.GradientResult(θ)
  j_tape = ReverseDiff.GradientTape(loss, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)

  history_loss = zeros(Float64, num_epochs_ADAM)
  history_g_norm = zeros(Float64, num_epochs_ADAM)
  history_loss_validation = zeros(Float64, num_epochs_ADAM)
  history_L2error = zeros(Float64, num_epochs_ADAM)
  history_H1error = zeros(Float64, num_epochs_ADAM)
  history_ADAM_epochs = Vector{NTuple{2,Int}}()
  history_LBFGS_epochs = Vector{NTuple{2,Int}}()

  θ_prev = deepcopy(θ)
  ϵ = eltype(θ)(1.0e-6)

  # ADAM iterations
  if num_epochs_ADAM != 0
    println("starting ADAM iterations...")
  end

  for i in 1:num_epochs_ADAM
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
      if i != num_epochs_ADAM
          num_epochs_ADAM = i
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

  push!(history_ADAM_epochs, (1,num_epochs_ADAM))

  sizehint!(history_loss_validation, num_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_L2error, num_epochs_ADAM + max_epochs_LBFGS + 1)
  sizehint!(history_H1error, num_epochs_ADAM + max_epochs_LBFGS + 1)

  if max_epochs_LBFGS == 0
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    push!(history_loss, DiffResults.value(grad_result))
    push!(history_g_norm, norm(DiffResults.gradient(grad_result)))
    energy_validation, L2err, H1err = validation_errors(θ)
    push!(history_loss_validation, energy_validation)
    push!(history_L2error, L2err)
    push!(history_H1error, H1err)
    println("loss and g_norm at ADAM epoch (", num_epochs_ADAM, "): ", history_loss[num_epochs_ADAM+1], ", ", history_g_norm[num_epochs_ADAM+1])
    return θ, history_loss
  end

  println("starting LBFGS iterations...")

  # LBFGS iterations with energy, L2 and H1 errors over fine MC

  # have to check if we can use DiffResults to use the value
  # https://julianlsolvers.github.io/Optim.jl/stable/#user/tipsandtricks/
  # we can consider having fg! and using Optim.only_fg!(fg!)
  function g!(G, θ)
    ReverseDiff.gradient!(G, compiled_j_tape, θ)
    # G .= DiffResults.gradient(grad_result)
  end

  # somehow this doesn't produce the same result as the above!
  # function fg!(F, G, θ)
  #   if G === nothing && F !== nothing
  #     F = loss(θ)
  #   elseif G !== nothing
  #     ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
  #     G .= DiffResults.gradient(grad_result)
  #     if F !== nothing
  #       F = DiffResults.value(grad_result)
  #     end
  #   end
  # end

  # callback function to get various errors in real-time
  # if this is expensive we can do it for every 5-10 epochs
  # there is no option for now in Optim so we have to do it
  # ourselves inside the callback function!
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

  # res = Optim.optimize(Optim.only_fg!(fg!), θ, LBFGS(), Optim.Options(callback = cb,iterations = max_epochs_LBFGS, show_trace=false, store_trace=true, extended_trace=true))

  res = Optim.optimize(loss, g!, θ, LBFGS(), Optim.Options(callback = cb,iterations = max_epochs_LBFGS, show_trace=false, store_trace=true, extended_trace=true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  tr = Optim.trace(res)

  history_loss = Float64[history_loss..., [iteration.value for iteration in tr]...]

  history_g_norm = Float64[history_g_norm..., [iteration.g_norm for iteration in tr]...]

  push!(history_LBFGS_epochs, (num_epochs_ADAM + 1, num_epochs_ADAM + length(tr)-1))

  total_num_epochs = num_epochs_ADAM + length(tr) - 1

  return history_loss, history_g_norm, history_loss_validation, history_L2error, history_H1error, history_ADAM_epochs, history_LBFGS_epochs, total_num_epochs
end

struct DirichletAssistedNN{
  D<:Optimisers.Restructure,
  P<:CellField,
  G<:CellField,
  T<:Triangulation}

  dsnn::D
  ϕ::P # these can be even FEFunctions _h, choose a CellField for generality
  ḡ::G
  Ω::T
end
# the to-be constructor should be based on our Exact imposition strategy

# this function is an artifact combining usage of analytical auxillary
# functions and their nodal projection onto requested FESpace
function DirichletAssistedNN(
  dsnn::Optimisers.Restructure,
  Φ::AnalyticalExactDiriAuxFuncs,
  quad::QuadratureComplex,
  fe_order::Int)

  Ω = quad.Ω
  model = Ω.model
  if fe_order == -1
    ϕ_cf = CellField(Φ.ϕ,Ω)
    ḡ_cf = CellField(Φ.ḡ,Ω)
    return DirichletAssistedNN(dsnn,ϕ_cf,ḡ_cf,Ω)
  else
    reffe = ReferenceFE(lagrangian,Float64,fe_order)
    V = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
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
  nncf = CellField(nnfunc,ednn.Ω)
  nncf * ednn.ϕ + ednn.ḡ
end

# this is the place where ModelingToolkit.jl can be useful
function LossComplexFunctionApprox(
  ednn::DirichletAssistedNN,
  u_exact::Function,
  quad::QuadratureComplex)

  function L2loss(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc)
  end

  function L2loss(θ)
    nnansatz = ednn(θ)
    L2loss(nnansatz)
  end

  function L2loss_validation(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_fine)
  end

  function L2loss_validation(θ)
    nnansatz = ednn(θ)
    L2loss_validation(nnansatz)
  end

  function L2error(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_fine)
  end

  function L2error(θ::Vector)
    nnansatz = ednn(θ)
    L2error(nnansatz)
  end

  function H1error(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*quad.dΩ_mc_fine)
  end

  function H1error(θ::Vector)
    nnansatz = ednn(θ)
    H1error(nnansatz)
  end

  function validation_losses(θ::Vector)
    nnansatz = ednn(θ)
    L2loss_validation(nnansatz), L2error(nnansatz), H1error(nnansatz)
  end

  function L2loss_test(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_test)
  end

  function L2loss_test(θ)
    nnansatz = ednn(θ)
    L2loss_test(nnansatz)
  end

  function L2error_test(uh::CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_test)
  end

  function L2error_test(θ::Vector)
    nnansatz = ednn(θ)
    L2error_test(nnansatz)
  end

  function H1error_test(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*quad.dΩ_mc_test)
  end

  function H1error_test(θ::Vector)
    nnansatz = ednn(θ)
    H1error_test(nnansatz)
  end

  ucf = CellField(u_exact,quad.Ω)
  exact_error = L2error_test(ucf)
  println("exact case error = ", exact_error)

  function test_losses(θ)
    nnansatz = ednn(θ)
    L2loss_test(nnansatz), L2error_test(nnansatz), H1error_test(nnansatz)
  end

  exact_error, LossComplex(L2loss, validation_losses, test_losses)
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
  E_mc_fine(v) = E(v,quad.dΩ_mc_fine)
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
    sum(∫(err*err)*quad.dΩ_mc_fine)
  end

  function L2error(θ::Vector)
    nnansatz = ednn(θ)
    L2error(nnansatz)
  end

  function H1error(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*quad.dΩ_mc_fine)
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
    sum(∫(err*err)*quad.dΩ_mc_test)
  end

  function L2error_test(θ::Vector)
    nnansatz = ednn(θ)
    L2error_test(nnansatz)
  end

  function H1error_test(uh::CellField)
    err = uh - u_exact
    ∇err = ∇(err)
    sum(∫(err*err + ∇err⋅∇err)*quad.dΩ_mc_test)
  end

  function H1error_test(θ::Vector)
    nnansatz = ednn(θ)
    H1error_test(nnansatz)
  end

  function test_losses(θ)
    nnansatz = ednn(θ)
    E_mc_test(nnansatz), L2error_test(nnansatz), H1error_test(nnansatz)
  end

  energy_optimal, LossComplex(energy_exact_diri,validation_losses,test_losses)
end


# what are aspects we want modify to test and what do we want to keep fixed
# domain is fixed
# quad is constructed for various refinements of interest
# input_nn to test for various initilizations and architectures
# fe_order to change and see the effects
# various Φ support functions
# various exact solutions

# struct ExactDiriNNTest
# end

function ExactDiriNNEnergyTest(
  input_nn::Flux.Chain,
  Φ::AnalyticalExactDiriAuxFuncs,
  u_exact::Function,
  quad::QuadratureComplex,
  fe_order::Int)

  θ,dsnn = Flux.destructure(input_nn)
  θ_init = deepcopy(θ)
  θ_exact_diri = deepcopy(θ)

  ednn = DirichletAssistedNN(dsnn,Φ,quad,fe_order)
  energy_optimal, losscomplex = LossComplexManufacturedSolEnergyMin(ednn,u_exact,quad)

  history_loss, history_g_norm, history_loss_validation, history_L2error, history_H1error, history_ADAM_epochs, history_LBFGS_epochs, total_num_epochs = optimize!(losscomplex.loss, losscomplex.validation_losses,θ_exact_diri; num_epochs_ADAM=300, α_start_ADAM=0.1, max_epochs_LBFGS=1500)

  uh = ednn(θ_exact_diri)

  final_loss_test, final_L2err_test, final_H1err_test = losscomplex.test_losses(θ_exact_diri)

  approx_results = EnergyApproxResultsDiriEnforced(uh,
                                                   quad.Ω,
                                                   θ_init,
                                                   θ_exact_diri,
                                                   energy_optimal,
                                                   history_loss,
                                                   history_g_norm,
                                                   history_loss_validation,
                                                   history_L2error,
                                                   history_H1error,
                                                   final_loss_test,
                                                   final_L2err_test,
                                                   final_H1err_test,
                                                   history_ADAM_epochs,
                                                   history_LBFGS_epochs,
                                                   total_num_epochs
                                                   )

  return approx_results
end

function ExactDiriNNFunctionApproxTest(
  input_nn::Flux.Chain,
  Φ::AnalyticalExactDiriAuxFuncs,
  u_exact::Function,
  quad::QuadratureComplex,
  fe_order::Int)

  θ,dsnn = Flux.destructure(input_nn)
  θ_init = deepcopy(θ)
  θ_exact_diri = deepcopy(θ)

  ednn = DirichletAssistedNN(dsnn,Φ,quad,fe_order)
  exact_value, losscomplex = LossComplexFunctionApprox(ednn,u_exact,quad)

  history_loss, history_g_norm, history_loss_validation, history_L2error, history_H1error, history_ADAM_epochs, history_LBFGS_epochs, total_num_epochs = optimize!(losscomplex.loss, losscomplex.validation_losses,θ_exact_diri; num_epochs_ADAM=50, α_start_ADAM=0.1, max_epochs_LBFGS=1500)

  uh = ednn(θ_exact_diri)

  final_loss_test, final_L2err_test, final_H1err_test = losscomplex.test_losses(θ_exact_diri)

  approx_results = EnergyApproxResultsDiriEnforced(uh,
                                                   quad.Ω,
                                                   θ_init,
                                                   θ_exact_diri,
                                                   exact_value,
                                                   history_loss,
                                                   history_g_norm,
                                                   history_loss_validation,
                                                   history_L2error,
                                                   history_H1error,
                                                   final_loss_test,
                                                   final_L2err_test,
                                                   final_H1err_test,
                                                   history_ADAM_epochs,
                                                   history_LBFGS_epochs,
                                                   total_num_epochs
                                                   )

  return approx_results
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
num_cells_per_axis = 2

model = domain(num_cells_per_axis)
Ω = Triangulation(model)
Γ = BoundaryTriangulation(model)
n̂ = get_normal_vector(Γ)

# now the quadrature is on the full domain cell and the Dirichlet
# assited neural network is evaluated as a function this is expensive
# but being done to perform fair comparisons

# ϕ_1(x) = x[1]*(1-x[1])
# ϕ(x) = sin(π*x[1])
# u(x) = sin(2*π*x[1])
# g(x) = 0.0

ϕ(x) = x[1]*(1-x[1])/sqrt(x[1]^2 + (1-x[1])^2)
# ϕ(x) = 1.0
u(x) = 0.5 - x[1]^2/2 + x[1]^3/3 - 10*x[1]^4/12
f(x) = 1 - 2*x[1] + 10*x[1]^2
g(x) = 0.5 - x[1]
# g(x) = 0.0

neurons_per_layer = 3
num_hidden_layers = 1
nn = buildFluxNN(model,Fill(neurons_per_layer,num_hidden_layers),Fill(tanh,num_hidden_layers),1)
_,dsnn = Optimisers.destructure(nn)

quad = QuadratureComplex(Ω,Γ,n̂,300,2,400,2,1000,2,T=Float32)
Φ = AnalyticalExactDiriAuxFuncs(ϕ,g)
@time approx_results = ExactDiriNNFunctionApproxTest(nn,Φ,u,quad,-1)

