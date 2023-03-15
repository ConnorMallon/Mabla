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

function normdiff(x::Vector{T},y::Vector{T}) where T <: AbstractFloat
  @assert length(x) == length(y)
  tmp = zero(T)
  for i in eachindex(x)
    @inbounds tmp += (x[i] - y[i])^2
  end
  sqrt(tmp)
end

struct AnalyticalExactDiriAuxFuncs{P<:Function,G<:Function}
  ϕ::P # support function
  ḡ::G # lifting of dirichlet data
end

# we want a function in return and not an object
function ScalarValuedNNFunction(nn)
  nnfunc(x) = nn(get_array(x))[1]
  nnfunc
end

struct ComputationalDomain{D}
  domain::NTuple
  function ComputationalDomain(domain::NTuple{L,T}) where {L,T<:Real}
    @assert iseven(L)
    new{L÷2}(domain)
  end
end

function (m::ComputationalDomain{D})(num_cells_per_axis::Int) where D
  partition = ntuple(i->num_cells_per_axis,D)
  model = CartesianDiscreteModel(m.domain,partition)
  model
end

struct QuadratureComplex{T,O,B,M_Ω,M_Γ,MF_Ω,MF_Γ,MT_Ω,MT_Γ,N}
  Ω::O
  Γ::B
  dΩ_mc::M_Ω
  dΓ_mc::M_Γ
  dΩ_mc_fine::MF_Ω
  dΓ_mc_fine::MF_Γ
  dΩ_mc_test::MT_Ω
  dΓ_mc_test::MT_Γ
  n̂::N
end

function QuadratureComplex(
  Ω::Triangulation,
  Γ::BoundaryTriangulation,
  n̂::Gridap.CellData.CellField,
  N_Ω_mc::Int,
  N_Γ_mc::Int,
  N_Ω_mc_fine::Int, # validation set, a little finer
  N_Γ_mc_fine::Int,
  N_Ω_mc_test::Int, # test set, very fine, used at the end
  N_Γ_mc_test::Int;
  T = Float32)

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

  O = typeof(Ω)
  B = typeof(Γ)
  M_Ω = typeof(dΩ_mc)
  M_Γ = typeof(dΓ_mc)
  MF_Ω = typeof(dΩ_mc_fine)
  MF_Γ = typeof(dΓ_mc_fine)
  MT_Ω = typeof(dΩ_mc_test)
  MT_Γ = typeof(dΓ_mc_test)
  N = typeof(n̂)

  QuadratureComplex{
    T,O,B,M_Ω,M_Γ,MF_Ω,MF_Γ,MT_Ω,MT_Γ,N}(
      Ω,Γ,dΩ_mc,dΓ_mc,dΩ_mc_fine,dΓ_mc_fine,dΩ_mc_test,dΓ_mc_test,n̂)
end

struct EnergyApproxResultsDiriEnforced{
  F<:AbstractFloat, U<:CellField, T<:Triangulation}

  uh::U
  Ω::T
  θ_init::Vector{F}
  θ::Vector{F}
  loss_optimal::Float64
  history_loss::Vector{Float64}
  history_g_norm::Vector{Float64}
  history_loss_validation::Vector{Float64}
  history_L2error::Vector{Float64}
  history_H1error::Vector{Float64}
  final_loss_test::Float64
  final_L2err_test::Float64
  final_H1err_test::Float64
  history_ADAM_epochs::Vector{NTuple{2,Int}}
  history_LBFGS_epochs::Vector{NTuple{2,Int}}
  total_num_epochs::Int
end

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
function LossComplexExactDiriFunctionApprox(
  ednn::DirichletAssistedNN,
  u_exact::Function,
  quad::QuadratureComplex)

  function L2loss(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc)
  end

  function L2loss(θ)
    nnansatz = ednn(θ)
    L2loss(nnansatz)
  end

  function L2loss_validation(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_fine)
  end

  function L2loss_validation(θ)
    nnansatz = ednn(θ)
    L2loss_validation(nnansatz)
  end

  function L2error(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_fine)
  end

  function L2error(θ::Vector)
    nnansatz = ednn(θ)
    L2error(nnansatz)
  end

  function H1error(uh::Gridap.CellData.CellField)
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

  function L2loss_test(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_test)
  end

  function L2loss_test(θ)
    nnansatz = ednn(θ)
    L2loss_test(nnansatz)
  end

  function L2error_test(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_test)
  end

  function L2error_test(θ::Vector)
    nnansatz = ednn(θ)
    L2error_test(nnansatz)
  end

  function H1error_test(uh::Gridap.CellData.CellField)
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

  function L2error(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_fine)
  end

  function L2error(θ::Vector)
    nnansatz = ednn(θ)
    L2error(nnansatz)
  end

  function H1error(uh::Gridap.CellData.CellField)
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

  function L2error_test(uh::Gridap.CellData.CellField)
    err = uh - u_exact
    sum(∫(err*err)*quad.dΩ_mc_test)
  end

  function L2error_test(θ::Vector)
    nnansatz = ednn(θ)
    L2error_test(nnansatz)
  end

  function H1error_test(uh::Gridap.CellData.CellField)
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

function ExactDiriNNEnergyTest(
  input_nn::Flux.Chain,
  Φ::AnalyticalExactDiriAuxFuncs,
  u_exact::Function,
  quad::QuadratureComplex,
  fe_order::Int;
  max_iters_ADAM=0,
  α_start_ADAM=0.1,
  max_iters_LBFGS=2000)

  θ,dsnn = Flux.destructure(input_nn)
  θ_init = deepcopy(θ)
  θ_exact_diri = deepcopy(θ)

  ednn = DirichletAssistedNN(dsnn,Φ,quad,fe_order)
  energy_optimal, losscomplex = LossComplexManufacturedSolEnergyMin(ednn,u_exact,quad)

  history_loss, history_g_norm, history_loss_validation, history_L2error, history_H1error, history_ADAM_epochs, history_LBFGS_epochs, total_num_epochs = optimize!(losscomplex.loss, losscomplex.validation_losses,θ_exact_diri; max_epochs_ADAM=max_iters_ADAM, α_start_ADAM=α_start_ADAM, max_epochs_LBFGS=max_iters_LBFGS)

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
  fe_order::Int;
  max_iters_ADAM=0,
  α_start_ADAM=0.1,
  max_iters_LBFGS=2000)

  θ,dsnn = Flux.destructure(input_nn)
  θ_init = deepcopy(θ)
  θ_exact_diri = deepcopy(θ)

  ednn = DirichletAssistedNN(dsnn,Φ,quad,fe_order)
  exact_value, losscomplex = LossComplexExactDiriFunctionApprox(ednn,u_exact,quad)

  history_loss, history_g_norm, history_loss_validation, history_L2error, history_H1error, history_ADAM_epochs, history_LBFGS_epochs, total_num_epochs = optimize!(losscomplex.loss, losscomplex.validation_losses,θ_exact_diri; max_epochs_ADAM=max_iters_ADAM, α_start_ADAM=α_start_ADAM, max_epochs_LBFGS=max_iters_LBFGS)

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
