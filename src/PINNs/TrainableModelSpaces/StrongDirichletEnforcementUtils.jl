module StrongDirichletEnforcementUtils

struct AnalyticalExactDiriAuxFuncs{P<:Function,G<:Function}
  ϕ::P # positive support function vanishing of Dirichlet boundary
  ḡ::G # lifting of the dirichlet data
end

struct EnergyApproxResultsDiriEnforced{
  F<:AbstractFloat, U<:CellField, T<:Triangulation}

  uh::U
  Ω::T
  cb_freq::Int # callback probe frequency
  Θ::Matrix{F} # Matrix with each column as θ collected over epochs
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
  history_QNOptim_epochs::Vector{NTuple{2,Int}}
  total_num_epochs::Int
end

struct DirichletAssistedNN{
  D<:Optimisers.Restructure,
  P<:CellField,
  G<:CellField,
  T<:Triangulation}

  dsnn::D
  ϕ::P # these can be even FEFunctions(_h), chose a CellField for generality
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


end # module
