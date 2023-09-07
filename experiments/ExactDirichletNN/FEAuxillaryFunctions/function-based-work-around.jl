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
partition = (5,)
model = CartesianDiscreteModel(domain,partition)

u(x) = sin(π*x[1]) + π*x[1]
f(x) = π*π*sin(π*x[1])
g(x) = π*x[1]

nn = buildFluxNN(model,[3],[tanh],1)
θ,dsnn = Flux.destructure(nn)
nnfunc(x) = nn(get_array(x))[1]

order = 1
reffe = ReferenceFE(lagrangian,Float64,1)
V_ϕ = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="tag_1")
U_ϕ = TrialFESpace(V_ϕ,0.0)
Ω = Triangulation(model)
Γ = BoundaryTriangulation(model,tags="tag_2")

N = 2*order
N_Ω_mc = 30
N_Γ_mc = 1
quad_Ω_mc = Quadrature(montecarlo,N_Ω_mc)
quad_Γ_mc = Quadrature(montecarlo,N_Γ_mc)
dΩ_mc = Measure(Ω, quad_Ω_mc)
dΓ_mc = Measure(Γ, quad_Γ_mc)
dΩ = Measure(Ω,N)
dΓ = Measure(Γ,N)

# solve for Ansatz functions, ∇u⋅̂n = 0 on non-Dirichlet region
f_ϕ(x) = 1.0
a_ϕ(u,v) = ∫(∇(u)⋅∇(v))*dΩ
l_ϕ(v) = ∫(f_ϕ*v)*dΩ

op_ϕ = AffineFEOperator(a_ϕ,l_ϕ,U_ϕ,V_ϕ)
ϕ_h = solve(op_ϕ)

# solve for Dirichlet lifting ḡ of Dirichlet boundary data g

V_ḡ = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="tag_1")
U_ḡ = TrialFESpace(V_ḡ,g)
f_ḡ(x) = 0.0
a_ḡ(u,v) = ∫(∇(u)⋅∇(v))*dΩ
l_ḡ(v) = ∫(f_ḡ*v)*dΩ

op_ḡ = AffineFEOperator(a_ḡ,l_ḡ,U_ḡ,V_ḡ)
ḡ = solve(op_ḡ)

# cfnn = CellField(nnfunc,Ω,dΩ.quad.data_domain_style)
# uh = ϕ_h(x)*nnfunc(x) + ḡ(x) # below is better, above not required
# uh_nn = ϕ_h*nnfunc + ḡ # for now exapnding the chainrule work around

# sum(∫(ϕ_h + ḡ)*dΩ) takes significantly more time and memory than
# sum(∫(ḡ)*dΩ + ∫(ϕ_h)*dΩ), which is much more than sum(∫(ϕ_h)*dΩ) and
# sum(∫(ḡ)*dΩ) combined!
# @btime sum(∫(uh)*dΩ) is really bad
# in general OperationCellField is much slower and more memory consuming

# cf = Δ(cf1*cf2) doesn't seem to be implemented, check FieldInterfaces.jl
# for example Δ(ϕ_h*ḡ) on evaluation gives an @abstractmethod error
# even cf = ∇∇(2.0*ḡ) gives an error, possibly 2.0 is converted into a
# CellField, yes it is!
# better to write a small function for expanding the chain rule of laplacian
# of product of CellFields

# check Gradient of product and Gradient rules in FieldsInterfaces.jl and
# ApplyOptimizations.jl to extend it to Hessian for Laplacian
# cf = ∇⋅(2.0*∇(ḡ)) is not available
# cf = ∇⋅(∇(ḡ)) is itself unavailable, so is cf = ∇(∇(ḡ))
# but Δ(ϕ_h + ḡ) works
# function exact_diri_pinn_loss(uh::CellField)
#   res_Ω = f + Δ(uh)
#   ∫(res_Ω*res_Ω)*dΩ
# end

# to be written as a struct
function exact_diri_pinn_loss(θ)
  nn = dsnn(θ)
  nnfunc(x) = nn(get_array(x))[1]
  uh = ϕ_h*nnfunc + ḡ
  Δuh = Δ(ḡ) + ϕ_h*Δ(nnfunc) + 2*∇(ϕ_h)⋅∇(nnfunc) + nnfunc*Δ(ϕ_h)
  res_Ω = f + Δuh
  sum(∫(res_Ω*res_Ω)*dΩ_mc)
end

function pinn_loss(θ)
  nn = dsnn(θ)
  nnfunc(x) = nn(get_array(x))[1]
  res_Ω = f + Δ(nnfunc)
  res_Γ = nnfunc - g
  β = 100
  sum(∫(res_Ω*res_Ω)*dΩ_mc + ∫(β*res_Γ*res_Γ))*dΓ_mc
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

θ_pinn = deepcopy(θ)
θ_exact = deepcopy(θ)

res, history_loss = optimize!(exact_diri_pinn_loss, θ_exact; num_epochs_ADAM=500, α_start_ADAM=0.2, max_epochs_LBFGS=1000)

res, history_loss = optimize!(pinn_loss, θ_pinn; num_epochs_ADAM=500, α_start_ADAM=0.2, max_epochs_LBFGS=1000)

nn = dsnn(θ)
nnfunc(x) = nn(get_array(x))[1]
uh = ϕ_h*nnfunc + ḡ

sum(∫((u-uh)*(u-uh))*dΩ_mc)
