#=
- Take the case of 1D Elliptic PDE
- with a very simple solution
- use single layer and 3 neurons
- solve with cell wise Deep Ritz/Nitsche or DG case
- explore preconditioning with dG solution
- explore enrichment over polynomials (canonical - Legendre basis)
- speedup the code especially the optimization process
- go to the 2D case!
- try with 1D the weak residual minimization - minres
- go to the 2D case!
=#

using Mabla, Gridap, Flux, Optimisers, ForwardDiff, ReverseDiff, FillArrays
using Zygote, FiniteDifferences, LinearAlgebra, BenchmarkTools
using ParameterSchedulers, Optim, DiffResults, StaticArrays
using Gridap: mean, jump

domain = (-1.0, 1.0)
partition = (3,)
model = CartesianDiscreteModel(domain, partition)

function u(x)
  if x[1] < 0.0
    return 0.5*(1+x[1])
  else
    return 0.5*(1-x[1])
  end
end

order = 1
reffe = ReferenceFE(lagrangian, Float64, order)
V = TestFESpace(model,reffe,conformity=:L2)
V0 = TestFESpace(model, reffe, dirichlet_tags=["boundary"],conformity=:H1)
U0 = TrialFESpace(V0, 0.0)
Ω = Triangulation(model)
dΩ = Measure(Ω, 2*order)
Γ = BoundaryTriangulation(model)
Λ = SkeletonTriangulation(model)

nsamplesΩ = 500
qΩ = Gridap.ReferenceFEs.Quadrature(SEGMENT, montecarlo, nsamplesΩ)
cqΩ = CellQuadrature(Ω, qΩ)
dΩ_mc = Measure(cqΩ)

nsamplesΓ = 10
qΓ = Gridap.ReferenceFEs.Quadrature(VERTEX, montecarlo, nsamplesΓ)
cqΓ = CellQuadrature(Γ, qΓ)
dΓ_mc = Measure(cqΓ)

nsamplesΛ = 10
qΛ = Gridap.ReferenceFEs.Quadrature(VERTEX, montecarlo, nsamplesΛ)
cqΛ = CellQuadrature(Λ, qΛ)
dΛ_mc = Measure(cqΛ)

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

order = 1
# γ = 10*order*(order+1)
γ = 1000
hΛ = CellField(get_array(∫(1.0)dΛ_mc),Λ)
hΓ = CellField(get_array(∫(1.0)dΓ_mc),Γ)

p = Point(0.0)
δ = DiracDelta(model,p)

a(u,v) = ∫( ∇(u)⋅∇(v) ) * dΩ
l(v) = δ(v)
op = AffineFEOperator(a,l,U0,V0)
uh = solve(op)

a_Ω_mc(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ_mc
a_Λ_mc(u, v) = ∫(-jump(v * n_Λ) ⊙ mean(∇(u))
              - mean(∇(v)) ⊙ jump(u * n_Λ)
              + (γ / hΛ) * jump(v * n_Λ) ⊙ jump(u * n_Λ))dΛ_mc
a_Γ_mc(u, v) = ∫(-v * (∇(u) ⋅ n_Γ) - (∇(v) ⋅ n_Γ) * u + (γ / hΓ) * v * u)dΓ_mc

a_dg_mc(u, v) = a_Ω_mc(u, v) + a_Γ_mc(u, v) + a_Λ_mc(u, v)

l_Ω_mc(v) = l(v) # ∫(v * f)dΩ_mc
l_Γ_mc(v) = ∫(-(∇(v) ⋅ n_Γ) * u + (γ / hΓ) * v * u)dΓ_mc

l_dg_mc(v) = l_Ω_mc(v) + l_Γ_mc(v)

E(v) = 0.5*a_dg_mc(v,v) - l_dg_mc(v)

refnn = buildFluxNN(model,[3,],[tanh,],1,Float64)
nnparammap = FluxNNParamMap(refnn)
cell_refnne = ReferenceNNE(model,nnparammap)
N = NNSpace(model,cell_refnne)
_θ,_ = Optimisers.destructure(refnn)
θ = repeat(_θ,num_cells(model))
nfree = num_free_dofs(N)

# op = AffineFEOperator(a_dg_mc,l_dg_mc,V,V)
# uh = solve(op)

# uh = FEFunction(V,rand(num_free_dofs(V)))
# θ = get_free_dof_values(uh)

function j(θ)
  # uh = FEFunction(V,θ)
  uh = FEFunction(N,θ)
  sum(E(uh))
end

function energy_min(
  j, θ,
  num_lbfgs,
  num_adam=0,
  adam_start=0.2)

  num_epochs = num_adam # = 300
  # opt = ParameterSchedulers.Scheduler(Step(λ=adam_start, γ=0.5, step_sizes=[50,50,100,100]), Flux.ADAM())
  opt = Flux.ADAM()

  history_ener = zeros(Float64, num_epochs)

  grad_result = DiffResults.GradientResult(θ)
  j_tape = ReverseDiff.GradientTape(j, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)

  for i in 1:num_epochs
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    grad = DiffResults.gradient(grad_result)
    val = DiffResults.value(grad_result)
    history_ener[i] = val
    println("loss at epoch (", i - 1, "): ", val)
    Flux.Optimise.update!(opt, θ, grad)
  end

  if num_lbfgs == 0
    push!(history_ener, j(θ))
    println("loss at epoch (", num_epochs, "): ", history_ener[num_epochs+1])
    return θ, history_ener
  end

  # LBFGS iterations

  # G = similar(θ)
  function g!(G, θ)
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    G .= DiffResults.gradient(grad_result)
  end

  res = Optim.optimize(j, g!, θ, LBFGS(), Optim.Options(iterations=num_lbfgs, show_trace=true, store_trace=true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  history_ener = [history_ener..., [iteration.value for iteration in Optim.trace(res)]...]
  return res, history_ener
end

uh = FEFunction(N,θ)
optim_res, history = energy_min(j, θ, 1500)

# have to pass β as a parameter to the weak-form and gradually increase it as
# the iterations progress - Curriculum learning approach
# we can sort of learn the boundary first as well, as the information
# comes form there
# it is about the scaling of the loss that is crucial

r(x) = uh(Point(x))
x = -1.0:0.01:1.0
y = r.(x)
using Plots
plot(x,y)

# it seems like LBFGS suffers with ReLU, the iterations are very very slow
