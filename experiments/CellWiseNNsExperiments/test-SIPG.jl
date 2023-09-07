using Mabla, Gridap, Flux, Optimisers, ForwardDiff, ReverseDiff, FillArrays
using Zygote, FiniteDifferences, LinearAlgebra, BenchmarkTools, Combinatorics
using ParameterSchedulers, Optim, DiffResults, StaticArrays
using Gridap: mean

# with NN coarser meshes would be good
# domain = (-0.5,1.0,-0.5,0.5)
# partition = (10,15)
# model = CartesianDiscreteModel(domain,partition)

# simpler case
domain = (-1.,1.,-1.,1.)
partition = (3,3)
model = CartesianDiscreteModel(domain,partition)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)
Γ = BoundaryTriangulation(model)

dΩ = Measure(Ω,10)
dΛ = Measure(Λ,10)
dΓ = Measure(Γ,10)

struct simple_poly{W,B,F}
  weight::W
  bias::B
  p::F
end

(p::simple_poly)(x) = p.p(x)

f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
g(x) = sin(π*x[1])*sin(π*x[2])

reffe = ReferenceFE(lagrangian,Float64,2)
V = FESpace(model,reffe,conformity=:L2)
V0 = TestFESpace(model,reffe,conformity=:H1)
U0 = TrialFESpace(V0,g)


p2D2direct(x) = [x[1], x[2], x[1]*x[1], x[2]*x[2], x[1]*x[2]]
q2D2direct(x) = [x[1], x[2], x[1]*x[2], x[2]*x[2], x[1]*x[1], x[2]*x[2]*x[1], x[1]*x[1]*x[2], x[1]*x[1]*x[2]*x[2]]
p = simple_poly(rand(1,num_dims(model)), rand(1,1), q2D2direct)
refnn = Flux.Chain(p, Flux.Dense(8,1))



# PolynomialFeatures works as expected and it matches with the above
# direct methodology, just wrapped it to have dummy weight and bias for size
# extraction inside buildFluxNN

# so the problem is not with working of PolynomialFeatures but the usage
# of monomials and also the nature of SIPG DG formulation

p = PolynomialFeatures(num_dims(model),2,:Qₖ,V.fe_basis.cell_basis.value.values)
refnn = buildFluxNN(p,Int[],Function[],1,Float64,[false])

refnn = buildFluxNN(model,[5,5],[tanh,tanh],1,Float64)
nnparammap = FluxNNParamMap(refnn)
cell_refnne = ReferenceNNE(model,nnparammap)
N = NNSpace(model,cell_refnne)
_θ,_ = Optimisers.destructure(refnn)
θ = repeat(_θ,num_cells(model))
nfree = num_free_dofs(N)
uh = FEFunction(N,θ)

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

order = 2
γ = 10*order*(order+1)
hΛ = CellField(get_array(∫(1.0)dΛ),Λ)
hΓ = CellField(get_array(∫(1.0)dΓ),Γ)

a_Ω(u,v) = ∫( ∇(v)⊙∇(u) )dΩ
a_Λ(u,v) = ∫( - jump(v*n_Λ)⊙Gridap.mean(∇(u))
              - Gridap.mean(∇(v))⊙jump(u*n_Λ)
              + (γ/hΛ)*jump(v*n_Λ)⊙jump(u*n_Λ) )dΛ
a_Γ(u,v) = ∫( - v*(∇(u)⋅n_Γ) - (∇(v)⋅n_Γ)*u + (γ/hΓ)*v*u )dΓ

a_dg(u,v) = a_Ω(u,v) + a_Γ(u,v) + a_Λ(u,v)

l_Ω(v) = ∫( v*f )dΩ
l_Γ(v) = ∫(- (∇(v)⋅n_Γ)*g + (γ/hΓ)*v*g )dΓ
l(v) = l_Ω(v) + l_Γ(v)

r_dg(u,v) = a_dg(u,v) - l(v)

U = V
op = AffineFEOperator(a_dg, l, V, V)
uh_dg = solve(op)
num_free_dofs(V)

sum(∫((uh_dg - g)*(uh_dg - g))*dΩ)

# op = WeakResidualOperator(r_dg,V,V)
op = WeakResidualOperator(r_dg,N,V)
num_free_per_cell = num_free_dofs(N)÷num_cells(model)
_θ = rand(num_free_per_cell)
θ = repeat(_θ,num_cells(model))
op(θ)
function j(θ)
  r = op(θ)
  r ⋅ r
end

∂j_∂θ = Zygote.withgradient(j, θ)
@btime Zygote.gradient(j, θ)
@btime Zygote.withgradient(j,θ)
∇j = ∂j_∂θ.grad[1]
j(θ)

ReverseDiff.gradient(j,θ)

grad_result = DiffResults.GradientResult(θ)
j_tape = ReverseDiff.GradientTape(j, θ)
compiled_j_tape = ReverseDiff.compile(j_tape)
ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)

function weak_res(
  j,θ,
  num_lbfgs,
  num_adam,
  adam_start=0.2)

  num_epochs = num_adam # = 300
  opt = ParameterSchedulers.Scheduler(Step(λ = adam_start, γ = 0.5, step_sizes = [125,175]), Flux.ADAM())

  history_ener = zeros(Float64, num_epochs + 1)

  for i in 1:num_epochs
    grad_result = Zygote.withgradient(j,θ)
    grad = grad_result.grad[1]
    history_ener[i] = grad_result.val
    println("loss at epoch (", i-1, "): ", history_ener[i])
    Flux.Optimise.update!(opt, θ, grad)
  end
  history_ener[num_epochs+1] = j(θ)
  println("loss at epoch (", num_epochs, "): ", history_ener[num_epochs+1])

  # LBFGS iterations

  # G = similar(θ)
  function g!(G,θ)
    G .= Zygote.gradient(j,θ)[1]
  end

  res = Optim.optimize(j, g!, θ, LBFGS(), Optim.Options(iterations = num_lbfgs, show_trace = true, store_trace = true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  history_ener = [history_ener..., [iteration.value for iteration in Optim.trace(res)]...]
  return res,history_ener
end

optim_res, history = weak_res(j,θ,5000,300)

uh = FEFunction(N,θ)
sum(∫((uh - g)*(uh - g))*dΩ)
error = uh - g

weak_res(j,θ,5000,0)

writevtk(Ω,"results",nsubcells=10,cellfields=["uh"=>uh,"uh_dg"=>uh_dg,"g"=>g, "error"=>error])

# be careful with @time and @btime they sometimes don't record the return values
# compare with DG Ritz for the poisson problem

# the problem with PolynomialFeatures can be that these basis functions are
# not suited for optimization - there can be a scaling problem although in
# unit cell

# Lagrangian basis has much better convergence that monomials with
# direct minimizing using their coefficients

# in general the symmetrization term
