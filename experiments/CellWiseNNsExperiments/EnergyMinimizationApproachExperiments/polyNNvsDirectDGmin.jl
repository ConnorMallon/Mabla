#=
Restricting ourselves to Elliptic PDEs where the Energy is available i.e. the
solution is the minimizer of the functional, which can be treated as the cost
function.

If a(u,v) = l(v), is the weak formulation E(u) = 0.5*a(u,u) - l(u), for elliptic
problems (called Ritz method)

In case of NN, this is the Deep Ritz method , followed by Deep Ritz revisited
and work of David Pardo et al., showing the effects of quadrature, check pres.
Also Deep Ritz with essential boundary conditions, for generic boundary
conditions.

But all the above has been for for a single NN over the whole domain. We wish to
extend it piecewise NN approximation over a mesh. This is along the lines of DG
as it is non-conforming at the boundaries and also at the cell interfaces.

We can first focus on the extending the Deep Nitsche sort of approach for
piecewise NN. IP based methods may not work because of internal cancellation
possible.

(This can also be extended to variational minimization problems!)

We focus on DG kind of discretization of Elliptic PDE - the Interior Penalty
methods. Can cell-wise PINNs with IP weak form energy achieve the solution. The
answer is no because of non-uniqueness and the local terms could cancel off
without satisfying the PDE. We need a fix for this and also verify it properly.

First tryout for a simple case in 1D on paper. Also verify this for polynomials.
=#

using Mabla, Gridap, Flux, Optimisers, ForwardDiff, ReverseDiff, FillArrays
using Zygote, FiniteDifferences, LinearAlgebra, BenchmarkTools, Combinatorics
using ParameterSchedulers, Optim, DiffResults, StaticArrays
using Gridap: mean

# simpler case
domain = (-1.,1.,-1.,1.)
partition = (3,3)
model = CartesianDiscreteModel(domain,partition)
# also check when simplexified

struct simple_poly{W,B,F}
  weight::W
  bias::B
  p::F
end

(p::simple_poly)(x) = p.p(x)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)
Γ = BoundaryTriangulation(model)

order = 2
dΩ = Measure(Ω,order+1)
dΛ = Measure(Λ,order+1)
dΓ = Measure(Γ,order+1)

f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
g(x) = sin(π*x[1])*sin(π*x[2])

reffe = ReferenceFE(lagrangian,Float64,order)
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
# of monomials and also the nature of SIPG DG formulation? Have to verify this

p = PolynomialFeatures(num_dims(model),2,:Qₖ,V.fe_basis.cell_basis.value.values)
refnn = buildFluxNN(p,Int[],Function[],1,Float64,[false])

# refnn = buildFluxNN(model,[5,5],[tanh,tanh],1,Float64)
nnparammap = FluxNNParamMap(refnn)
cell_refnne = ReferenceNNE(model,nnparammap)
N = NNSpace(model,cell_refnne)
_θ,_ = Optimisers.destructure(refnn)
θ = repeat(_θ,num_cells(model))
nfree = num_free_dofs(N)
uh = FEFunction(N,θ)

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

γ = 10*order*(order+1)
hΛ = CellField(get_array(∫(1.0)dΛ),Λ)
hΓ = CellField(get_array(∫(1.0)dΓ),Γ)

a_Ω(u,v) = ∫( ∇(v)⊙∇(u) )dΩ
a_Λ(u,v) = ∫( - jump(v*n_Λ)⊙mean(∇(u))
              - mean(∇(v))⊙jump(u*n_Λ)
              + (γ/hΛ)*jump(v*n_Λ)⊙jump(u*n_Λ) )dΛ
a_Γ(u,v) = ∫( - v*(∇(u)⋅n_Γ) - (∇(v)⋅n_Γ)*u + (γ/hΓ)*v*u )dΓ

a_dg(u,v) = a_Ω(u,v) + a_Γ(u,v) + a_Λ(u,v)

l_Ω(v) = ∫( v*f )dΩ
l_Γ(v) = ∫(- (∇(v)⋅n_Γ)*g + (γ/hΓ)*v*g )dΓ
l(v) = l_Ω(v) + l_Γ(v)

r_dg(u,v) = a_dg(u,v) - l(v)
ener_dg(u) = 0.5*a_dg(u,u) - l(u)
ener_dg_val(u) = sum(ener_dg(u))

U = V
opdg = AffineFEOperator(a_dg, l, V, V)
uh_dg = solve(opdg)
num_free_dofs(V)

sum(∫((uh_dg - g)*(uh_dg - g))*dΩ)

function j(θ)
  uh = FEFunction(U,θ)
  ener_dg_val(uh)
end

uh = FEFunction(U,θ)
∇ener_dc = Gridap.gradient(ener_dg, uh)
∇ener = assemble_vector(∇ener_dc,U)

function gridapgrad(U,θ)
  uh = FEFunction(U,θ)
  grad_dc = Gridap.gradient(ener_dg,uh)
  assemble_vector(grad_dc,U)
end

gridapgrad(U,θ)
∇ener_fd = ForwardDiff.gradient(j,θ)
∇ener_rd = ReverseDiff.gradient(j,θ)
norm(∇ener_rd - ∇ener_fd)
norm(∇ener - ∇ener_rd)
norm(∇ener - ∇ener_fd)

grad_result = DiffResults.GradientResult(θ)
j_tape = ReverseDiff.GradientTape(j, θ)
compiled_j_tape = ReverseDiff.compile(j_tape)
ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)

function energy_min(
  j,U,θ,
  num_lbfgs,
  num_adam,
  adam_start=0.2)

  num_epochs = num_adam # = 300
  opt = ParameterSchedulers.Scheduler(Step(λ = adam_start, γ = 0.5, step_sizes = [125,175]), Flux.ADAM())

  history_ener = zeros(Float64, num_epochs + 1)

  for i in 1:num_epochs
    grad = gridapgrad(U,θ)
    val = j(θ)
    history_ener[i] = val
    println("loss at epoch (", i-1, "): ", history_ener[i])
    Flux.Optimise.update!(opt, θ, grad)
  end
  history_ener[num_epochs+1] = j(θ)
  println("loss at epoch (", num_epochs, "): ", history_ener[num_epochs+1])

  # LBFGS iterations

  # G = similar(θ)
  function g!(G,θ)
    G .= gridapgrad(U,θ)
  end

  res = Optim.optimize(j, g!, θ, LBFGS(), Optim.Options(iterations = num_lbfgs, show_trace = true, store_trace = true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  history_ener = [history_ener..., [iteration.value for iteration in Optim.trace(res)]...]
  return res,history_ener
end

optim_res, history = energy_min(j,U,θ,100,30)

# uh = FEFunction(N,θ)
uh = FEFunction(U,θ)
dΩ = Measure(Ω,10)
sum(∫((uh - g)*(uh - g))*dΩ)
sum(∫((uh_dg - g)*(uh_dg - g))*dΩ)
errormin = uh - g
error_dg = uh_dg - g
sum(∫((uh - uh_dg)*(uh - uh_dg))*dΩ)
sum(∫((uh_dg - g)*(uh_dg - g))*dΩ)
sum(∫((uh - g)*(uh - g))*dΩ)
# weak_res(j,θ,5000,0)

writevtk(Ω,"./tmp-results/minvsdg",nsubcells=10,cellfields=["uh"=>uh,"uh_dg"=>uh_dg,"g"=>g, "errormin"=>errormin, "error_dg"=>error_dg])
# results how for adaptivity both h,p would be required to capture
# and be ready to capture complex interfaces so cell-wise NNs could help
# we need to write the polynomial as a NN, Qₖ that are being used in DG here.
# then would have to enforce the boundary conditions weakly, before that
# we can do the Deep Ritz with only single NN over the whole domain
