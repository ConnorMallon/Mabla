# Solve the single NN Deep Ritz approaches and have convergence tests
# first we focus on Dirichlet boundary conditions
# can check with cracked domain problem from Deep Ritz and then
# we can also construct an elliptic PDE with a discontinuous coefficient
# such that the solution is discontinuous and then compare all procedures
# we focus only on low dimension problems like 3 or 4 dimensions, as cell-wise
# NN requires partitioning of the domain, which gets computationally expensive
# in higher dimensions

using Mabla, Gridap, Flux, Optimisers, ForwardDiff, ReverseDiff, FillArrays
using Zygote, FiniteDifferences, LinearAlgebra, BenchmarkTools, Combinatorics
using ParameterSchedulers, Optim, DiffResults, StaticArrays
using Gridap: mean, jump
using GridapGmsh

# simpler case
domain = (-1.0, 1.0, -1.0, 1.0)
partition = (10, 10)
model = CartesianDiscreteModel(domain, partition)
# also check when simplexified if MC over triangles is working
# extension for higher-dimension simplices would be good to have
# currently points are mapped from a single reference domain points
# so the randomness is only inside the reference cell, which is mapped
# to the physical cells, we can also have randomness over all the cells
# to have randomness over all the cells we ll need to store the quadrature
# for all the cells

# cracked domain problem

function get_polar(p::Point{2})
  r = norm(p)
  θ = atan(p[2], p[1])
  r, θ
end

# exact solution
f(x) = 0
function g(x)
  r, θ = get_polar(x)
  sqrt(r) * sin(abs(θ) / 2) # because atan(y,x) outputs [-\pi,\pi]
end

# is the cell with only its vertex on the boundary also a Dirichlet cell?

model = GmshDiscreteModel("./test/PINNsTests/gmsh-files/cracked-domain.msh")
num_cells(model)
order = 2 # 1
reffe = ReferenceFE(lagrangian, Float64, order)
V = TestFESpace(model, reffe, dirichlet_tags=["dirichlet_surfaces", "dirichlet_points"],conformity=:L2)
U0 = TrialFESpace(V, g)
Ω = Triangulation(model)
dΩ = Measure(Ω, 2 * order)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)
Γ = BoundaryTriangulation(model)

# Monte Carlo Quadrature
nsamplesΩ = 100
qΩ = Gridap.ReferenceFEs.Quadrature(TRI, montecarlo, nsamplesΩ)
cqΩ = CellQuadrature(Ω, qΩ)
dΩ_mc = Measure(cqΩ)

nsamplesΓ = 20
qΓ = Gridap.ReferenceFEs.Quadrature(SEGMENT, montecarlo, nsamplesΓ)
cqΓ = CellQuadrature(Γ, qΓ)
dΓ_mc = Measure(cqΓ)

nsamplesΛ = 20
qΛ = Gridap.ReferenceFEs.Quadrature(SEGMENT, montecarlo, nsamplesΛ)
cqΛ = CellQuadrature(Λ, qΛ)
dΛ_mc = Measure(cqΛ)

# have to infer the polytope types directly if possible, so that it is not
# necessary to provide any details like QUAD  or SEGMENT
# the above quadrature wouldn't work lets use Monte Carlo with many points

# f(x) = 2 * π * π * sin(π * x[1]) * sin(π * x[2])
# g(x) = sin(π * x[1]) * sin(π * x[2])

# to compare with the FE/DG solution on the same partition of cells

# usual Gaussian quadrature
order = 2
degree = 2*order
dΩ = Measure(Ω,degree)
dΛ = Measure(Λ,degree)
dΓ = Measure(Γ,degree)
# order + 1 doesn't seem to be enough to arrive at a good solution

# reffe = ReferenceFE(lagrangian, Float64, order)
# V = FESpace(model, reffe, conformity=:L2)
# U = V
# V0 = TestFESpace(model, reffe, conformity=:H1)
# U0 = TrialFESpace(V0, g)

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

γ = 10 * order * (order + 1)
hΛ = CellField(get_array(∫(1.0)dΛ), Λ)
hΓ = CellField(get_array(∫(1.0)dΓ), Γ)

a_Ω(u, v) = ∫(∇(v)⋅∇(u))dΩ
a_Ω_mc(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ_mc
a_Λ(u, v) = ∫(-jump(v * n_Λ) ⊙ mean(∇(u))
              - mean(∇(v)) ⊙ jump(u * n_Λ)
              + (γ / hΛ) * jump(v * n_Λ) ⊙ jump(u * n_Λ))dΛ
a_Γ(u, v) = ∫(-v * (∇(u) ⋅ n_Γ) - (∇(v) ⋅ n_Γ) * u + (γ / hΓ) * v * u)dΓ

a_dg(u, v) = a_Ω(u, v) + a_Γ(u, v) + a_Λ(u, v)
a_dr(u, v) = a_Ω(u, v) + a_Γ(u, v)

l_Ω(v) = ∫(v * f)dΩ
l_Ω_mc(v) = ∫(v * f)dΩ_mc
l_Γ(v) = ∫(-(∇(v) ⋅ n_Γ) * g + (γ / hΓ) * v * g)dΓ
l(v) = l_Ω(v) + l_Γ(v)

r_dg(u, v) = a_dg(u, v) - l(v)
β = 500
ener_dg(u) = 0.5 * a_dg(u, u) - l(u) + ∫(β*(u - g) * (u - g)) * dΓ
ener_dg_val(u) = sum(ener_dg(u))

ener_dr(u) = 0.5 * a_Ω_mc(u, u) - l_Ω_mc(u) + ∫(β*(u - g)*(u - g)) * dΓ_mc # Γ_D
ener_dr_val(u) = sum(ener_dr(u))

# no method available for β*∫ and hence also -∫

opdg = AffineFEOperator(a_dg, l, V, V)
uh_dg = solve(opdg)
num_free_dofs(V) # 33 * 6, in triangles its P2 elements
sum(∫((uh_dg - g) * (uh_dg - g)) * dΩ_mc)
sum(∫((uh_dg - g) * (uh_dg - g)) * dΩ)

# for the exact error computation we would need higher degree as
# it won't be a polynomial and also the RHS which is not a polynomial
dΩ = Measure(Ω,10)
dΛ = Measure(Λ,10)
dΓ = Measure(Γ,10)

# adaptive monte carlo like VEGAS - but also for simplices! and integrate
# with Gridap.

sum(∫((uh_dg - g) * (uh_dg - g)) * dΩ)

# approximation by a single NN over the whole domain

nn = buildFluxNN(model,[10,10],[tanh,tanh],1,Float64)
θ,dsnn = Optimisers.destructure(nn)
nnfunc(x) = sum(nn(get_array(x)))
function j(θ)
  nn = dsnn(θ)
  nnfunc(x) = sum(nn(get_array(x)))
  nncf = CellField(nnfunc,Ω,ReferenceDomain())
  ener_dr_val(nncf)
end

# for single NN on a single cell, it is better to use ReverseDiff
# for single NN over a grid Gridap could be better

∇ener_fd = ForwardDiff.gradient(j, θ)
∇ener_rd = ReverseDiff.gradient(j, θ)

norm(∇ener_rd - ∇ener_fd)

grad_result = DiffResults.GradientResult(θ)
j_tape = ReverseDiff.GradientTape(j, θ)
compiled_j_tape = ReverseDiff.compile(j_tape)
ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)

function energy_min(
  j, θ,
  num_lbfgs,
  num_adam,
  adam_start=0.2)

  num_epochs = num_adam # = 300
  opt = ParameterSchedulers.Scheduler(Step(λ=adam_start, γ=0.5, step_sizes=[50,50,100,100]), Flux.ADAM())

  history_ener = zeros(Float64, num_epochs + 1)

  grad_result = DiffResults.GradientResult(θ)
  j_tape = ReverseDiff.GradientTape(j, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)

  for i in 1:num_epochs
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    grad = DiffResults.gradient(grad_result)
    val = DiffResults.value(grad_result)
    history_ener[i] = val
    println("loss at epoch (", i - 1, "): ", history_ener[i])
    Flux.Optimise.update!(opt, θ, grad)
  end
  history_ener[num_epochs+1] = j(θ)
  println("loss at epoch (", num_epochs, "): ", history_ener[num_epochs+1])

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

optim_res, history = energy_min(j, θ, 3000, 300, 0.1)

#optim_res, history = energy_min(j, θ, 1000, 100, 1e-5)

θ .= Optim.minimizer(optim_res)
nn = dsnn(θ)
nnfunc(x) = sum(nn(get_array(x)))
uh = CellField(nnfunc,Ω,ReferenceDomain())

testpart = (40, 40) # the PINN or the Deep Ritz case
testmodel = CartesianDiscreteModel(domain, testpart)
Ωer = Triangulation(testmodel)
dΩer = Measure(Ω, 10)
sum(∫((uh - g) * (uh - g)) * dΩer)
sum(∫((uh_dg - g) * (uh_dg - g)) * dΩer)
errormin = uh - g
error_dg = uh_dg - g
sum(∫((uh - uh_dg) * (uh - uh_dg)) * dΩ_mc)
sum(∫((uh_dg - g) * (uh_dg - g)) * dΩ_mc)
sum(∫((uh - g) * (uh - g)) * dΩ_mc)
# weak_res(j,θ,5000,0)

writevtk(Ω, "./tmp-results/minvsdg", nsubcells=10, cellfields=["uh" => uh, "uh_dg" => uh_dg, "g" => g, "errormin" => errormin, "error_dg" => error_dg])

# −9.86960440109
#=
For using a single NN over an entire domain which is has been
partitioned into sub-domain or cells. The NN has to be in physical
space. Usually we can directly use the NN inside the loss functions
using the Gridap integral and go for the optimization, but this
doesn't may be reuse the cache methods of Gridap.

gradually increasing the β value would be a good idea in an inverse exp decay

# For stochasticity we will have to use TriangulationView probably!
=#
