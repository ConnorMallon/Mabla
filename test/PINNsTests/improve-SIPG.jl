using Mabla, Gridap, Flux, Optimisers, ForwardDiff, ReverseDiff, FillArrays
using Zygote, FiniteDifferences, LinearAlgebra, BenchmarkTools, Combinatorics
using ParameterSchedulers, Optim, DiffResults
using Gridap: mean

# for understanding
# domain = (0.,1.,0.,1.)
# partition = (3,1)

domain = (-1.,1.,-1.,1.)
partition = (3,3)

model = CartesianDiscreteModel(domain,partition)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)
Γ = BoundaryTriangulation(model)

dΩ = Measure(Ω,50)
dΛ = Measure(Λ,50)
dΓ = Measure(Γ,50)

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

order = 2
reffe = ReferenceFE(lagrangian,Float64,order)
V = FESpace(model,reffe,conformity=:L2)

n = num_free_dofs(V)
uh = FEFunction(V,rand(n))

cpΛ = get_cell_points(dΛ)
cpΛ.cell_phys_point
uh.plus(cpΛ)
uh.minus(cpΛ)

dv = get_fe_basis(V)
dv.plus(cpΛ)
dv.minus(cpΛ)
mean(dv)(cpΛ)

# looking at the first interface, cell 1 and cell 2 have 4 basis functions each
# plus side of the interface corresponds to the boundary of the cell with lower
# cell id, and minus the higher cell id cell

# since of the 1st cell's basis functions the plus side is its own cell
# it has value , but for the 2nd cell the plus side of interface doesn't
# belong to the cell and since basis have support only at the cell the value
# is not defined

jump(dv*n_Λ)(cpΛ)

(dv*∇(uh)⋅n_Λ).plus(cpΛ)
jump(dv*∇(uh)⋅n_Λ)(cpΛ)

γ = 10*order*(order+1)*2
τ = γ
hΛ = CellField(get_array(∫(1.0)dΛ),Λ)
hΓ = CellField(get_array(∫(1.0)dΓ),Γ)

f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
g(x) = sin(π*x[1])*sin(π*x[2])

# test variant>
# a_Ω(u,v) = ∫( ∇(v)⊙∇(u) )dΩ
# a_Λ(u,v) = ∫( - jump(v*∇(u)⋅n_Λ)
#               + (τ/hΛ)*mean(v)*jump(∇(u)⋅n_Λ)
#               + (γ/hΛ)*mean(v)*jump(u) )dΛ
# a_Γ(u,v) = ∫( - v*(∇(u)⋅n_Γ) + (γ/hΓ)*v*u )dΓ

# a(u,v) = a_Ω(u,v) + a_Γ(u,v) + a_Λ(u,v)

l_Ω(v) = ∫( v*f )dΩ
l_Γ(v) = ∫((γ/hΓ)*v*g )dΓ
l(v) = l_Ω(v) + l_Γ(v)

τ = 1.0

# SIPG / NIPG / IIPG
a_Ω(u,v) = ∫( ∇(v)⊙∇(u) )dΩ
a_Λ(u,v) = ∫( - jump(v*n_Λ)⊙mean(∇(u))
              - τ*mean(∇(v))⊙jump(u*n_Λ)
              + (γ/hΛ)*jump(v*n_Λ)⊙jump(u*n_Λ) )dΛ
a_Γ(u,v) = ∫( - v*(∇(u)⋅n_Γ) - τ*(∇(v)⋅n_Γ)*u + (γ/hΓ)*v*u )dΓ

a(u,v) = a_Ω(u,v) + a_Γ(u,v) + a_Λ(u,v)

r(u,v) = a(u,v) - l(v)

# cell-wise NNs

refnn = buildFluxNN(model,[5,5],[tanh,tanh],1,Float64)
_θ,_ = Optimisers.destructure(refnn)

nnparammap = FluxNNParamMap(refnn)
cell_refnne = ReferenceNNE(model,nnparammap)
N = NNSpace(model,cell_refnne)

nfree = num_free_dofs(N)

# op = WeakResidualOperator(r,V,V)
op = WeakResidualOperator(r,N,V)
# num_free_per_cell = n÷num_cells(model)
# _θ = rand(num_free_per_cell)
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

@btime ReverseDiff.gradient(j,θ)

grad_result = DiffResults.GradientResult(θ)
j_tape = ReverseDiff.GradientTape(j, θ)
compiled_j_tape = ReverseDiff.compile(j_tape)
@btime ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)

function weak_res(
  j,θ,
  num_lbfgs,
  num_adam=0,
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

U = V
opDG = AffineFEOperator(a, l, U, V)
uh_dg = solve(opDG)
sum(∫((uh_dg - g)*(uh_dg - g))*dΩ)

function learn_fe_sol(θ)
  uh = FEFunction(N,θ)
  sum(∫((uh - uh_dg)*(uh - uh_dg))*dΩ)
end

function optimize!(
  j,θ,
  num_lbfgs,
  num_adam=0,
  adam_start=0.2)

  num_epochs = num_adam # = 300
  opt = ParameterSchedulers.Scheduler(Step(λ = adam_start, γ = 0.5, step_sizes = [125,175]), Flux.ADAM())

  grad_result = DiffResults.GradientResult(θ)
  j_tape = ReverseDiff.GradientTape(j, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)
  # ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)

  history_ener = zeros(Float64, num_epochs + 1)

  for i in 1:num_epochs
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    grad = DiffResults.gradient(grad_result)
    history_ener[i] = DiffResults.value(grad_result)
    println("loss at epoch (", i-1, "): ", history_ener[i])
    Flux.Optimise.update!(opt, θ, grad)
  end
  history_ener[num_epochs+1] = j(θ)
  println("loss at epoch (", num_epochs, "): ", history_ener[num_epochs+1])

  # LBFGS iterations

  # G = similar(θ)
  function g!(G,θ)
    ReverseDiff.gradient!(G, compiled_j_tape, θ)
  end

  res = Optim.optimize(j, g!, θ, LBFGS(), Optim.Options(iterations = num_lbfgs, show_trace = true, store_trace = true))

  θ .= Optim.minimizer(res) # or else final θ is not updated

  history_ener = [history_ener..., [iteration.value for iteration in Optim.trace(res)]...]
  return res,history_ener
end

optimize!(learn_fe_sol,θ,1000)

optim_res, history = weak_res(j,θ,10000)
uh = FEFunction(N,θ)
sum(∫((uh - g)*(uh - g))*dΩ)
error = uh - g

writevtk(Ω,"results",nsubcells=10,cellfields=["uh"=>uh,"uh_dg"=>uh_dg,"g"=>g, "error"=>error])

# distributed optimization would be crucial here
# we can try to stop optimizing the cells which have reached reasonable
# accuracy
# residual vector already divides the contributions dof wise so we can
# just sum for a particular cell
