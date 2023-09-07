# have to also test MonteCarlo, even if tanh based NNs are smooth the
# residual when approximating a discontinuous solution would be discontinuous
# which cannot be handled by usual polynomial based quadratures

using Gridap, Flux, Optimisers, ForwardDiff, ReverseDiff, FillArrays
using FiniteDifferences, LinearAlgebra, BenchmarkTools

# setting up the DiscreteModel of the domain and the quadratures
domain = (0.,2.)
partition = (3,)
model = CartesianDiscreteModel(domain,partition)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)
Γ = BoundaryTriangulation(model)

dΩ = Measure(Ω,200)
dΛ = Measure(Λ,30)
dΓ = Measure(Γ,30)

# neural network to construct reference NN elements and NNParamMaps
# refnn = f64(Flux.Chain(Flux.Dense(2,3,tanh),Flux.Dense(3,3,tanh),Flux.Dense(3,1)))
refnn = f64(Flux.Chain(Flux.Dense(1,3,tanh),Flux.Dense(3,1)))
refnnfunc(x) = sum(refnn(get_array(x)))

nnparammap = FluxNNParamMap(refnn)
cell_refnne = ReferenceNNE(model,nnparammap)
N = NNSpace(model,cell_refnne)

nfree = num_free_dofs(N)
uhcf = CellWiseNNFunction(N,rand(nfree))
uh = Gridap.FESpaces.FEFunction(N,rand(nfree))

θ,_ = Optimisers.destructure(refnn)
repeatθ = repeat(θ,num_cells(model))
uhcf = CellWiseNNFunction(N,repeatθ)
uh = Gridap.FESpaces.FEFunction(N,repeatθ)

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

a_Ω(u,v) = ∫( ∇(v)⊙∇(u) )dΩ

f(x) = π*π*sin(π*x[1])
g(x) = sin(π*x[1])
l_Ω(v) = ∫( v*f )dΩ

order =  2 # have to test this one
L = 1.0
n = 3
h = L / n
γ = 10*order*(order+1)
a_Γ(u,v) = ∫( - v*(∇(u)⋅n_Γ) - (∇(v)⋅n_Γ)*u + (γ/h)*v*u )dΓ
l_Γ(v)   = ∫(                - (∇(v)⋅n_Γ)*g + (γ/h)*v*g )dΓ

a_Λ(u,v) = ∫( - jump(v*n_Λ)⊙Gridap.mean(∇(u))
              - Gridap.mean(∇(v))⊙jump(u*n_Λ)
              + (γ/h)*jump(v*n_Λ)⊙jump(u*n_Λ) )dΛ

a_dg(u,v) = a_Ω(u,v) + a_Γ(u,v) + a_Λ(u,v)
l(v) = l_Ω(v) + l_Γ(v)

reffe = ReferenceFE(lagrangian,Float64,5)
V = TestFESpace(model,reffe,conformity=:L2)

U = V
op = AffineFEOperator(a_dg, l, U, V)
uh_dg = solve(op)

sum(∫(uh_dg - g)*dΩ)

ener(uh) = 0.5*a_dg(uh,uh) - l(uh)
ener_val(uh) = sum(ener(uh))

function ener_opt(θ)
  uh = Gridap.FESpaces.FEFunction(N,θ)
  ener_val(uh)
end

@time gradforwd = ForwardDiff.gradient(ener_opt,repeatθ)
@time gradfinid = grad(central_fdm(5,1),ener_opt,repeatθ)[1]
norm(gradforwd - gradfinid)
@time gradreved = ReverseDiff.gradient(ener_opt,repeatθ)
norm(gradreved - gradforwd)
@time gridapgrad = assemble_vector(Gridap.gradient(ener,uh),N)
norm(gridapgrad - gradforwd)

# function f(x)
#   if x[1] < 1.0/3
#     return 0.0
#   elseif x[1] > 2.0/3
#     return 0.0
#   else
#     return 1.0
#   end
# end

function f(x)
  if x[1] <= 1.0/3
    return 3.0*x[1]*(2.0-3.0*x[1])
  elseif 1.0/3 < x[1] < 0.7
    return 36*(x[1] - 0.5)^2
  elseif 0.7 <= x[1] < 1.5
    return 0.0
  else
    return x[1] - 1.5
  end
end

function L2loss(uh)
  tmp = uh - f
  ∫(tmp*tmp)*dΩ
end

# loss has no boundary terms and no interface terms as well

function func_approx(uh)
  θ = uh.free_values
  grad_result = similar(θ)

  num_epochs = 1000 # 1500
  # opt = Flux.Optimise.ADAM(0.003) # doesn't work with Optimise.ADAM
  opt = ParameterSchedulers.Scheduler(Step(λ = 0.2, γ = 0.5, step_sizes = [500,500,]), Flux.ADAM())

  history_loss = zeros(Float64, num_epochs + 1)

  function gridap_gradient!(grad_result, uh)
    Gridap.FESpaces.assemble_vector!(Gridap.gradient(L2loss,uh),grad_result,N)
  end

  for i in 1:num_epochs
    gridap_gradient!(grad_result, uh)
    history_loss[i] = sum(L2loss(uh))
    println("loss at epoch (", i-1, "): ", history_loss[i])
    Flux.Optimise.update!(opt, θ, grad_result)
    update_cellfield!(uh,θ)
  end
  history_loss[num_epochs+1] = sum(L2loss(uh))
  println("loss at epoch (", num_epochs, "): ", history_loss[num_epochs+1])

  function g!(G,θ)
    update_cellfield!(uh,θ)
    gridap_gradient!(G,uh)
  end

  function L2loss_opt(θ)
    update_cellfield!(uh,θ)
    sum(L2loss(uh))
  end

  res = Optim.optimize(L2loss_opt, g!, θ, LBFGS(), Optim.Options(iterations = 500, show_trace = true, store_trace = true))

  update_cellfield!(uh,θ)

  history_loss = [history_loss..., [iteration.value for iteration in Optim.trace(res)]...]

  return history_loss,res
end

@time history,res = func_approx(uh)
err = uh - f

writevtk(Ω,"results",nsubcells=10,cellfields=["uh"=>uh,"g"=>g, "error"=>err])

uhfunc(x) = uh(Point(x))

pltmesh = domain[1]:0.001:domain[2]
plot(pltmesh,uhfunc)
plot!(pltmesh,f)
# when does the optimization process start to overfit?

finterp = interpolate_everywhere(f,V)
finterpfunc(x) = finterp(Point(x))

plot!(pltmesh,finterpfunc)
# adaptive approximation with a coarser mesh, without local adaptivity of mesh
# oscillations in the solution effect if initialization, reproducability if
# optimization has stochasticity involved.
# repeat ADAM+LBFGS combi cycles - ADAM doesn't seem to overfitting but LBFGS
# is trying to overfit
# our aim is to approximate piecewise smooth functions

# Gridap.jacobian with Skeleton terms has long compilation terms
# additionally is almost 100 times slower than just the Ω terms

jac = Gridap.jacobian(t,uh)
