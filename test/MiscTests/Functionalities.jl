using Mabla
using Gridap
using FillArrays
using Flux
using Random
using Test
using LinearAlgebra
using Optim
using Plots

function DeepNitsche(
  n::Int,
  degree::Int,
  width::Int,
  depth::Int,
  seed::Int,
  max_iters::Int,
  β::Float64,
  s::Float64,
  opt::M) where M

  model = CartesianDiscreteModel((0,1,0,1),(n,n))
  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γ = BoundaryTriangulation(model)
  dΓ = Measure(Γ,degree)
  n̂ = get_normal_vector(Γ)

  refnn = buildFFNN(model,FluxJLNN(),Fill(width,depth),1,Fill(tanh,depth),T=Float64,random_seed=seed)

  nnpair = DestructuredNN(refnn)
  θ = deepcopy(get_params(nnpair))

  𝓝 = SingleFieldGlobalNNSpace(nnpair, Ω)

  f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
  g(x) = sin(π*x[1])*sin(π*x[2])

  h(x) = x^2
  function energy(u)
    ∇u = ∇(u)
    res_Ω = 0.5*∇u⋅∇u - f*u
    res_F = (g - u)*∇u⋅n̂
    res_Γ = g - u
    h(sum(∫(res_Ω)*dΩ) + sum(∫(β*res_Γ*res_Γ + s*res_F)*dΓ))
  end

  opt_solver = GenericOptimizer(opt)
  prob = OptimizationProblem(energy,𝓝)
  grad = GradientFunction(prob,θ,ReverseDiffJL(compile=true))
  options = OptimizationOptions(max_epochs=max_iters)
  res = optimize!(prob,grad,θ,opt_solver,options)
  res,𝓝,Ω
end

"""
  PINNs with Gauss quadrature over a partition of the domain
"""
function PINN(
  n::Int,
  degree::Int,
  width::Int,
  depth::Int,
  seed::Int,
  max_iters::Int,
  β::Float64,
  opt::M) where M

  model = CartesianDiscreteModel((0,1,0,1),(n,n))
  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γ = BoundaryTriangulation(model)
  dΓ = Measure(Γ,degree)

  refnn = buildFFNN(model,FluxJLNN(),Fill(width,depth),1,Fill(tanh,depth),T=Float64,random_seed=seed)

  nnpair = DestructuredNN(refnn)
  θ = deepcopy(get_params(nnpair))

  𝓝 = SingleFieldGlobalNNSpace(nnpair, Ω)

  f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
  g(x) = sin(π*x[1])*sin(π*x[2])

  function strong_res(u)
    res_Ω = Δ(u) + f
    res_Γ = u - g
    sqrt(sum(∫(res_Ω*res_Ω)*dΩ) + β*sum(∫(res_Γ*res_Γ)*dΓ))
  end

  opt_solver = GenericOptimizer(opt)
  prob = OptimizationProblem(strong_res,𝓝)
  grad = GradientFunction(prob,θ,ReverseDiffJL(compile=true))
  options = OptimizationOptions(max_epochs=max_iters)
  res = optimize!(prob,grad,θ,opt_solver,options)
  res,𝓝,Ω
end

"""
  Generic VPINN with conforming FE test basis and Gauss quadrature
"""
function VPINN_weak(
  n::Int,
  order::Int,
  degree::Int,
  width::Int,
  depth::Int,
  seed::Int,
  max_iters::Int,
  β::Float64,
  s::Float64,
  p::Float64,
  opt::M) where M

  model = CartesianDiscreteModel((0,1,0,1),(n,n))
  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γ = BoundaryTriangulation(model)
  dΓ = Measure(Γ,degree)
  n̂ = get_normal_vector(Γ)

  refnn = buildFFNN(model,FluxJLNN(),Fill(width,depth),1,Fill(tanh,depth),T=Float64,random_seed=seed)

  nnpair = DestructuredNN(refnn)
  θ = deepcopy(get_params(nnpair))

  𝓝 = SingleFieldGlobalNNSpace(nnpair, Ω)

  f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
  g(x) = sin(π*x[1])*sin(π*x[2])

  reffe = ReferenceFE(lagrangian,Float64,order)
  V = TestFESpace(model,reffe,conformity=:H1)




  function weak_res(uh, vh)
    wres_Ω = ∫(∇(uh)⋅∇(vh))*dΩ - ∫(f*vh)*dΩ
    wres_F = ∫(vh*∇(uh)⋅n̂)*dΓ + ∫(s*(uh - g)*∇(vh)⋅n̂)*dΓ
    wres_Γ = ∫(β*(uh - g)*vh)*dΓ
    wres = wres_Ω - wres_F + wres_Γ
    wres
  end

  function loss(uh)
    op = WeakResidualOperator(weak_res,𝓝,V)

  end


  opt_solver = GenericOptimizer(opt)
  prob = OptimizationProblem(opt_solver,p)
  grad = GradientFunction(prob,θ,ReverseDiffJL(compile=true))
  options = OptimizationOptions(max_epochs=max_iters)
  res = optimize!(prob,grad,θ,opt,options)
  res,𝓝,Ω
end

function VPINN_soft(
  n::Int,
  order::Int,
  degree::Int,
  width::Int,
  depth::Int,
  seed::Int,
  max_iters::Int,
  β::Float64,
  s::Float64,
  p::Float64,
  opt::M) where M

  model = CartesianDiscreteModel((0,1,0,1),(n,n))
  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γ = BoundaryTriangulation(model)
  dΓ = Measure(Γ,degree)
  n̂ = get_normal_vector(Γ)

  refnn = buildFFNN(model,FluxJLNN(),Fill(width,depth),1,Fill(tanh,depth),T=Float64,random_seed=seed)

  nnpair = DestructuredNN(refnn)
  θ = deepcopy(get_params(nnpair))

  𝓝 = SingleFieldGlobalNNSpace(nnpair, Ω)

  f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
  g(x) = sin(π*x[1])*sin(π*x[2])

  reffe = ReferenceFE(lagrangian,Float64,order)
  V = TestFESpace(model,reffe,conformity=:H1,dirichlet_tags="boundary")

  function weak_res(uh, vh)
    wres_Ω = ∫(∇(uh)⋅∇(vh))*dΩ - ∫(f*vh)*dΩ
    wres_F = ∫(s*(vh*∇(uh)⋅n̂))*dΓ
    wres = wres_Ω - wres_F
    wres
  end

  function diri_res(uh)
    err = uh - g
    sqrt(sum(∫((err*err)*dΓ)))
  end

  op = HybridWeakStrongResidualOperator(weak_res,diri_res,𝓝,V)
  opt_solver = GenericOptimizer(opt)
  prob = OptimizationProblem(op,β,p)
  grad = GradientFunction(prob,θ,ReverseDiffJL(compile=true))
  options = OptimizationOptions(max_epochs=max_iters)
  res = optimize!(prob,grad,θ,opt_solver,options)
  res,𝓝,Ω
end

"""
Not complete yet! Have to read through hpVPINNs paper once, possibly
we can propose some changes here!
"""
function hpVPINNs(
  n::Int,
  order::Int,
  degree::Int,
  width::Int,
  depth::Int,
  seed::Int,
  max_iters::Int,
  λ::Float64,
  s::Float64,
  p::Float64,
  opt::M) where M

  model = CartesianDiscreteModel((0,1,0,1),(n,n))
  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γ = BoundaryTriangulation(model)
  dΓ = Measure(Γ,degree)
  n̂ = get_normal_vector(Γ)

  refnn = buildFFNN(model,FluxJLNN(),Fill(width,depth),1,Fill(tanh,depth),T=Float64,random_seed=seed)

  nnpair = DestructuredNN(refnn)
  θ = deepcopy(get_params(nnpair))

  𝓝 = SingleFieldGlobalNNSpace(nnpair, Ω)

  f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
  g(x) = sin(π*x[1])*sin(π*x[2])

  reffe = ReferenceFE(lagrangian,Float64,order)
  V = TestFESpace(model,reffe,conformity=:L2)

  function weak_res(uh, vh)
    wres_Ω = ∫(∇(uh)⋅∇(vh))*dΩ - ∫(f*vh)*dΩ
    wres_F = ∫(vh*∇(uh)⋅n̂)*dΓ + ∫(s*uh*∇(vh)⋅n̂)*dΓ
    wres_Γ = ∫(λ*(uh - g)*vh)*dΓ
    wres = wres_Ω - wres_F + wres_Γ
    wres
  end

  op = WeakResidualOperator(weak_res,𝓝,V)
  opt = GenericOptimizer(opt)
  prob = OptimizationProblem(op,θ,p)
  grad = GradientFunction(prob,ReverseDiffJL(compile=true))
  options = OptimizationOptions(max_epochs=max_iters)
  res = optimize!(prob,grad,opt,options)
  res,𝓝,Ω
end

res = PINN(3,5,10,2,123,200,10.0,LBFGS())
# res = PINN(3,5,10,2,123,200,10.0,BFGS())
# res = PINN(3,5,10,2,123,200,10.0,ADAM(0.01))

res = VPINN_weak(5,1,5,10,2,123,3000,100.0,1.0,2.0,BFGS())

res_dr = DeepNitsche(5,6,10,2,123,2000,100.0,0.0,BFGS())
res_dn = DeepNitsche(5,6,10,2,123,2000,100.0,1.0,BFGS())

res1 = res_dr[1]
res2 = res_dn[1]

function symlog(y, C)
  return sign.(y) .* (log10.(1 .+ abs.(y) / (10^C)))
end

function invsymlog(y, C)
  return sign.(y) .* 10^C .* (-1 .+ 10 .^ (abs.(y)))
end

# C = ceil(minimum(log10.(abs.(y))))
C = 0.3
y1 = symlog(res1.history_f, C)
y2 = symlog(res2.history_f, C)
x1 = log10.(res1.history_iter)
x2 = log10.(res2.history_iter)

plot(x1, y1, label="DR")
plot!(x2, y2, label="DN")

# does restarting BFGS have any effect?

# verify if things are working as expected using Optim or Flux directly
# also have function approximation with and without test basis driver
# and next also have hpVPINN driver
# next XPINN driver
# and our dG drivers as well
# need to have experimentation package ready to submit on clusters
# implement methods to handle Newton optimizer
# have tests ready to test all the functionalities
# I think we need to different callback trace for 1st and 2nd order optimizers
# and also result - the result can include hessian details
# we can also have the option extended_trace, to include gradient and hessian
# add space and trian to the optimization result or output
# basically the components required for reconstruct uh from θ, probably
# should be outside the res of the optimization problem
# probably we can start with ADAM and then shift to BFGS, since is
# BFGS can be very slow
# writing a simpler neural network to a denser and wider NN so that we
# can start with the simpler one initially
# Flux.Dense is type unstable, which is propagating
# Need to add space for regularization terms in Loss functions
# in turn this requires space in the optimization problem, a new method
# regularization is definitely an additional term as for example exact solution
# cannot be evaluated since it doesn't have any parameters
# removing theta from optimization prob definition, because we want to use
# the prob with a new optimizer
