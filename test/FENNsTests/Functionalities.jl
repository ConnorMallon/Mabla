using Mabla
using Gridap
using FillArrays
using Flux
using Random
using Test
using LinearAlgebra
using Optim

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
  λ::Float64,
  opt::M) where M

  model = CartesianDiscreteModel((0,1,0,1),(n,n))
  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γ = BoundaryTriangulation(model)
  dΓ = Measure(Γ,degree)

  refnn = buildFFNN(model,FluxFFNN,Fill(width,depth),Fill(tanh,depth),1,Float64,random_seed=seed)

  nnpair = NNModelParamsPair(refnn)
  θ = deepcopy(get_params(nnpair))

  𝓝 = SingleFieldGlobalNNSpace(nnpair, Ω)

  f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
  u(x) = sin(π*x[1])*sin(π*x[2])

  function strong_res(cf::CellField)
    res_Ω = Δ(cf) + f
    res_Γ = cf - u
    sqrt(sum(∫(res_Ω*res_Ω)*dΩ) + λ*sum(∫(res_Γ*res_Γ)*dΓ))
  end

  opt = GenericOptimizer(opt)
  prob = OptimizationProblem(strong_res,𝓝,θ)
  grad = GradientFunction(prob,ReverseDiffJL(compile=true))
  options = OptimizationOptions(max_epochs=max_iters)
  res = optimize!(prob,grad,opt,options)
  res,𝓝,Ω
end

"""
  Generic VPINN with conforming FE test basis and Gauss quadrature
"""
function VPINN(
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

  refnn = buildFFNN(model,FluxFFNN,Fill(width,depth),Fill(tanh,depth),1,Float64,random_seed=seed)

  nnpair = NNModelParamsPair(refnn)
  θ = deepcopy(get_params(nnpair))

  𝓝 = SingleFieldGlobalNNSpace(nnpair, Ω)

  f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
  u(x) = sin(π*x[1])*sin(π*x[2])

  reffe = ReferenceFE(lagrangian,Float64,order)
  V = TestFESpace(model,reffe,conformity=:H1)

  function weak_res(uh, vh)
    wres_Ω = ∫(∇(uh)⋅∇(vh))*dΩ - ∫(f*vh)*dΩ
    wres_F = ∫(vh*∇(uh)⋅n̂)*dΓ + ∫(s*uh*∇(vh)⋅n̂)*dΓ
    wres_Γ = ∫(λ*(uh -u)*vh)*dΓ
    wres = wres_Ω - wres_F + wres_Γ
    wres
  end

  op = WeakResidualOperator(weak_res,𝓝,V)
  opt = GenericOptimizer(opt)
  prob = OptimizationProblem(op,θ)
  grad = GradientFunction(prob,ReverseDiffJL(compile=true))
  options = OptimizationOptions(max_epochs=max_iters)
  res = optimize!(prob,grad,opt,options)
  res,𝓝,Ω
end

# res = PINN(3,5,10,2,123,100,10.0,BFGS())

res = VPINN(3,1,5,10,2,123,100,10.0,1.0,2.0,BFGS())

# verify if things are working as expected using Optim or Flux directly
# also have function approximation with and without test basis driver
# and next also have hpVPINN driver
# next XPINN driver
# and our dG drivers as well
