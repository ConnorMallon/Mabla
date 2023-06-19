using Mabla
using Gridap
using FillArrays
using Flux
using Random
using Test
using LinearAlgebra
using Optim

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
  res
end

res = PINN(3,5,10,2,123,100,10.0,ADAM())
