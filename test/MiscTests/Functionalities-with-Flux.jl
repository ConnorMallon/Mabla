using Mabla
using Gridap
using FillArrays
using Flux
using Random
using Test
using LinearAlgebra
using Optim
using Plots

n = 10
degree = 5
width = 10
depth = 2
seed = 123
max_iters = 100
β = 100.0
s = 1.0
opt = BFGS()

model = CartesianDiscreteModel((0,1,0,1),(n,n))
Ω = Triangulation(model)
dΩ = Measure(Ω,degree)
Γ = BoundaryTriangulation(model)
dΓ = Measure(Γ,degree)
n̂ = get_normal_vector(Γ)

refnn = buildFFNN(model,FluxJLNN(),Fill(width,depth),1,Fill(tanh,depth),T=Float64,random_seed=seed)

dsnn = DestructuredNN(refnn)
θ = deepcopy(get_params(dsnn))

∂ₓ = ForwardDiffJL(dsnn.in_dim)
nnparammap = FluxNNParamMap(dsnn, ∂ₓ)
𝓝 = SingleFieldGlobalNNSpace(nnparammap,Ω)

uh_init = 𝓝(θ)
uh_init(Point(0.1,0.2))
∇(uh_init)(Point(0.1,0.2))

sum(∫(∇(uh_init)⋅∇(uh_init))*dΩ)

# cell_refnne = ReferenceNNE(model,nnparammap)
# 𝓝 = NNSpace(model,cell_refnne)
# θ = repeat(θ,num_cells(Ω))
# uh_init = 𝓝(θ)

f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
g(x) = sin(π*x[1])*sin(π*x[2])

function energy(u)
  ∇u = ∇(u)
  res_Ω = 0.5*∇u⋅∇u - f*u
  res_F = (g - u)*∇u⋅n̂
  res_Γ = g - u
  sum(∫(res_Ω)*dΩ) + sum(∫(β*res_Γ*res_Γ + s*res_F)*dΓ) + 10.0*sum(abs2, u.free_values)
end

opt_solver = GenericOptimizer(opt)
prob = OptimizationProblem(energy,𝓝)
grad = GradientFunction(prob,θ,ReverseDiffJL(compile=true))
options = OptimizationOptions(max_epochs=20)
res = optimize!(prob,grad,θ,opt_solver,options)

uh = 𝓝(minimizer(res))
g(x,y) = sin(π*x)*sin(π*y)
uhfunc(x) = uh(Point(x))
N = 101
x = range(0,1,N)
y = range(0,1,N)
uhfunc(x,y) = uh(Point(x,y))
show(surface(x,y,uhfunc))
e(x,y) = uhfunc(x,y) - g(x,y)
show(surface(x,y,e))

# is there is difference between restarting BFGS vs continuing the iterations
