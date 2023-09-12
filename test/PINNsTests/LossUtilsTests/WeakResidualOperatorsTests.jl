using Mabla
using Gridap
using FillArrays
using BenchmarkTools

n = 10
degree = 5
width = 10
depth = 2
seed = 123
p = 2
β = 100.0
s = 1.0

# VPINN (global H^1 conforming test space) with weak imposition of boundary

model = CartesianDiscreteModel((0,1,0,1),(n,n))
Ω = Triangulation(model)
dΩ = Measure(Ω,degree)
Γ = BoundaryTriangulation(model)
dΓ = Measure(Γ,degree)
n̂ = get_normal_vector(Γ)

reffe = ReferenceFE(lagrangian,Float64,p)
V = TestFESpace(model,reffe,conformity=:H1) # non-zero support on the boundary

refnn = buildFFNN(model,FluxJLNN(),Fill(width,depth),1,Fill(tanh,depth),T=Float64,random_seed=seed)

dsnn = DestructuredNN(refnn)
θ = deepcopy(get_params(dsnn))

∂ₓ = ForwardDiffJL(dsnn.in_dim)
nnparammap = FluxNNParamMap(dsnn, ∂ₓ)
𝓝 = SingleFieldGlobalNNSpace(nnparammap,Ω)

f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
g(x) = sin(π*x[1])*sin(π*x[2])

function weak_res(uh, vh)
  wres_Ω = ∫(∇(uh)⋅∇(vh))*dΩ - ∫(f*vh)*dΩ
  wres_F = ∫(vh*∇(uh)⋅n̂)*dΓ + ∫(s*(uh - g)*∇(vh)⋅n̂)*dΓ
  wres_Γ = ∫(β*(uh - g)*vh)*dΓ
  wres = wres_Ω - wres_F + wres_Γ
  wres
end

function weak_res_opt(uh, vh)
  ∇uh = ∇(uh)
  ∇vh = ∇(vh)
  wres_Ω = ∫(∇uh⋅∇vh)*dΩ - ∫(f*vh)*dΩ
  wres_F = ∫(vh*∇uh⋅n̂)*dΓ + ∫(s*(uh - g)*∇vh⋅n̂)*dΓ
  wres_Γ = ∫(β*(uh - g)*vh)*dΓ
  wres = wres_Ω - wres_F + wres_Γ
  wres
end

op = WeakResidualOperator(weak_res,𝓝,V)
op_opt = WeakResidualOperator(weak_res_opt,𝓝,V)

uh = NNFunction(𝓝,θ)

@assert op(uh) == op(θ)

U = TrialFESpace(V)
c = rand(num_free_dofs(U))
uh_fe = FEFunction(U,c)

@btime op(uh) # takes whopping ~4.7 ms
@btime op_opt(uh)

op_fe = WeakResidualOperator(weak_res,U,V)
@assert op_fe(uh_fe) == op_fe(c)

@btime op_fe(uh_fe) # also a whopping ~4.3 ms

# The amount of time taken here is because of weak_res calculation
# we have an opportunity to have several computations done before hand
# especially vh related ones - ∇(dv) can be computed eagerly since
# most of the time unless we have adaptivity this stays fixed.
# integration is another issue, the maps from reference to physical may
# be time consuming here.

# possibly define the test space in physical domain eagerly and apply grad
# eagerly might help (along with quadrature defined in physical space)
