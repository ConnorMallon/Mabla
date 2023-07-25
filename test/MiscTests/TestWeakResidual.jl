using Mabla
using Gridap
using FillArrays
using Flux
using Random
using Test
using LinearAlgebra
using Optim

model = CartesianDiscreteModel((0,1,0,1),(5,5))
Ω = Triangulation(model)
dΩ = Measure(Ω,5)
Γ = BoundaryTriangulation(model)
dΓ = Measure(Γ,5)

refnn = buildFFNN(model,FluxFFNN,[10,10],Fill(tanh,2),1,Float64,random_seed=123)

nnpair = NNBuildingBlocks(refnn)

θ,_ = Flux.destructure(refnn) # for testing
@test nnpair.ps == θ

𝓝 = SingleFieldGlobalNNSpace(nnpair, Ω)

N = 𝓝.ndofs
gnncf = 𝓝(rand(N))
gnncf = 𝓝(zeros(N))
gnncf = 𝓝(θ)

f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
u(x) = sin(π*x[1])*sin(π*x[2])

nnfunc = ScalarValuedNNFunction(refnn)
basicnncf = CellField(nnfunc,Ω,PhysicalDomain())

function strong_res(cf::CellField)
  res_Ω = Δ(cf) + f
  res_Γ = cf - u
  sqrt(sum(∫(res_Ω*res_Ω)*dΩ) + sum(∫(res_Γ*res_Γ)*dΓ))
end

@show strong_res(gnncf)

function weak_res(u,v)
  ∫(∇(u)⋅∇(v))*dΩ - ∫(f*v)*dΩ
end

order = 1
reffe = ReferenceFE(lagrangian,Float64,order)
V = TestFESpace(model,reffe,conformity=:H1,dirichlet_tags="boundary")
dv = get_fe_basis(V)

wres = weak_res(gnncf, dv)
wresvec = Gridap.FESpaces.assemble_vector(wres,V)
norm(wresvec, 2)

wres_basic = weak_res(basicnncf, dv)
wresvec_basic = Gridap.FESpaces.assemble_vector(wres,V)
norm(wresvec_basic, 2)
# good to have an assemble_vector_norm to take save memory!
