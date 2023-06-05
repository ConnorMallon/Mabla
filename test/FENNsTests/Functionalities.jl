using Mabla
using Gridap
using FillArrays
using Flux
using Random
using Test
using LinearAlgebra

model = CartesianDiscreteModel((0,1,0,1),(5,5))
Ω = Triangulation(model)
dΩ = Measure(Ω,10)

refnn = buildFFNN(model,FluxFFNN,[10,10],Fill(tanh,2),1,Float64,random_seed=123)

θ,_ = Flux.destructure(refnn)

N = num_free_dofs(𝓝)

𝓝 = SingleFieldGlobalNNSpace(refnn, Ω)

# gnncf = 𝓝(rand(N))
# gnncf = 𝓝(zeros(N))
gnncf = 𝓝(θ)

f(x) = sin(norm(x))

nnfunc = ScalarValuedNNFunction(refnn)
basicnncf = CellField(nnfunc,Ω,PhysicalDomain())

function strong_res(cf::CellField)
  res = Δ(cf) + f
  sqrt(sum(∫(res*res)*dΩ))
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
