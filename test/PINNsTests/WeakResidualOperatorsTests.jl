# module WeakResidualOperatorsTests

using Mabla
using Gridap
using Flux
using Zygote

# setting up the DiscreteModel of the domain and the quadratures
domain = (0,1,0,1)
partition = (2,2)
model = CartesianDiscreteModel(domain,partition)

refnn = f64(Flux.Chain(Flux.Dense(2,3,tanh),Flux.Dense(3,1)))
refnnfunc(x) = sum(refnn(get_array(x)))

nnparammap = FluxNNParamMap(refnn)
cell_refnne = ReferenceNNE(model,nnparammap)
N = NNSpace(model,cell_refnne)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)

reffe=ReferenceFE(lagrangian,Float64,1)
V=FESpace(model,reffe,conformity=:L2)

n_Λ = get_normal_vector(Λ)
dΛ = Measure(Λ,4)


a_Λ(u,v) = ∫(mean(∇(v))⋅jump(u*n_Λ))dΛ

op=WeakResidualOperator(a_Λ,N,V)
θ = rand(num_free_dofs(N))

uh = FEFunction(N, θ)
a_Λ(uh,uh)

get_fe_basis(operator.testspace)

op(θ)

function j(θ)
  r = op(θ)
  r ⋅ r
end

# end
