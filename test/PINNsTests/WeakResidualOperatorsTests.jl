# module WeakResidualOperatorsTests

using Mabla
using Gridap
using Flux
using Zygote
using ForwardDiff
using ReverseDiff
using FiniteDifferences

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
Γ = BoundaryTriangulation(model)
Λ = SkeletonTriangulation(model)

reffe = ReferenceFE(lagrangian,Float64,1)
V = FESpace(model,reffe,conformity=:L2)

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

dΩ = Measure(Ω,4)
dΛ = Measure(Λ,4)
dΓ = Measure(Γ,4)

order = 1
γ = 10*order*(order+1)
hΛ = CellField(get_array(∫(1)dΛ),Λ)
hΓ = CellField(get_array(∫(1)dΓ),Γ)

a_Ω(u,v) = ∫( ∇(v)⊙∇(u) )dΩ
a_Λ(u,v) = ∫( - jump(v*n_Λ)⊙Gridap.mean(∇(u))
              - Gridap.mean(∇(v))⊙jump(u*n_Λ)
              + (γ/hΛ)*jump(v*n_Λ)⊙jump(u*n_Λ) )dΛ
a_Γ(u,v) = ∫( - v*(∇(u)⋅n_Γ) - (∇(v)⋅n_Γ)*u + (γ/hΓ)*v*u )dΓ

a_dg(u,v) = a_Ω(u,v) + a_Γ(u,v) + a_Λ(u,v)

f(x) = π*π*sin(π*x[1])
g(x) = sin(π*x[1])
l_Ω(v) = ∫( v*f )dΩ
l_Γ(v) = ∫(- (∇(v)⋅n_Γ)*g + (γ/hΓ)*v*g )dΓ
l(v) = l_Ω(v) + l_Γ(v)

r_dg(u,v) = a_dg(u,v) - l(v)

op = WeakResidualOperator(a_dg,N,V)
θ = rand(num_free_dofs(N))
op(θ)
function j(θ)
  r = op(θ)
  r ⋅ r
end

# jacobian with Skeleton terms has huge compile times
∂j_∂θ = Zygote.gradient(j, θ)
∇j = ∂j_∂θ[1]

# TO-DO: test that ∂j_∂θ is correct!!!
∇j_forwarddiff = ForwardDiff.gradient(j,θ)
∇j_reversediff = ReverseDiff.gradient(j,θ)
∇j_finitediff  = grad(central_fdm(5,1),j,θ)[1]

norm(∇j - ∇j_finitediff)
norm(∇j_forwarddiff - ∇j_finitediff)
norm(∇j_forwarddiff - ∇j_reversediff)
# end
