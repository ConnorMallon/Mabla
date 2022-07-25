# module WeakResidualOperatorsTests

using Mabla
using Gridap
using Flux
using Zygote
using ForwardDiff
using ReverseDiff
using FiniteDifferences
using BenchmarkTools
using DiffResults

# setting up the DiscreteModel of the domain and the quadratures
domain = (0,1,0,1)
partition = (40,40)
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

f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
g(x) = sin(π*x[1])*sin(π*x[2])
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
@btime Zygote.gradient(j, θ)
∇j = ∂j_∂θ[1]

# Checking the correctness of ∂j_∂θ

# @btime ForwardDiff.gradient(j,θ) # direct is too slow for 40x40
@btime ReverseDiff.gradient(j,θ)
# @btime grad(central_fdm(5,1),j,θ)[1] # very long for lengths over 100

# fastest ForwardDiff with DiffResults and Chunk
# direct ForwardDiff is definitely very slow
grad_result = DiffResults.GradientResult(θ)
length_θ_per_cell = length(θ)÷num_cells(model)*8
cfg = ForwardDiff.GradientConfig(j,θ,ForwardDiff.Chunk{length_θ_per_cell}())
@btime ForwardDiff.gradient!(grad_result, j, θ, cfg)

# fastest ReverseDiff, works when the Quadrature remains unchanged
# or else we have to construct the tape again, in that case Gridap
# is faster, and is also parallelizable
grad_result = DiffResults.GradientResult(θ)
j_tape = ReverseDiff.GradientTape(j, θ)
compiled_j_tape = ReverseDiff.compile(j_tape)
@btime ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)

∇j_forwarddiff = ForwardDiff.gradient(j,θ)
∇j_reversediff = ReverseDiff.gradient(j,θ)
# ∇j_finitediff  = grad(central_fdm(5,1),j,θ)[1]

# norm(∇j - ∇j_finitediff)
norm(∇j - ∇j_forwarddiff)
norm(∇j - DiffResults.gradient(grad_result))
# norm(∇j_forwarddiff - ∇j_finitediff)
norm(∇j_forwarddiff - ∇j_reversediff)
norm(DiffResults.gradient(grad_result) - ∇j_reversediff)
# end
