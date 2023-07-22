using Mabla
using Gridap
using FillArrays
using Flux
using Random
using Test

model = CartesianDiscreteModel((0,1,0,1),(4,4))
Ω = Triangulation(model)
dΩ = Measure(Ω,10)

refnn = buildFFNN(model,FluxFFNN,[10,10],Fill(tanh,2),1,Float64,random_seed=123)
θ_init,dsnn = Flux.destructure(refnn)

nn = Flux.Chain(Flux.Dense(2,10,tanh,init=Flux.glorot_uniform(Random.seed!(123))),Flux.Dense(10,10,tanh, init=Flux.glorot_uniform(Random.seed!(123))), Flux.Dense(10,1, init=Flux.glorot_uniform(Random.seed!(123)))) |> f64
θ,_ = Flux.destructure(nn)
nnfunc = ScalarValuedNNFunction(nn)

Gridap.Arrays.test_array(θ,θ_init)

nnpair = NNBuildingBlocks(model,FluxFFNN,[10,10],Fill(tanh,2),1,Float64,random_seed=123)
Gridap.Arrays.test_array(nnpair.ps,θ_init)

nnparammap = NNParamMap(refnn)
globalrefnn = GenericGlobalRefNNModel(nnparammap, PhysicalDomain())

𝓝 = SingleFieldGlobalNNSpace(globalrefnn, Ω)
nncf_rand = 𝓝(rand(num_free_dofs(𝓝)))
nncf = 𝓝(θ_init)
θ_nncf,_ = Flux.destructure(nncf.cell_field.value.nn)

# something to change to save memory: do we need to same Flux.params and θ
# we are not doing much copying but recreating the nnfield with parammap
Gridap.Arrays.test_array(nncf.cell_field.value.θ,θ_init)
Gridap.Arrays.test_array(θ_nncf,θ_init)

## test integrations

Gridap.Helpers.@check abs(sum(∫(nncf)*dΩ) - sum(∫(nnfunc)*dΩ)) < 1e-16
# possibly it's because of group evaluation of CellField with nncf
basicnncf = CellField(nnfunc,Ω,PhysicalDomain())

@test abs(sum(∫(∇(nncf)⋅∇(nncf))*dΩ) - sum(∫(∇(basicnncf)⋅∇(basicnncf))*dΩ)) < 1e-16

f(x) = sin(norm(x))
function strong_res(cf::CellField)
  res = Δ(cf) + f
  sqrt(sum(∫(res*res)*dΩ))
end

@test abs(strong_res(nncf) - strong_res(basicnncf)) < 1e-16

# TO DO next:
# - An abstraction for the loss functionals
# - finishing optimize!, a common callback and struct for storage of results
# - updating NNField without θ and params, and similarly for TMCF and cleanup
# - experiments package and parallel submission of jobs on Monarch and Gadi
# - laplacian of product CellFields (for strongly enforced Dirichlet NNs)
# - GLL quadratures (have to check how do we do it on simplices)
# - QuasiMonteCarlo quadratures are good to have
