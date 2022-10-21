using Gridap
using GridapGmsh
using Flux
using Optimisers
using ReverseDiff
using ForwardDiff
using FiniteDifferences

model = GmshDiscreteModel("refined_mesh_old.msh")
num_cells(model)
order = 1
reffe = ReferenceFE(lagrangian,Float64,order)
V = TestFESpace(model,reffe,dirichlet_tags=["diri"])
U = TrialFESpace(V,[0,1])
Ω = Triangulation(model)
dΩ = Measure(Ω,2*order)
a(u,v) = ∫( ∇(v)⋅∇(u) )dΩ
l(v) = 0
op = AffineFEOperator(a,l,U,V)
uh = solve(op)
writevtk(Ω,"demo",cellfields=["uh"=>uh])

# Deep Ritz approach with a single NN

nnmodel = f64(Flux.Chain(Flux.Dense(2,20,tanh),Flux.Dense(20,20,tanh), Flux.Dense(20,1)))
nnf(x) = sum(nnmodel(get_array(x)))

# since it is a single NN over the domain, we need to define it in the
# physical space so that this is not repeated every single time

testmodel = CartesianDiscreteModel((0.,1.,0.,1.), (2,2))
testΩ = Triangulation(testmodel)
dtestΩ = Measure(testΩ,3)
@time sum(∫(nnf)*dtestΩ)

nncf = CellField(nnf,testΩ,PhysicalDomain())
@time sum(∫(nncf)*dtestΩ)
# not much significant gain due to this
# both nnf and nncf update automatically when nnmodel is updated or even
# a new one is generated

# we ll have to create cellfield for single NN as well, which can exploit
# bulk calculations, like reusing the cache and etc

function train_model!(nnmodel::Flux.Chain,j::Function)
  nnfunc(x) = sum(nnmodel(get_array(x)))
  θ, dsnn = Optimisers.destructure(nnmodel)

  # optimize the function j for θ

  
end

# Deep Nitsche approach with single NN
# also check any alternative approaches
