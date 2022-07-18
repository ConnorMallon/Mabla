using Gridap, Flux, Optimisers, ForwardDiff, ReverseDiff, FillArrays
using FiniteDifferences, LinearAlgebra

# setting up the DiscreteModel of the domain and the quadratures
domain = (0.,1.,0.,1.)
partition = (3,3)
model = CartesianDiscreteModel(domain,partition)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)
Γ = BoundaryTriangulation(model)

dΩ = Measure(Ω,30)
dΛ = Measure(Λ,30)
dΓ = Measure(Γ,30)

# neural network to construct reference NN elements and NNParamMaps
refnn = f64(Flux.Chain(Flux.Dense(2,3,tanh),Flux.Dense(3,3,tanh),Flux.Dense(3,1)))
refnnfunc(x) = sum(refnn(get_array(x)))

nnparammap = FluxNNParamMap(refnn)
cell_refnne = ReferenceNNE(model,nnparammap)
N = NNSpace(model,cell_refnne)

nfree = num_free_dofs(N)
uh = CellWiseNNFunction(N,rand(nfree))

θ,_ = Optimisers.destructure(refnn)
repeatθ = repeat(θ,9)
uh = CellWiseNNFunction(N,repeatθ)

sum(∫(uh)*dΩ)
sum(∫(refnnfunc)*dΩ)
# it is interesting that the above two are not equal
# is it the case also for Float64 NN? let's check
# still not the same
# the above should match as the integral is over (0,1,0,1) domain and the
# partition is uniform
# with higher quadrature degree (30) the values are same now, so this is some
# quadrature error, with degree 5 there was 5th decimal place error

test(x) = 1.0
a = CellField(1.0,dΩ.quad.trian,dΩ.quad.data_domain_style)
b =  CellField(test,dΩ.quad.trian,dΩ.quad.data_domain_style)

sum(∫(a)*dΩ) == sum(∫(b)*dΩ)
sum(∫(a)*dΩ) ≈ sum(∫(b)*dΩ)

# a has domain_style as reference domain
# b - when it is function to CellField, the domain style is chosen as physical
# in the case of CellField in ReferenceDomain all calculations happen in
# reference domain and finally transformed to physical so it would be more
# accurate

# how can you ensure C0-continuity in the cell-wise NN variant?
# because I am using the same NN in each cell - this not sure, look at the
# edge values they wouldn't be the same
# and the function wouldn't be the same as well with such above definition
# but the integral should be for a uniform partition over (0,1,0,1) that I am sure

# to enforce continuity we need to have overlapping support for NNs
# basically in the above you are integrating the same function 9 times and
# and ading it up 9 times
# writevtk(Ω,"results",cellfields=["uh"=>uh,"f"=>refnnfunc])
# the function defined cell wise is discontinuous
# but the integral should be the same
# now I understand that in the first case there is more quadrature
# in the second case there is less quadrature and multiplied 9 times
# hence the difference
# the first one would be more accurate in contrary to what I said before
# also check CellState

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

a_Ω(u,v) = ∫( ∇(v)⊙∇(u) )dΩ

f(x) = sin(π*x[1])*sin(π*x[2])
g(x) = -2*π*π*sin(π*x[1])*sin(π*x[2])
l_Ω(v) = ∫( v*f )dΩ

order = 5 # have to test this one
L = 1.0
n = 3
h = L / n
γ = order*(order+1)
a_Γ(u,v) = ∫( - v*(∇(u)⋅n_Γ) - (∇(v)⋅n_Γ)*u + (γ/h)*v*u )dΓ
l_Γ(v)   = ∫(                - (∇(v)⋅n_Γ)*g + (γ/h)*v*g )dΓ

a_Λ(u,v) = ∫( - jump(v*n_Λ)⊙mean(∇(u))
              - mean(∇(v))⊙jump(u*n_Λ)
              + (γ/h)*jump(v*n_Λ)⊙jump(u*n_Λ) )dΛ

a_dg(u,v) = a_Ω(u,v) + a_Γ(u,v) + a_Λ(u,v)
l(v) = l_Ω(v) + l_Γ(v)

sum(a_dg(uh,uh)) # we can verify it by intepolating on high-order FESpace


reffe = ReferenceFE(lagrangian,Float64,5)
V = TestFESpace(model,reffe,conformity=:L2)
th = FEFunction(V,rand(num_free_dofs(V)))
uh_fe = interpolate(uh,V)
# for projection onto higher-order FESpace, we can see the errors are very high
# could be the oscillations in the approximation
sum(∫((uh_fe -uh)*(uh_fe-uh))*dΩ) # good with order = 5

sum(a_dg(uh_fe,uh_fe)) # good accuracy, so uh seems to work
uh_fe_ew = interpolate_everywhere(uh,V)
sum(∫((uh_fe_ew - uh)*(uh_fe_ew - uh))*dΩ)
# in case of DG both interpolate and interpolate everywhere would be the same
# as Dirichlet conditions are not present in FESpace and enforced weakly

ener(uh) = 0.5*a_dg(uh,uh) - l(uh)
ener_val(uh) = sum(ener(uh))

function ener_opt(θ)
  uh = CellWiseNNFunction(N,θ)
  ener_val(uh)
end

# function ener_opt(θ)
#   uh = CellWiseNNFunction(N,θ)
#   ener(uh)
# end
# Base.zero(::Gridap.CellData.DomainContribution) = Gridap.CellData.DomainContribution()

@time gradforwd = ForwardDiff.gradient(ener_opt,repeatθ)
@time gradfinid = grad(central_fdm(5,1),ener_opt,repeatθ)[1]
norm(gradforwd - gradfinid)
@time gradreved = ReverseDiff.gradient(ener_opt,repeatθ)
norm(gradreved - gradforwd)

# for a fixed quadrature most efficient form of ReverseDiff would do well
# and is allocation free as well, returns both value and gradient

# first try Gridap AD works or not
# then do function approximation

Gridap.gradient(ener,th)
