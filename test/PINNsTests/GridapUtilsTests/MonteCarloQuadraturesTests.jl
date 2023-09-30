using Gridap
using Mabla

n = 3
model = CartesianDiscreteModel((0,1,0,1),(n,n))
Ω = Triangulation(model)

N_dΩ = 100

quad_Ω = Gridap.ReferenceFEs.Quadrature(montecarlo,N_dΩ,random_seed=123,T=Float64)
dΩ = Measure(Ω,quad_Ω)

@assert length(dΩ.quad.cell_point) == n^2
@assert length(dΩ.quad.cell_point.value) == N_dΩ

Γ = BoundaryTriangulation(model)
N_dΓ = 100
quad_Γ = Gridap.ReferenceFEs.Quadrature(montecarlo,N_dΓ,random_seed=123,T=Float64)
dΓ = Measure(Γ,quad_Γ)

@assert length(dΓ.quad.cell_point) == 4*n
@assert length(dΓ.quad.cell_point[1]) == N_dΓ

Λ = SkeletonTriangulation(model)
N_dΛ = 100
quad_Λ = Gridap.ReferenceFEs.Quadrature(montecarlo,N_dΛ,random_seed=123,T=Float64)
dΛ = Measure(Λ,quad_Λ)

@assert length(dΛ.quad.cell_point) == 2*n*(n-1)
@assert length(dΛ.quad.cell_point[1]) == N_dΛ

# Let's check if vertex quadrature works fine

n = 10
model = CartesianDiscreteModel((0,1),(n,))
Ω = Triangulation(model)

N_dΩ = 100

quad_Ω = Gridap.ReferenceFEs.Quadrature(montecarlo,N_dΩ,random_seed=123,T=Float64)
dΩ = Measure(Ω,quad_Ω)

@assert length(dΩ.quad.cell_point) == n
@assert length(dΩ.quad.cell_point.value) == N_dΩ

Γ = BoundaryTriangulation(model)
N_dΓ = 100
quad_Γ = Gridap.ReferenceFEs.Quadrature(montecarlo,N_dΓ,random_seed=123,T=Float64)
dΓ = Measure(Γ,quad_Γ)

@assert length(dΓ.quad.cell_point) == 2
@assert length(dΓ.quad.cell_point[1]) == 1
