using Gridap
using Mabla

n = 3
model = CartesianDiscreteModel((0,1,0,1),(n,n))
Ω = Triangulation(model)

N_dΩ = 100

# need to add random seed here for reproducibility
quad_Ω = Gridap.ReferenceFEs.Quadrature(montecarlo,N_dΩ,T=Float64)
dΩ = Measure(Ω,quad_Ω)

@assert length(dΩ.quad.cell_point) == n^2
@assert length(dΩ.quad.cell_point.value) == N_dΩ
