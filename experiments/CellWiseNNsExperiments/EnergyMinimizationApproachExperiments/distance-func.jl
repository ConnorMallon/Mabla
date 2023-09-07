using Gridap

domain = (0,1,0,1)
partition = (20,20)
model = CartesianDiscreteModel(domain,partition)

# writevtk(model,"model")

function u(x)
  if x[1] == 0 || x[2] == 0
    return 1.0
  else
    return 0.0
  end
end

f(x) = 10
order = 2
reffe = ReferenceFE(lagrangian,Float64,order)
V0 = TestFESpace(model,reffe,conformity=:H1,dirichlet_tags="boundary")
U = TrialFESpace(V0,u)

degree = 2*order
Ω = Triangulation(model)
dΩ = Measure(Ω,degree)

a(u,v) = ∫( ∇(v)⊙∇(u) )*dΩ
b(v) = ∫( v*f )*dΩ

op = AffineFEOperator(a,b,U,V0)

uh = solve(op)

writevtk(Ω, "./tmp-results/distance", nsubcells=10, cellfields=["uh" => uh])

# can we learn the distance function?
# run a smoothner along the boundary just for neumann terms
