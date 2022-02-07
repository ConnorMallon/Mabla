using GridapML
using Test
using Gridap


u_sln(x) = x^2 + x + 2.0
axial_npar = 10
g(x) = 2
h(x) = 9
μ = 3
domain = (0.0,1.0)
ord = 1
deg = 2
u = [u_sln(x) for x in range(domain...,axial_npar+1)][2:axial_npar+1]
points = [Point(0.2,), Point(0.3,), Point(0.4,), Point(0.5,), Point(0.7,), Point(0.9,)]
measures = [ExperimentData(p, u_sln(p[1])) for p in points]

function construct_model(axial_npar::Int64, domain)
  partition = (axial_npar,)
  model = CartesianDiscreteModel(domain,partition)
  labels = get_face_labeling(model)
  add_tag_from_tags!(labels,"dirichlet",[1])
  add_tag_from_tags!(labels,"neumann",[2])
  return model
end

function compute_total_cost(g,μ,h,u, order,degree,axial_npar::Int64,domain,measures)::Float64
  model = construct_model(axial_npar,domain)
  reffe = ReferenceFE(lagrangian,Float64,order)
  V0 = TestFESpace(model,reffe; conformity=:H1,dirichlet_tags="dirichlet")
  Ug = TrialFESpace(V0,g)
  vh, uh = get_fe_basis(V0), get_trial_fe_basis(Ug)
  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γ = BoundaryTriangulation(model,tags=["neumann"])
  dΓ = Measure(Γ,degree)
  f(x) = -6
  bilform = Integration(μ*∇(uh)⋅∇(vh),dΩ)
  srcform = Integration(f*vh,dΩ)
  neuform = Integration(h*vh,dΓ)
  residual = compute_pde_residual(u, Ug, V0, bilform, srcform, [neuform])

  uf = FEFunction(Ug,u)
  err_measure = compute_measures_misfit_error(uf, measures)

  return residual + err_measure
end

function J(x, ord, deg, axial_npar, domain, measures)::Float64
  g = x[1]
  μ = x[2]
  h = x[3]
  u = x[4:length(x)]
  return compute_total_cost(g,μ,h,u, ord,deg,axial_npar,domain,measures)
end

@testset "cost computation with exact solution" begin
  @test compute_total_cost(g,μ,h,u,ord,deg,axial_npar,domain,measures) < 1e-10
end

@testset "cost function optimization" begin
  lower = fill(0.0, axial_npar+3)
  upper = fill(100.0, axial_npar+3)
  x0 = 5*rand(axial_npar+3)
  # minimizer = minimize_cost(u -> J(u, ord,deg,axial_npar,domain,measures), x0, lower, upper, 50000)

  # @test J(minimizer, ord,deg,axial_npar,domain,measures) < 1e-6
  println(x0)

  #= 
  Exiting inner optimizer with 
  x = [
    2.000000019195018, 2.99999980796637, 8.999999605287126, 2.1100000124075144, 
    2.2400000071190944, 2.3900000031788604, 2.5600000004894974, 2.749999999262137, 
    2.9599999989223345, 3.189999999886615, 3.4400000021534964, 3.7100000061383867, 
    4.000000011606332
    ]
  =# 
end
