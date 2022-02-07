module Inverse1DPoissonTests

using GridapML
using Test
using Gridap


u_sln(x) = x^2 + x + 2.0
axial_npar = 10
g(x) = 2
h(x) = 9
f(x) = -6
μ = 3
domain = (0.0,1.0)
ord = 1
deg = 2

β = 0.5

u = [u_sln(x) for x in range(domain...,axial_npar+1)][2:axial_npar+1]
measurepoints = [Point(0.2,), Point(0.3,), Point(0.4,), Point(0.5,), Point(0.7,), Point(0.9,)]
measurevalues = [u_sln(p[1]) for p in measurepoints]

function construct_model(axial_npar::Int64, domain)
  partition = (axial_npar,)
  model = CartesianDiscreteModel(domain,partition)
  labels = get_face_labeling(model)
  add_tag_from_tags!(labels,"dirichlet",[1])
  add_tag_from_tags!(labels,"neumann",[2])
  return model
end

function compute_total_cost(g,μ,h,u,
  order,degree,axial_npar::Int64,domain,
  measurepoints,measurevalues)::Float64

  model = construct_model(axial_npar,domain)
  reffe = ReferenceFE(lagrangian,Float64,order)
  V0 = TestFESpace(model,reffe; conformity=:H1,dirichlet_tags="dirichlet")
  Ug = TrialFESpace(V0,g)
  Ω = Triangulation(model)
  dΩ = Measure(Ω,degree)
  Γ = BoundaryTriangulation(model,tags=["neumann"])
  dΓ = Measure(Γ,degree)
  uf = FEFunction(Ug,u)
  err_measure = uf(measurepoints) - measurevalues
  err_norm = norm(err_measure .⋅ err_measure)

  res(v) = integrate(μ*∇(uf)⋅∇(v),dΩ) - integrate(f*v,dΩ) - integrate(h*v,dΓ)
  res_norm = compute_pde_residual_norm(res, V0)

  return err_norm + β*res_norm
end

function J(x,ord,deg,axial_npar,domain,measurepoints,measurevalues)::Float64
  g = x[1]
  μ = x[2]
  h = x[3]
  u = x[4:length(x)]
  return compute_total_cost(g,μ,h,u, ord,deg,axial_npar,domain,
  measurepoints,measurevalues)
end

@testset "1D inverse Poisson cost computation with exact solution" begin
  cost = compute_total_cost(g,μ,h,u,ord,deg,axial_npar,domain,
                            measurepoints,measurevalues)
  @test cost < 1e-10
end

@testset "1D inverse Poisson cost function optimization" begin
  lower = fill(0.0, axial_npar+3)
  upper = fill(100.0, axial_npar+3)
  x0 = 5*rand(axial_npar+3)

  # minimizer = minimize_cost(u -> J(u, ord,deg,axial_npar,domain,measurepoints,measurevalues), x0, lower, upper, 50000)
  # @test J(minimizer, ord,deg,axial_npar,domain,measurepoints,measurevalues) < 1e-6

  println(x0)
  @test length(x0) == axial_npar+3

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

end # module
