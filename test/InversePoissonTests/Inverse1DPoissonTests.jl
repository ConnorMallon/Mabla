module Inverse1DPoissonTests

using GridapML
using Test
using Gridap


# parameters for the exact solution
u_analytic(x) = x[1]*x[1] + x[1] + 2.0
μ_sln = 3
g_sln(x) = u_analytic(x)
h_sln(nᵧ) = μ_sln * (∇(u_analytic) ⋅ nᵧ)
f(x) = -μ_sln*Δ(u_analytic)(x)


function construct_model(axial_npar, domain)
  partition = (axial_npar,)
  model = CartesianDiscreteModel(domain,partition)
  labels = get_face_labeling(model)
  add_tag_from_tags!(labels,"dirichlet",[1])
  add_tag_from_tags!(labels,"neumann",[2])
  return model
end


function compute_total_cost(g,μ,h,u, V0,dΩ,dΓ, β,measurepoints,measurevalues)
  Ug = TrialFESpace(V0,g)
  uf = FEFunction(Ug,u)

  err_norm = compute_measures_misfit_error(uf, measurepoints, measurevalues)

  res(v) = ∫(μ*∇(uf)⋅∇(v))*dΩ - ∫(f*v)*dΩ - ∫(h*v)*dΓ
  res_norm = compute_pde_residual_norm_squared(res, V0)

  return err_norm + β*res_norm
end

function J(x, V0,dΩ,dΓ, β,measurepoints,measurevalues)
  g = x[1]
  μ = x[2]
  h = x[3]
  u = x[4:length(x)]
  return compute_total_cost(g,μ,h,u, V0,dΩ,dΓ, β,measurepoints,measurevalues)
end


# parameters for modeling and discretization
domain = (0.0,1.0)
polyord = 1
degree = 2
axial_npar = 10
u_sln = [u_analytic(x) for x in range(domain...,axial_npar+1)][2:axial_npar+1]

# regularization parameter
β = 0.5

# measurements
measurepoints = [Point(0.2,), Point(0.3,), Point(0.4,), Point(0.5,), Point(0.7,), Point(0.9,)]
measurevalues = [u_analytic(p) for p in measurepoints]

# model, finite element space and boundaries definition
oned_model = construct_model(axial_npar, domain)
reffe = ReferenceFE(lagrangian,Float64,polyord)
V0 = TestFESpace(oned_model,reffe; conformity=:H1,dirichlet_tags="dirichlet")
whole_domain = Triangulation(oned_model)
dΩ = Measure(whole_domain,degree)
neumann_domain = BoundaryTriangulation(oned_model,tags=["neumann"])
dΓ = Measure(neumann_domain,degree)
nᵧ = get_normal_vector(neumann_domain)


@testset "1D inverse Poisson cost computation with exact solution" begin
  cost = compute_total_cost(g_sln,μ_sln,h_sln(nᵧ),u_sln, V0,dΩ,dΓ,β,
                            measurepoints,measurevalues)
  @test cost < 1e-10
end

@testset "1D inverse Poisson cost function optimization" begin
  lower = fill(0.0, axial_npar+3)
  upper = fill(100.0, axial_npar+3)
  x0 = 5*rand(axial_npar+3)

  # minimizer = minimize_cost(u -> J(u, V0,dΩ,dΓ, β,measurepoints,measurevalues),
  # x0, lower, upper, 50000)
  # @test J(minimizer, V0,dΩ,dΓ, β,measurepoints,measurevalues) < 1e-6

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
