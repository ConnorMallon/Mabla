using Mabla.ReverseDiff
using Gridap
using Test

include("helpers.jl")


const ϵ = 1e-10
model, V0, Ω, dΩ, Γ, dΓ, n_Γ, dv = init_model()


@testset "it should solve the direct problem correctly" begin
  u(x) = 2x[1] + x[2] * x[2]
  f(x) = -Δ(u)(x)
  g(x) = ∇(u)(x)
  a(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ
  l(v) = ∫(f * v)dΩ + ∫((n_Γ ⋅ g) * v)dΓ
  Ug = TrialFESpace(V0, u)
  uh = solve(AffineFEOperator(a, l, Ug, V0))

  @test sqrt(∑(∫(abs2(uh - u))dΩ)) < ϵ
end

@testset "gradients for inverse problem with parameterized viscosity should be correct" begin
  Ug = TrialFESpace(V0, 0.0)
  p_x_to_v(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]
  g(x) = 2x[1] + 3x[2]
  uh_ph_to_rh(uh, ph) = ∫(∇(dv) ⋅ (ph * ∇(uh)))dΩ - ∫(g * dv)dΓ
  reffe = ReferenceFE(lagrangian, Float64, 1)
  Ph = TestFESpace(model, reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  uh = FEFunction(Ug, rand(num_free_dofs(Ug)))
  params = [1.0, 2.4, 3.9]

  validate_gradients_for_parametrized_function(uh_ph_to_rh, p_x_to_v, Ug, V0, Ph, uh, params)
end

@testset "gradients for inverse problem with parameterized force should be correct" begin
  model, V0, Ω, dΩ, Γ, dΓ, n_Γ, dv = init_model(3)
  u(x) = x[1] * x[1] + x[1] * x[2] * x[2] + 3x[1] * x[1] * x[2]
  Ug = TrialFESpace(V0, u)
  reffe = ReferenceFE(lagrangian, Float64, 1)
  Fh = TestFESpace(model, reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  p_x_to_f(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]
  uh_fh_to_rh(uh, fh) = ∫(∇(dv) ⋅ ∇(uh))dΩ - ∫(dv * (∇(u) ⋅ n_Γ))dΓ - ∫(fh * dv)dΩ
  uh = FEFunction(Ug, rand(num_free_dofs(Ug)))
  params = [1.0, 5.3, 7.2]
  validate_gradients_for_parametrized_function(uh_fh_to_rh, p_x_to_f, Ug, V0, Fh, uh, params)
end

@testset "gradients for inverse problem with parameterized Neumann boundary condition should be correct" begin
  u(x) = 2x[1] * x[1] + x[1] * x[2] + 3.2 * x[1]
  f(x) = -Δ(u)(x)
  uh_ph_to_rh(uh, ph) = ∫(∇(dv) ⋅ ∇(uh))dΩ - ∫(f * dv)dΩ - ∫(ph * dv)dΓ
  p_x_to_g(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]
  Ug = TrialFESpace(V0, u)
  reffe = ReferenceFE(lagrangian, Float64, 1)
  Ph = DirichletFESpace(TestFESpace(model, reffe, dirichlet_tags=["neumann_surface"]))
  uh = FEFunction(Ug, rand(num_free_dofs(Ug)))
  params = [3.0, 4.0, 2.0]

  validate_gradients_for_parametrized_function(uh_ph_to_rh, p_x_to_g, Ug, V0, Ph, uh, params)
end

@testset "gradients for inverse problem with parametrized Dirichlet boundary condition should be correct" begin
  p̂arams = [1.0, 2.4, 3.1]
  p_x_to_u(p, x) = p[1] + p[2] * x[1] + p[3] * x[2] * x[2]
  û(x) = p_x_to_u(p̂arams, x)
  f(x) = -Δ(û)(x)
  obs_points = [[Point(x, y) for x in 0:0.2:1.0, y in 0:0.2:1.0]...]
  obs_values = [û(x) for x in obs_points]
  g(x) = p̂arams[2]
  a(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ
  l(v) = ∫(g * v)dΓ + ∫(f * v)dΩ
  uh_to_rh(uh) = a(uh, dv) - l(dv)
  Ug = TrialFESpace(V0, 0.0)
  ∂Ug = DirichletFESpace(Ug)

  param_interpolator = ParamFunctionInterpolator(∂Ug, p_x_to_u)
  uh_instantiator = FEFunctionInstantiator(Ug)
  residual_cal = ResidualCalculator(uh_to_rh)
  residual_assem = ResidualAssembler(V0)
  obs_operator = FEObservationOperator(obs_points, Ug)

  function J(u⃗ₕ, p⃗)
    p⃗ₕ = param_interpolator(p⃗)
    uh = uh_instantiator(u⃗ₕ, p⃗ₕ)
    rh = residual_cal(uh)
    r⃗ = residual_assem(rh)
    e⃗ = obs_operator(u⃗ₕ, p⃗ₕ) - obs_values
    0.5(r⃗ ⋅ r⃗ + e⃗ ⋅ e⃗)
  end

  u⃗ₕ, p⃗ = rand(num_free_dofs(Ug)), p̂arams .+ 1
  results = Zygote.withgradient(J, u⃗ₕ, p⃗)
  uh = FEFunction(Ug, u⃗ₕ, interpolate_param_function(p_x_to_u, p⃗, ∂Ug))
  ∂ud_∂p_raw = gradient(p -> VectorValue(interpolate_param_function(p_x_to_u, p, ∂Ug)), VectorValue(p⃗))
  ∂ud_∂p = zeros(size(∂ud_∂p_raw))
  for i in eachindex(∂ud_∂p)
    ∂ud_∂p[i] = ∂ud_∂p_raw[i]
  end

  Kd = assemble_matrix(a, ∂Ug, Ug)
  Kf = assemble_matrix(a, Ug, Ug)
  r⃗ = assemble_vector(uh_to_rh(uh), Ug)
  r̂ = Kf * uh.free_values + Kd * uh.dirichlet_values - assemble_vector(l, V0)
  @test r⃗ ≈ r̂

  Wf, Wd = get_dofs_weights_matrix(uh, obs_points)
  e⃗ = Wf * uh.free_values + Wd * uh.dirichlet_values - obs_values
  ∂J_∂p_manu = ∂ud_∂p * (Kd' * r⃗ .+ Wd' * e⃗)
  ∂J_∂u_manu = Kf' * r⃗ + Wf' * e⃗
  ∂J_∂u_auto, ∂J_∂p_auto = results.grad

  @test ∂J_∂p_manu ≈ ∂J_∂p_auto
  @test ∂J_∂u_manu ≈ ∂J_∂u_auto
end
