using Mabla.InverseProblemsTools
using Gridap
using Test

import Flux: Chain, Dense
import Optimisers: destructure
import ForwardDiff

include("helpers.jl")


const ϵ = 1e-10
model, V0, Ω, dΩ, Γ, dΓ, n_Γ, dv = init_model(3)


@testset "it should solve the direct problem successfully" begin
  u(x) = 2x[1] + x[1] * x[2] * x[2]
  f(x) = -Δ(u)(x)
  g(x) = ∇(u)(x)
  a(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ
  l(v) = ∫(f * v)dΩ + ∫((n_Γ ⋅ g) * v)dΓ
  Ug = TrialFESpace(V0, u)
  uh = solve(AffineFEOperator(a, l, Ug, V0))

  @test sqrt(∑(∫(abs2(uh - u))dΩ)) < ϵ
end

@testset "gradients for inverse problem with parameterized functions should be correct" begin
  p_x_to_u(p, x) = p[1] * x[1] + p[2] * x[1] * x[2] + p[3] * x[1] * x[1]
  p_x_to_μ(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]
  p_x_to_γ(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]
  p_x_to_f(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]

  û(x) = p_x_to_u(5 .* rand(3) .+ 0.5, x)
  a(μh, uh, vh) = ∫(∇(vh) ⋅ (μh * ∇(uh)))dΩ
  l(γh, fh, vh) = ∫(γh * vh)dΓ + ∫(fh * vh)dΩ

  function residual_form(phs, vh)
    μh, γh, fh, ∂uh, uh = phs
    a(μh, uh + ∂uh, vh) - l(γh, fh, vh)
  end

  ∂V0 = DirichletFESpace(V0)
  Ph = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1))

  obs_points = [[Point(x, y) for x in 0:0.2:1.0, y in 0:0.2:1.0]...]
  obs_values = [û(x) for x in obs_points]

  diri_interpolator = ParamFuncFEInterpolator(∂V0, p_x_to_u)
  visc_interpolator = ParamFuncFEInterpolator(Ph, p_x_to_μ)
  neum_interpolator = ParamFuncFEInterpolator(Ph, p_x_to_γ)
  force_interpolator = ParamFuncFEInterpolator(Ph, p_x_to_f)
  residual_cal = ResidualCalculator(V0, (Ph, Ph, Ph, ∂V0, V0), residual_form)
  obs_operator = FEObservationOperator(obs_points, V0)

  function J(p⃗_visc, p⃗_neum, p⃗_force, p⃗_diri, u⃗_free)
    u⃗_visc = visc_interpolator(p⃗_visc)
    u⃗_neum = neum_interpolator(p⃗_neum)
    u⃗_force = force_interpolator(p⃗_force)
    u⃗_diri = diri_interpolator(p⃗_diri)
    r⃗ = residual_cal(u⃗_visc, u⃗_neum, u⃗_force, u⃗_diri, u⃗_free)
    e⃗ = obs_operator(u⃗_free, u⃗_diri) - obs_values
    0.5(r⃗ ⋅ r⃗ + e⃗ ⋅ e⃗)
  end

  u⃗_free = rand(num_free_dofs(V0))
  p⃗_visc, p⃗_neum, p⃗_force, p⃗_diri = rand(3) .+ 0.5, rand(3) .+ 0.5, rand(3) .+ 0.5, rand(3) .+ 0.5
  results = Zygote.withgradient(J, p⃗_visc, p⃗_neum, p⃗_force, p⃗_diri, u⃗_free)
  ∂J_∂p_visc_auto, ∂J_∂p_neum_auto, ∂J_∂p_force_auto, ∂J_∂p_diri_auto, ∂J_∂u_free_auto = results.grad

  u⃗_diri = interpolate_param_function(p_x_to_u, p⃗_diri, ∂V0)
  uh = FEFunction(TrialFESpace(V0, 0.0), u⃗_free, u⃗_diri)
  μh = FEFunction(Ph, interpolate_param_function(p_x_to_μ, p⃗_visc, Ph))
  γh = FEFunction(Ph, interpolate_param_function(p_x_to_γ, p⃗_neum, Ph))
  fh = FEFunction(Ph, interpolate_param_function(p_x_to_f, p⃗_force, Ph))

  phs_uh_to_rh(μh, γh, fh, uh) = a(μh, uh, dv) - l(γh, fh, dv)

  K_diri = assemble_matrix((u, v) -> a(μh, u, v), ∂V0, V0)
  K_free = assemble_matrix((u, v) -> a(μh, u, v), V0, V0)
  r⃗ = assemble_vector(phs_uh_to_rh(μh, γh, fh, uh), V0)
  r̂ = K_free * u⃗_free + K_diri * u⃗_diri - assemble_vector(l(γh, fh, dv), V0)
  @test r⃗ ≈ r̂

  W_free, W_diri = get_dofs_weights_matrix(uh, obs_points)
  e⃗ = W_free * uh.free_values + W_diri * uh.dirichlet_values - obs_values
  ∂J_∂u_free_manu = K_free' * r⃗ + W_free' * e⃗
  @test ∂J_∂u_free_manu ≈ ∂J_∂u_free_auto

  μh_to_rh(μ) = phs_uh_to_rh(μ, γh, fh, uh)
  ∂J_∂p_visc_manu = compute_param_adjoint(p_x_to_μ, p⃗_visc, μh_to_rh, r⃗, Ph, V0)
  @test ∂J_∂p_visc_manu ≈ ∂J_∂p_visc_auto

  γh_to_rh(γ) = phs_uh_to_rh(μh, γ, fh, uh)
  ∂J_∂p_neum_manu = compute_param_adjoint(p_x_to_γ, p⃗_neum, γh_to_rh, r⃗, Ph, V0)
  @test ∂J_∂p_neum_manu ≈ ∂J_∂p_neum_auto

  fh_to_rh(f) = phs_uh_to_rh(μh, γh, f, uh)
  ∂J_∂p_force_manu = compute_param_adjoint(p_x_to_f, p⃗_force, fh_to_rh, r⃗, Ph, V0)
  @test ∂J_∂p_force_manu ≈ ∂J_∂p_force_auto

  ∂p_diri = compute_param_jacobian(p_x_to_u, p⃗_diri, ∂V0)
  ∂J_∂p_diri_manu = ∂p_diri * (K_diri' * r⃗ .+ W_diri' * e⃗)
  @test ∂J_∂p_diri_manu ≈ ∂J_∂p_diri_auto
end

@testset "it should take gradient wrt neural network parameters successfully" begin
  u_nn = Dense(3, 1) ∘ Dense(2, 3, tanh)
  θ0, u_nn_re = destructure(u_nn)
  u_interpolator_fwd = ParamFuncFEInterpolator(V0, u_nn_re, 50, forward_diff)
  u_interpolator_cel = ParamFuncFEInterpolator(V0, u_nn_re, -1, cellwise_diff)
  u_interpolator_ful = ParamFuncFEInterpolator(V0, u_nn_re, -1, forward_diff)
  u_interpolator_rev = ParamFuncFEInterpolator(V0, u_nn_re, 30, reverse_diff)

  jac_θ_ref = ForwardDiff.jacobian(u_interpolator_fwd, θ0)
  jac_θ_fwd = Zygote.jacobian(u_interpolator_fwd, θ0)[1]
  jac_θ_cel = Zygote.jacobian(u_interpolator_cel, θ0)[1]
  jac_θ_ful = Zygote.jacobian(u_interpolator_ful, θ0)[1]
  jac_θ_rev = Zygote.jacobian(u_interpolator_rev, θ0)[1]

  @test jac_θ_ref ≈ jac_θ_fwd
  @test jac_θ_ref ≈ jac_θ_cel
  @test jac_θ_ref ≈ jac_θ_ful

  @test all(x -> abs2(x) < ϵ, jac_θ_ref - jac_θ_rev)
end

@testset "it should work correctly with Raviart Thomas elements" begin
  rt_reffe = ReferenceFE(raviart_thomas, Float64, 1)
  rtV = FESpace(model, rt_reffe, conformity=:HDiv, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  rtU = TrialFESpace(rtV, VectorValue(1.0, 1.5))
  u0 = rand(num_free_dofs(rtU))
  u1 = u0[:]
  obs_points = [[Point(x, y) for x in range(0, 1.0, 15), y in range(0, 1.0, 20)]...]
  obs_operator = FEObservationOperator(obs_points, rtU)

  @test obs_operator(u0) ≈ FEFunction(rtU, u0)(obs_points)

  function j(u)
    v⃗ = obs_operator(u)
    v⃗ ⋅ v⃗
  end

  auto_grad = Zygote.gradient(j, u0)[1]
  manu_grad = manu_gradient(j, u0)
  @test sum(abs.(auto_grad - manu_grad) .< 1e-4) == length(u0)
end
