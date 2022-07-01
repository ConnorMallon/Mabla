using Mabla.InverseProblemsTools
using Gridap
using Test

import Flux: Chain, Dense, f64
import Optimisers: destructure
import ForwardDiff
import FillArrays: Fill

include("helpers.jl")


const ϵδ = 1e-10
const ϵ∇ = 1e-5
model, V0, Ω, dΩ, Γ, dΓ, n_Γ, dv = init_model(3)


@testset "it should solve the forward problem" begin
  u(x) = 2x[1] + x[1] * x[2] * x[2]
  f(x) = -Δ(u)(x)
  g(x) = ∇(u)(x)
  a(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ
  l(v) = ∫(f * v)dΩ + ∫((n_Γ ⋅ g) * v)dΓ
  Ug = TrialFESpace(V0, u)
  uh = solve(AffineFEOperator(a, l, Ug, V0))

  @test sqrt(∑(∫(abs2(uh - u))dΩ)) < ϵδ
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

  p0 = Fill(0.0, 3)
  diri_interpolator = SingleFieldParamFuncFEInterpolator(∂V0, lagrangian, p_x_to_u, p0)
  visc_interpolator = SingleFieldParamFuncFEInterpolator(Ph, lagrangian, p_x_to_μ, p0)
  neum_interpolator = SingleFieldParamFuncFEInterpolator(Ph, lagrangian, p_x_to_γ, p0)
  force_interpolator = SingleFieldParamFuncFEInterpolator(Ph, lagrangian, p_x_to_f, p0)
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

  p⃗_visc, p⃗_neum, p⃗_force, p⃗_diri = rand(3) .+ 0.5, rand(3) .+ 0.5, rand(3) .+ 0.5, rand(3) .+ 0.5
  u⃗_free = rand(num_free_dofs(V0))
  u⃗_diri = interpolate_param_function(p_x_to_u, p⃗_diri, ∂V0)
  results = Zygote.withgradient(J, p⃗_visc, p⃗_neum, p⃗_force, p⃗_diri, u⃗_free)
  ∂J_∂p_visc_auto, ∂J_∂p_neum_auto, ∂J_∂p_force_auto, ∂J_∂p_diri_auto, ∂J_∂u_free_auto = results.grad

  uh = FEFunction(TrialFESpace(V0, 0.0), u⃗_free, u⃗_diri)
  μh = FEFunction(Ph, interpolate_param_function(p_x_to_μ, p⃗_visc, Ph))
  γh = FEFunction(Ph, interpolate_param_function(p_x_to_γ, p⃗_neum, Ph))
  fh = FEFunction(Ph, interpolate_param_function(p_x_to_f, p⃗_force, Ph))
  K_free = assemble_matrix((u, v) -> a(μh, u, v), V0, V0)
  r⃗ = assemble_vector(a(μh, uh, dv) - l(γh, fh, dv), V0)
  W_free, W_diri = get_dofs_weights_matrix(uh, obs_points)
  e⃗ = W_free * u⃗_free + W_diri * u⃗_diri - obs_values

  ∂J_∂u_free_manu = K_free' * r⃗ + W_free' * e⃗
  ∂J_∂u_free_cdf = cdf_gradient(u -> J(p⃗_visc, p⃗_neum, p⃗_force, p⃗_diri, u), u⃗_free)
  @test ∂J_∂u_free_manu ≈ ∂J_∂u_free_auto
  @test maximum(abs.(∂J_∂u_free_auto - ∂J_∂u_free_cdf)) < ϵ∇

  ∂J_∂p_visc_cdf = cdf_gradient(p -> J(p, p⃗_neum, p⃗_force, p⃗_diri, u⃗_free), p⃗_visc)
  @test maximum(abs.(∂J_∂p_visc_auto - ∂J_∂p_visc_cdf)) < ϵ∇

  ∂J_∂p_neum_cdf = cdf_gradient(p -> J(p⃗_visc, p, p⃗_force, p⃗_diri, u⃗_free), p⃗_neum)
  @test maximum(abs.(∂J_∂p_neum_auto - ∂J_∂p_neum_cdf)) < ϵ∇

  ∂J_∂p_force_cdf = cdf_gradient(p -> J(p⃗_visc, p⃗_neum, p, p⃗_diri, u⃗_free), p⃗_force)
  @test maximum(abs.(∂J_∂p_force_auto - ∂J_∂p_force_cdf)) < ϵ∇

  ∂J_∂p_diri_cdf = cdf_gradient(p -> J(p⃗_visc, p⃗_neum, p⃗_force, p, u⃗_free), p⃗_diri)
  @test maximum(abs.(∂J_∂p_diri_auto - ∂J_∂p_diri_cdf)) < ϵ∇
end

@testset "it should be able to take gradient wrt neural network parameters" begin
  θ0, u_nn = destructure(f64(Chain(Dense(2, 2, tanh), Dense(2, 1))))

  interpolator_defchunk = SingleFieldParamFuncFEInterpolator(V0, lagrangian, u_nn, θ0)
  interpolator_sixchunk = SingleFieldParamFuncFEInterpolator(V0, lagrangian, u_nn, θ0, 6)

  j1(θ) = l2_norm(interpolator_defchunk(θ))
  j2(θ) = l2_norm(interpolator_sixchunk(θ))

  grad_j1_θ = Zygote.gradient(j1, θ0)[1]
  grad_j2_θ = Zygote.gradient(j2, θ0)[1]
  @test grad_j1_θ == grad_j2_θ

  cdf_grad_j1_θ = cdf_gradient(j1, θ0, 1e-5)
  @test maximum(abs.(grad_j1_θ - cdf_grad_j1_θ)) < ϵ∇

  x_to_val(x) = u_nn(θ0)([x.data...])[1]
  @test interpolate(x_to_val, V0).free_values ≈ interpolator_defchunk(θ0)
end

@testset "it should work with Raviart-Thomas, Nedelec and vector-valued Lagrangian elements" begin
  obs_points = [[Point(x, y) for x in range(0, 1.0, 5), y in range(0, 1.0, 10)]...]
  θ0, u_nn = destructure(f64(Chain(Dense(2, 2, tanh), Dense(2, 2))))
  x_to_val(x) = VectorValue(u_nn(θ0)([x.data...]))

  # Raviart-Thomas elements
  rt_reffe = ReferenceFE(raviart_thomas, Float64, 1)
  rtV = FESpace(model, rt_reffe, conformity=:HDiv, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  rtU = TrialFESpace(rtV, VectorValue(1.0, 1.5))
  u0 = rand(num_free_dofs(rtU))

  rt_observer = FEObservationOperator(obs_points, rtU)
  @test rt_observer(u0) ≈ FEFunction(rtU, u0)(obs_points)

  j1(u) = l2_norm(rt_observer(u))
  test_gradient(j1, u0)

  rt_interpolator = SingleFieldParamFuncFEInterpolator(rtV, raviart_thomas, u_nn, θ0)
  @test interpolate(x_to_val, rtV).free_values ≈ rt_interpolator(θ0)

  j2(θ) = l2_norm(rt_interpolator(θ))
  test_gradient(j2, θ0)

  # Nedelec elements
  nc_reffe = ReferenceFE(nedelec, Float64, 0)
  ncV = TestFESpace(model, nc_reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  ncU = TrialFESpace(ncV, VectorValue(1.0, 2.0))
  u0 = rand(num_free_dofs(ncU))
  nc_observer = FEObservationOperator(obs_points, ncU)
  @test nc_observer(u0) ≈ FEFunction(ncU, u0)(obs_points)

  j3(u) = l2_norm(nc_observer(u))
  test_gradient(j3, u0)

  nc_interpolator = SingleFieldParamFuncFEInterpolator(ncV, nedelec, u_nn, θ0)
  @test interpolate(x_to_val, ncV).free_values ≈ nc_interpolator(θ0)

  j4(θ) = l2_norm(nc_interpolator(θ))
  test_gradient(j4, θ0)

  # Vector-valued Lagrangian elements
  vl_reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
  vlV = TestFESpace(model, vl_reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  vlU = TrialFESpace(vlV, VectorValue(1.0, 2.0))

  vl_interpolator = SingleFieldParamFuncFEInterpolator(vlU, lagrangian, u_nn, θ0)
  @test interpolate(x_to_val, vlU).free_values ≈ vl_interpolator(θ0)

  j5(θ) = l2_norm(vl_interpolator(θ))
  test_gradient(j5, θ0)
end

@testset "it should work with multi-field spaces" begin
  rtV = FESpace(model, ReferenceFE(raviart_thomas, Float64, 0),
    conformity=:HDiv, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  lgQ = FESpace(model, ReferenceFE(lagrangian, Float64, 1), conformity=:L2)
  rtU = TrialFESpace(rtV, VectorValue(1.2, 4.3))
  lgP = TrialFESpace(lgQ)
  X = MultiFieldFESpace([rtU, lgP])
  Y = MultiFieldFESpace([rtV, lgQ])

  uθ0, unn = destructure(f64(Chain(Dense(2, 2, tanh), Dense(2, 2))))
  pθ0, pnn = destructure(f64(Chain(Dense(2, 2, tanh), Dense(2, 1))))
  θ0 = vcat(uθ0, pθ0)
  u_interpolator = SingleFieldParamFuncFEInterpolator(rtU, raviart_thomas, unn, uθ0)
  p_interpolator = SingleFieldParamFuncFEInterpolator(lgP, lagrangian, pnn, pθ0)
  x_interpolator = MultiFieldParamFuncFEInterpolator(X, [u_interpolator, p_interpolator])

  function j1(θ)
    x⃗ = x_interpolator(θ)
    x⃗ ⋅ x⃗
  end
  test_gradient(j1, θ0)

  a((u, p), (v, q)) = ∫(v ⋅ u - (∇ ⋅ v) * p + q * (∇ ⋅ u))dΩ
  residual_form(xhs, yh) = a(xhs..., yh)
  residual_cal = ResidualCalculator(Y, (X,), residual_form)

  function j2(θ)
    x⃗ = x_interpolator(θ)
    r⃗ = residual_cal(x⃗)
    r⃗ ⋅ r⃗
  end
  test_gradient(j2, θ0)

  lgM = FESpace(model, ReferenceFE(lagrangian, Float64, 1))
  mθ0, mnn = destructure(f64(Chain(Dense(2, 2, tanh), Dense(2, 1))))
  m_interpolator = SingleFieldParamFuncFEInterpolator(lgM, lagrangian, mnn, mθ0)
  M = MultiFieldFESpace([lgM])
  xh = FEFunction(X, rand(num_free_dofs(X)))

  a((m,), (u, p), (v, q)) = ∫(v ⋅ (m * u) - (∇ ⋅ v) * p + q * (∇ ⋅ u))dΩ
  mres_form(mhs, yh) = a(mhs..., xh, yh)
  mres_cal = ResidualCalculator(Y, (M,), mres_form)

  function j3(θ)
    u⃗ = m_interpolator(θ)
    r⃗ = mres_cal(u⃗)
    r⃗ ⋅ r⃗
  end
  test_gradient(j3, mθ0)
end
