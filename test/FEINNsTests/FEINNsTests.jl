using Gridap, Mabla.FEINNs, Test

import Random, ForwardDiff
import Flux: Chain, Dense, f64
import Optimisers: destructure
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

  ul2err, uh1err = compute_l2_h1_norms(uh - u, dΩ)
  @test ul2err < ϵδ
  @test uh1err < ϵδ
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

  obs_points = [[Point(x, y) for x in 0:0.2:1.0, y in 0:0.2:1.0]..., Point(2e5, 1.0)]
  Random.seed!(100)
  Random.shuffle!(obs_points)
  obs_values = [û(x) for x in obs_points]

  p0 = Fill(0.0, 3)
  diri_interpolator = ParamFuncFEInterpolator(∂V0, p_x_to_u, p0)
  visc_interpolator = ParamFuncFEInterpolator(Ph, p_x_to_μ, p0)
  neum_interpolator = ParamFuncFEInterpolator(Ph, p_x_to_γ, p0)
  force_interpolator = ParamFuncFEInterpolator(Ph, p_x_to_f, p0)
  residual_cal = ResidualCalculator(V0, (Ph, Ph, Ph, ∂V0, V0), residual_form)
  obs_operator = FEObservationOperator(obs_points, V0)

  obs_values = filter_observation_values(obs_operator, obs_values)
  @test length(obs_points) == length(obs_values) + 1
  obs_points = obs_points[obs_operator.filtered_indices]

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
  @test norm(∂J_∂u_free_auto - ∂J_∂u_free_cdf, Inf) < ϵ∇

  ∂J_∂p_visc_cdf = cdf_gradient(p -> J(p, p⃗_neum, p⃗_force, p⃗_diri, u⃗_free), p⃗_visc)
  @test norm(∂J_∂p_visc_auto - ∂J_∂p_visc_cdf, Inf) < ϵ∇

  ∂J_∂p_neum_cdf = cdf_gradient(p -> J(p⃗_visc, p, p⃗_force, p⃗_diri, u⃗_free), p⃗_neum)
  @test norm(∂J_∂p_neum_auto - ∂J_∂p_neum_cdf, Inf) < ϵ∇

  ∂J_∂p_force_cdf = cdf_gradient(p -> J(p⃗_visc, p⃗_neum, p, p⃗_diri, u⃗_free), p⃗_force)
  @test norm(∂J_∂p_force_auto - ∂J_∂p_force_cdf, Inf) < ϵ∇

  ∂J_∂p_diri_cdf = cdf_gradient(p -> J(p⃗_visc, p⃗_neum, p⃗_force, p, u⃗_free), p⃗_diri)
  @test norm(∂J_∂p_diri_auto - ∂J_∂p_diri_cdf, Inf) < ϵ∇

  lf(f, v) = ∫(f * v)dΩ
  df = get_trial_fe_basis(Ph)
  @test assemble_matrix(lf(df, dv), Ph, V0) ≈ assemble_matrix(Gridap.jacobian(f -> lf(f, dv), fh), Ph, V0)
end

@testset "ResidualCalculator should work with manually provided gradients" begin
  u(x) = 2x[1] + x[1] * x[2] * x[2]
  f(x) = -x[1] + x[2]
  g(x) = ∇(u)(x)
  a(k, u, v) = ∫(∇(v) ⋅ (k * ∇(u)))dΩ
  l(v) = ∫(f * v)dΩ + ∫((n_Γ ⋅ g) * v)dΓ
  Ug = TrialFESpace(V0, u)
  res_form(ps, dv) = a(ps..., dv) - l(dv)
  Kh = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1))
  kgrad(ps, dk, dv) = a(dk, ps[2], dv)
  ugrad(ps, du, dv) = a(ps[1], du, dv)
  k_idx, u_idx = 1:num_free_dofs(Kh), num_free_dofs(Kh)+1:num_free_dofs(Kh)+num_free_dofs(Ug)
  res_cal_manu = ResidualCalculator(V0, (Kh, Ug), res_form, (kgrad, ugrad))
  res_cal_auto = ResidualCalculator(V0, (Kh, Ug), res_form)

  function loss_manu(θ)
    θk, θu = θ[k_idx], θ[u_idx]
    r = res_cal_manu(θk, θu)
    r ⋅ r
  end

  function loss_auto(θ)
    θk, θu = θ[k_idx], θ[u_idx]
    r = res_cal_auto(θk, θu)
    r ⋅ r
  end

  θ0 = rand(num_free_dofs(Kh) + num_free_dofs(Ug))
  gmanu = Zygote.gradient(loss_manu, θ0)[1]
  gauto = Zygote.gradient(loss_auto, θ0)[1]
  gcdf = cdf_gradient(loss_auto, θ0)

  @test norm(gauto - gcdf, Inf) < ϵ∇
  @test norm(gmanu - gauto, Inf) < ϵδ
end

@testset "ForwardAffineResidualCalculator should work" begin
  u(x) = 2x[1] + x[1] * x[2] * x[2]
  f(x) = -Δ(u)(x)
  g(x) = ∇(u)(x)
  a(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ
  l(v) = ∫(f * v)dΩ + ∫((n_Γ ⋅ g) * v)dΓ
  Ug = TrialFESpace(V0, u)
  uh = solve(AffineFEOperator(a, l, Ug, V0))
  res_form(u, dv) = a(u..., dv) - l(dv)
  grad_form(u, du, dv) = a(du, dv)
  udofs = rand(num_free_dofs(Ug))

  generic_residual_cal = ResidualCalculator(V0, (Ug,), res_form)
  generic_residual_cal_opt = ResidualCalculator(V0, (Ug,), res_form, (grad_form,))
  fwd_affine_residual_cal = ResidualCalculator(V0, Ug, a, l)

  function f_generic(u)
    r = generic_residual_cal(u)
    r ⋅ r
  end
  g_generic = Zygote.gradient(f_generic, udofs)[1]

  function f_generic_opt(u)
    r = generic_residual_cal_opt(u)
    r ⋅ r
  end
  g_generic_opt = Zygote.gradient(f_generic_opt, udofs)[1]

  function f_fwd_affine(u)
    r = fwd_affine_residual_cal(u)
    r ⋅ r
  end
  g_fwd_affine = Zygote.gradient(f_fwd_affine, udofs)[1]

  @test norm(g_generic - g_generic_opt, Inf) < ϵδ
  @test norm(g_generic - g_fwd_affine, Inf) < ϵδ
end

@testset "ImplicitInversor should work as expected" begin
  K0 = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  Kg = TrialFESpace(x -> 1.0, K0)

  ## sparse positive definite matrix
  A = assemble_matrix((u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ, Kg, K0)
  IA = inv(Matrix(A))
  inversor = ImplicitInversor(A)

  function j1(x)
    y = IA * x
    y ⋅ y
  end

  function j2(x)
    y = inversor(x)
    y ⋅ y
  end

  x₀ = rand(num_free_dofs(K0))
  (z1, (∂j1_∂x,)) = Zygote.withgradient(j1, x₀)
  (z2, (∂j2_∂x,)) = Zygote.withgradient(j2, x₀)
  @test abs(z1 - z2) < ϵδ
  @test norm(∂j1_∂x - ∂j2_∂x, Inf) < ϵδ

  ## randomly generated dense matrix
  Random.seed!(1)
  B = rand(size(A)...)
  IB = inv(B)
  inversor = ImplicitInversor(B)

  function j3(x)
    y = IB * x
    y ⋅ y
  end

  function j4(x)
    y = inversor(x)
    y ⋅ y
  end

  (z3, (∂j3_∂x,)) = Zygote.withgradient(j3, x₀)
  (z4, (∂j4_∂x,)) = Zygote.withgradient(j4, x₀)
  @test abs(z3 - z4) < ϵδ
  @test norm(∂j3_∂x - ∂j4_∂x, Inf) < ϵδ
end

@testset "it should be able to take gradient wrt neural network parameters on different FE spaces" begin
  Random.seed!(1)
  θ0, u_nn = destructure(f64(Chain(Dense(2, 2, tanh), Dense(2, 1))))

  interpolator = ParamFuncFEInterpolator(V0, u_nn, θ0)

  j(θ) = norm2(interpolator(θ))

  grad_j_θ = Zygote.gradient(j, θ0)[1]
  cdf_grad_j_θ = cdf_gradient(j, θ0)
  @test norm(grad_j_θ - cdf_grad_j_θ, Inf) < ϵ∇

  net = u_nn(θ0)
  x_to_val(x) = net([x...])[1]
  @test interpolate(x_to_val, V0).free_values ≈ interpolator(θ0)

  # ZeroMeanFESpace
  reffe = ReferenceFE(lagrangian, Float64, 1; space=:P)
  model = CartesianDiscreteModel((0, 2, 0, 4), (5, 5))
  P = FESpace(model, reffe, conformity=:L2, constraint=:zeromean)
  Q = TrialFESpace(P, 10.0)
  dΩ = Measure(Triangulation(model), 3)

  p_interpolator = ParamFuncFEInterpolator(Q, u_nn, θ0)
  @test interpolate(x_to_val, Q).free_values ≈ p_interpolator(θ0)

  a(u, v) = ∫(u * v)dΩ
  res_form((u,), v) = a(u, v)
  grad_form((u,), du, r̄h) = a(du, r̄h)
  res_calculator = ResidualCalculator(P, (Q,), res_form, (grad_form,))
  j1(θ) = norm2(res_calculator(p_interpolator(θ)))
  @test j1(θ0) == norm2(assemble_vector(v -> a(interpolate(x_to_val, Q), v), P))
  grad_j1_θ = Zygote.gradient(j1, θ0)[1]
  cdf_grad_j1_θ = cdf_gradient(j1, θ0)
  @test norm(grad_j1_θ - cdf_grad_j1_θ, Inf) < ϵ∇
end

@testset "it should work with Raviart-Thomas, Nedelec and vector-valued Lagrangian elements" begin
  obs_points = [[Point(x, y) for x in range(0, 1.0, 5), y in range(0, 1.0, 3)]...]
  θ0, u_nn = destructure(f64(Chain(Dense(2, 2, tanh), Dense(2, 2))))
  x_to_val(x) = VectorValue(u_nn(θ0)([x.data...]))

  # Raviart-Thomas elements
  rt_reffe = ReferenceFE(raviart_thomas, Float64, 1)
  rtV = FESpace(model, rt_reffe, conformity=:HDiv, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  rtU = TrialFESpace(rtV, VectorValue(1.0, 1.5))
  u0 = rand(num_free_dofs(rtU))

  rt_observer = FEObservationOperator(obs_points, rtU)
  @test rt_observer(u0) ≈ FEFunction(rtU, u0)(obs_points)

  j1(u) = norm2(rt_observer(u))
  test_gradient(j1, u0)

  rt_interpolator = ParamFuncFEInterpolator(rtV, u_nn, θ0)
  @test interpolate(x_to_val, rtV).free_values ≈ rt_interpolator(θ0)

  j2(θ) = norm2(rt_interpolator(θ))
  test_gradient(j2, θ0)

  # Nedelec elements
  nc_reffe = ReferenceFE(nedelec, Float64, 0)
  ncV = TestFESpace(model, nc_reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  ncU = TrialFESpace(ncV, VectorValue(1.0, 2.0))
  u0 = rand(num_free_dofs(ncU))
  nc_observer = FEObservationOperator(obs_points, ncU)
  @test nc_observer(u0) ≈ FEFunction(ncU, u0)(obs_points)

  j3(u) = norm2(nc_observer(u))
  test_gradient(j3, u0)

  nc_interpolator = ParamFuncFEInterpolator(ncV, u_nn, θ0)
  @test interpolate(x_to_val, ncV).free_values ≈ nc_interpolator(θ0)

  j4(θ) = norm2(nc_interpolator(θ))
  test_gradient(j4, θ0)

  # Vector-valued Lagrangian elements
  vl_reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 3)
  vlV = TestFESpace(model, vl_reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  vlU = TrialFESpace(vlV, VectorValue(1.0, 2.0))

  vl_interpolator = ParamFuncFEInterpolator(vlU, u_nn, θ0)
  @test interpolate(x_to_val, vlU).free_values ≈ vl_interpolator(θ0)

  u0 = rand(num_free_dofs(vlU))
  vl_observer = FEObservationOperator(obs_points, vlU)
  @test vl_observer(u0) ≈ FEFunction(vlU, u0)(obs_points)

  function j5(θ)
    u = vl_interpolator(θ)
    norm2(vl_observer(u))
  end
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
  xθ0 = vcat(uθ0, pθ0)
  u_interpolator = ParamFuncFEInterpolator(rtU, unn, uθ0)
  p_interpolator = ParamFuncFEInterpolator(lgP, pnn, pθ0)
  x_interpolator = MultiFieldParamFuncFEInterpolator(X, [u_interpolator, p_interpolator])

  lgM = FESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1))
  lgN = FESpace(model, ReferenceFE(lagrangian, Float64, 1))
  K = MultiFieldFESpace([lgM, lgN])
  mθ0, mnn = destructure(f64(Chain(Dense(2, 2, tanh), Dense(2, 2))))
  nθ0, nnn = destructure(f64(Chain(Dense(2, 2, tanh), Dense(2, 1))))
  kθ0 = vcat(mθ0, nθ0)
  m_interpolator = ParamFuncFEInterpolator(lgM, mnn, mθ0)
  n_interpolator = ParamFuncFEInterpolator(lgN, nnn, nθ0)
  k_interpolator = MultiFieldParamFuncFEInterpolator(K, [m_interpolator, n_interpolator])

  invκ = TensorValue(0.0, 1.0, 1.0, 0.0)
  a((m, n), (u, p), (v, q)) = ∫(v ⋅ (m .* u + invκ ⋅ u * n) - (∇ ⋅ v) * p + q * (∇ ⋅ u))dΩ
  residual_form(mhs, yh) = a(mhs..., yh)
  residual_cal1 = ResidualCalculator(Y, (K, X), residual_form)
  function j1(kθ, xθ)
    k, x = k_interpolator(kθ), x_interpolator(xθ)
    r = residual_cal1(k, x)
    r ⋅ r
  end
  ∂j_∂kθ_auto, ∂j_∂xθ_auto = Zygote.gradient(j1, kθ0, xθ0)
  ∂j_∂kθ_manu = cdf_gradient(kθ -> j1(kθ, xθ0), kθ0)
  ∂j_∂xθ_manu = cdf_gradient(xθ -> j1(kθ0, xθ), xθ0)
  @test norm(∂j_∂kθ_auto - ∂j_∂kθ_manu, Inf) < ϵ∇
  @test norm(∂j_∂xθ_auto - ∂j_∂xθ_manu, Inf) < ϵ∇

  ã((m, n), (u, p), (v, q)) = ∫(v ⋅ (m .* u + invκ ⋅ u * n))dΩ
  kgrad(ps, k, y) = ã(k, ps[2], y)
  xgrad(ps, x, y) = a(ps[1], x, y)
  residual_cal2 = ResidualCalculator(Y, (K, X), residual_form, (kgrad, xgrad))
  function j2(kθ, xθ)
    k, x = k_interpolator(kθ), x_interpolator(xθ)
    r = residual_cal2(k, x)
    r ⋅ r
  end
  ∂j_∂kθ_auto, ∂j_∂xθ_auto = Zygote.gradient(j2, kθ0, xθ0)
  @test norm(∂j_∂kθ_auto - ∂j_∂kθ_manu, Inf) < ϵ∇
  @test norm(∂j_∂xθ_auto - ∂j_∂xθ_manu, Inf) < ϵ∇

  # weighted residual calculator
  weights = [1.0, 2.0]
  ru_idx, rp_idx = 1:num_free_dofs(rtU), num_free_dofs(rtU)+1:num_free_dofs(X)

  function j3(kθ, xθ)
    k, x = k_interpolator(kθ), x_interpolator(xθ)
    r = residual_cal2(k, x)
    t = vcat(weights[1] .* r[ru_idx], weights[2] .* r[rp_idx])
    norm(t)
  end

  residual_cal3 = ResidualCalculator(Y, (K, X), residual_form, (kgrad, xgrad), weights)
  function j4(kθ, xθ)
    k, x = k_interpolator(kθ), x_interpolator(xθ)
    r = residual_cal3(k, x)
    norm(r)
  end

  j3val, (∂j3_∂kθ_auto, ∂j3_∂xθ_auto) = Zygote.withgradient(j3, kθ0, xθ0)
  j4val, (∂j4_∂kθ_auto, ∂j4_∂xθ_auto) = Zygote.withgradient(j4, kθ0, xθ0)
  ∂j4_∂kθ_manu = cdf_gradient(kθ -> j4(kθ, xθ0), kθ0)
  ∂j4_∂xθ_manu = cdf_gradient(xθ -> j4(kθ0, xθ), xθ0)
  @test j3val ≈ j4val
  @test norm(∂j3_∂kθ_auto - ∂j4_∂kθ_auto, Inf) ≈ 0.0
  @test norm(∂j3_∂xθ_auto - ∂j4_∂xθ_auto, Inf) ≈ 0.0
  @test norm(∂j4_∂kθ_manu - ∂j4_∂kθ_auto, Inf) < ϵ∇
  @test norm(∂j4_∂xθ_manu - ∂j4_∂xθ_auto, Inf) < ϵ∇
end

@testset "composite interpolator should work as expected" begin
  θ0, u_nn = destructure(f64(Chain(Dense(2, 4, tanh), Dense(4, 1))))

  interpolator = ParamFuncFEInterpolator(V0, u_nn, θ0)
  Φ(x) = x[1] * (1 - x[1]) * x[2]^2
  cmpi = CompositeParamFuncFEInterpolator(interpolator, Φ)
  j1(θ) = norm2(cmpi(θ))

  v = map(Φ, eachslice(interpolator.node_coords; dims=2))
  j2(θ) = norm2(v .* vec(u_nn(θ)(interpolator.node_coords)))

  l1, ∂j1_∂θ = Zygote.withgradient(j1, θ0)
  l2 = j2(θ0)
  ∂j2_∂θ = ForwardDiff.gradient(j2, θ0)
  @test l1 == l2
  @test ∂j1_∂θ[1] ≈ ∂j2_∂θ
end

@testset "it should compute the gradient of the PDE constrained loss correctly" begin
  U0, ∂V0 = TrialFESpace(V0, 0.0), DirichletFESpace(V0)
  Ph = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1))
  ∂Qh = TestFESpace(Γ, ReferenceFE(lagrangian, Float64, 1))

  û(x) = sinpi(x[1])cospi(x[2])
  obs_points = [[Point(x, y) for x in 0:0.25:1.0, y in 0:0.25:1.0]...]
  obs_values = [û(x) for x in obs_points]

  obs_operator = FEObservationOperator(obs_points, U0)

  function total_loss(ps, u)
    e = obs_values - obs_operator(u, ps[4])
    norm(e) + 1e-1 * norm(ps[1], 1) + 1e-2 * norm(ps[2], 2) + 1e-3norm(ps[3], 3)
  end

  a(μh, uh, vh) = ∫(∇(vh) ⋅ (μh * ∇(uh)))dΩ
  l(μh, fh, γh, ∂uh, vh) = ∫(fh * vh)dΩ + ∫(γh * vh)dΓ - ∫(∇(vh) ⋅ (μh * ∇(∂uh)))dΩ

  bilinear_form(ps, u, v) = a(ps[1], u, v)
  linear_form(ps, v) = l(ps[1], ps[2], ps[3], ps[4], v)

  Random.seed!(100)
  μh = FEFunction(Ph, rand(num_free_dofs(Ph)))
  fh = FEFunction(Ph, rand(num_free_dofs(Ph)))
  γh = FEFunction(∂Qh, rand(num_free_dofs(∂Qh)))
  ∂uh = FEFunction(∂V0, rand(num_free_dofs(∂V0)))

  Ûg = TrialFESpace(∂uh.free_values, V0)
  â(u, v) = ∫(∇(v) ⋅ (μh * ∇(u)))dΩ
  l̂(v) = ∫(fh * v)dΩ + ∫(γh * v)dΓ
  ûh = solve(AffineFEOperator(â, l̂, Ûg, V0))

  μgrad(ps, μ, u, v) = a(μ, u + ps[4], v)
  fgrad(ps, f, u, v) = ∫(-1.0 * f * v)dΩ
  γgrad(ps, γ, u, v) = ∫(-1.0 * γ * v)dΓ
  ∂ugrad(ps, ∂u, u, v) = ∫(∇(v) ⋅ (ps[1] * ∇(∂u)))dΩ

  grad_forms = (μgrad, fgrad, γgrad, ∂ugrad)
  interpolation_spaces = (Ph, Ph, ∂Qh, ∂V0)

  pde_constrained_loss_manu_grad = PDEConstrainedLoss(
    bilinear_form, linear_form, U0, V0, total_loss, interpolation_spaces;
    grad_forms=grad_forms)

  loss_manu_grad(uμ, uf, uγ, u∂u) = pde_constrained_loss_manu_grad(uμ, uf, uγ, u∂u)

  jv, ∂j_∂ps = Zygote.withgradient(loss_manu_grad, μh.free_values, fh.free_values, γh.free_values, ∂uh.free_values)
  jv̂ = total_loss((μh.free_values, fh.free_values, γh.free_values, ∂uh.free_values), ûh.free_values)
  @test jv̂ ≈ jv

  ∂j_∂μ_auto, ∂j_∂f_auto, ∂j_∂γ_auto, ∂j_∂∂u_auto = ∂j_∂ps
  ∂j_∂μ_manu = cdf_gradient(μ -> loss_manu_grad(μ, fh.free_values, γh.free_values, ∂uh.free_values), μh.free_values)
  ∂j_∂f_manu = cdf_gradient(f -> loss_manu_grad(μh.free_values, f, γh.free_values, ∂uh.free_values), fh.free_values)
  ∂j_∂γ_manu = cdf_gradient(γ -> loss_manu_grad(μh.free_values, fh.free_values, γ, ∂uh.free_values), γh.free_values)
  ∂j_∂∂u_manu = cdf_gradient(∂u -> loss_manu_grad(μh.free_values, fh.free_values, γh.free_values, ∂u), ∂uh.free_values)
  @test norm(∂j_∂μ_auto - ∂j_∂μ_manu, Inf) < ϵ∇
  @test norm(∂j_∂f_auto - ∂j_∂f_manu, Inf) < ϵ∇
  @test norm(∂j_∂γ_auto - ∂j_∂γ_manu, Inf) < ϵ∇
  @test norm(∂j_∂∂u_auto - ∂j_∂∂u_manu, Inf) < ϵ∇

  ## TO-DO
  # There is an issue with `Gridap.gradient` when computing the gradient of the loss
  # wrt the Neumann value using the residual form. So, we remove the Neumann value.
  linear_form2(ps, v) = l(ps[1], ps[2], γh, ps[3], v)
  function total_loss2((μ, f, ∂u), u)
    e = obs_values - obs_operator(u, ∂u)
    norm(e) + 1e-1 * norm(μ, 1) + 1e-2 * norm(f, 2) + 1e-3norm(γh.free_values, 3)
  end
  interpolation_spaces = (Ph, Ph, ∂V0)
  pde_constrained_loss_auto_grad = PDEConstrainedLoss(
    bilinear_form, linear_form2, U0, V0, total_loss2, interpolation_spaces;
    sym_bilinear=true)
  loss_auto_grad(uμ, uf, u∂u) = pde_constrained_loss_auto_grad(uμ, uf, u∂u)

  ∂j_∂μ_auto, ∂j_∂f_auto, ∂j_∂∂u_auto =
    Zygote.gradient(loss_auto_grad, μh.free_values, fh.free_values, ∂uh.free_values)
  @test norm(∂j_∂μ_auto - ∂j_∂μ_manu, Inf) < ϵ∇
  @test norm(∂j_∂f_auto - ∂j_∂f_manu, Inf) < ϵ∇
  @test norm(∂j_∂∂u_auto - ∂j_∂∂u_manu, Inf) < ϵ∇
end

@testset "it should work with linear constrained FE spaces" begin
  û(x) = sin(4 * x[1] + 0.4) * cos(5 * x[2] + 0.7)
  model = CartesianDiscreteModel((0, 1, 0, 1), (2, 2))
  reffe = ReferenceFE(lagrangian, Float64, 1)
  dΩ = Measure(Triangulation(model), 2)

  V = FESpace(model, reffe, conformity=:H1, dirichlet_tags=[6, 7, 8])
  sDOF_to_dof = [1, 5, -2]
  sDOF_to_dofs = Table([[-1, 4], [4, 6], [-1, -3]])
  sDOF_to_coeffs = Table([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
  Vc = FESpaceWithLinearConstraints(
    sDOF_to_dof,
    sDOF_to_dofs,
    sDOF_to_coeffs,
    V)
  Uc = TrialFESpace(Vc, û)

  Random.seed!(100)
  network = f64(Chain(Dense(2, 2, tanh), Dense(2, 1)))
  θ0, unn = destructure(network)

  interpolator = ParamFuncFEInterpolator(Uc, unn, θ0)
  a(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ
  res_form((u,), v) = a(u, v)
  grad_form((u,), du, r̄h) = a(du, r̄h)
  res_calculator = ResidualCalculator(Vc, (Uc,), res_form, (grad_form,))

  uh_ref = interpolate(x -> network([x...])[1], Uc)
  uh_act = FEFunction(Uc, interpolator(θ0))
  @test norm(uh_ref.free_values - uh_act.free_values, Inf) < ϵδ
  @test ∑(∫(abs2(uh_ref - uh_act))dΩ) < ϵδ

  loss(θ) = norm2(res_calculator(interpolator(θ)))
  vauto, (gauto,) = Zygote.withgradient(loss, θ0)
  vmanu = norm2(assemble_vector(v -> a(uh_ref, v), Vc))
  gmanu = cdf_gradient(loss, θ0)
  @test vauto == vmanu
  @test norm(gauto - gmanu, Inf) < ϵ∇
end
