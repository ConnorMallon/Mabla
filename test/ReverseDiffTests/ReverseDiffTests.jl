using Mabla.ReverseDiff
using Gridap
using Test

include("helpers.jl")


const ϵ = 1e-10
model, V0, Ω, dΩ, Γ, dΓ, n_Γ, dv = init_model(3)


@testset "it should solve the direct problem correctly" begin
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
  a(uh, μh, vh) = ∫(∇(vh) ⋅ (μh * ∇(uh)))dΩ
  l(γh, fh, vh) = ∫(γh * vh)dΓ + ∫(fh * vh)dΩ
  uh_phs_to_rh(uh, μh, γh, fh) = a(uh, μh, dv) - l(γh, fh, dv)
  # The residual should be such that it gets the parameters first
  # and the uh and vh last
  # We can also make it more general, assuming that the first argument
  # is a tuple with all the parametric functions, e.g.,
  function phs_uh_to_rh(ph, uh)
    μh, γh, fh = ph
    return a(uh, μh, dv) - l(γh, fh, dv)
  end

  #
  Ug = TrialFESpace(V0, 0.0)
  ∂Ug = DirichletFESpace(Ug)
  Ph = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1))

  obs_points = [[Point(x, y) for x in 0:0.2:1.0, y in 0:0.2:1.0]...]
  obs_values = [û(x) for x in obs_points]

  diri_interpolator = ParamFunctionInterpolator(∂Ug, p_x_to_u)
  visc_interpolator = ParamFunctionInterpolator(Ph, p_x_to_μ)
  neum_interpolator = ParamFunctionInterpolator(Ph, p_x_to_γ)
  force_interpolator = ParamFunctionInterpolator(Ph, p_x_to_f)
  uh_instantiator = FEFunctionInstantiator(Ug)
  μh_instantiator = FEFunctionInstantiator(Ph)
  γh_instantiator = FEFunctionInstantiator(Ph)
  fh_instantiator = FEFunctionInstantiator(Ph)
  residual_cal = ResidualCalculator(uh_phs_to_rh, V0)
  obs_operator = FEObservationOperator(obs_points, Ug)

  function J(u⃗_free, p⃗_diri, p⃗_visc, p⃗_neum, p⃗_force)
    u⃗_diri = diri_interpolator(p⃗_diri)
    uh = uh_instantiator(u⃗_free, u⃗_diri)
    μh = (μh_instantiator ∘ visc_interpolator)(p⃗_visc)
    γh = (γh_instantiator ∘ neum_interpolator)(p⃗_neum)
    fh = (fh_instantiator ∘ force_interpolator)(p⃗_force)
    r⃗ = residual_cal(uh, μh, γh, fh)
    e⃗ = obs_operator(u⃗_free, u⃗_diri) - obs_values
    0.5(r⃗ ⋅ r⃗ + e⃗ ⋅ e⃗)
  end

  u⃗_free = rand(num_free_dofs(Ug))
  p⃗_diri, p⃗_visc, p⃗_neum, p⃗_force = rand(3) .+ 0.5, rand(3) .+ 0.5, rand(3) .+ 0.5, rand(3) .+ 0.5
  results = Zygote.withgradient(J, u⃗_free, p⃗_diri, p⃗_visc, p⃗_neum, p⃗_force)
  ∂J_∂u_free_auto, ∂J_∂p_diri_auto, ∂J_∂p_visc_auto, ∂J_∂p_neum_auto, ∂J_∂p_force_auto = results.grad

  u⃗_diri = interpolate_param_function(p_x_to_u, p⃗_diri, ∂Ug)
  uh = FEFunction(Ug, u⃗_free, u⃗_diri)
  μh = FEFunction(Ph, interpolate_param_function(p_x_to_μ, p⃗_visc, Ph))
  γh = FEFunction(Ph, interpolate_param_function(p_x_to_γ, p⃗_neum, Ph))
  fh = FEFunction(Ph, interpolate_param_function(p_x_to_f, p⃗_force, Ph))

  K_diri = assemble_matrix((u, v) -> a(u, μh, v), ∂Ug, Ug)
  K_free = assemble_matrix((u, v) -> a(u, μh, v), Ug, Ug)
  r⃗ = assemble_vector(uh_phs_to_rh(uh, μh, γh, fh), V0)
  r̂ = K_free * u⃗_free + K_diri * u⃗_diri - assemble_vector(l(γh, fh, dv), V0)
  @test r⃗ ≈ r̂

  W_free, W_diri = get_dofs_weights_matrix(uh, obs_points)
  e⃗ = W_free * uh.free_values + W_diri * uh.dirichlet_values - obs_values
  ∂J_∂u_free_manu = K_free' * r⃗ + W_free' * e⃗
  @test ∂J_∂u_free_manu ≈ ∂J_∂u_free_auto

  ∂p_diri = compute_param_jacobian(p_x_to_u, p⃗_diri, ∂Ug)
  ∂J_∂p_diri_manu = ∂p_diri * (K_diri' * r⃗ .+ W_diri' * e⃗)
  @test ∂J_∂p_diri_manu ≈ ∂J_∂p_diri_auto

  μh_to_rh(μ) = uh_phs_to_rh(uh, μ, γh, fh)
  ∂J_∂p_visc_manu = compute_∂J_∂p(p_x_to_μ, p⃗_visc, μh_to_rh, r⃗, Ph, V0)
  @test ∂J_∂p_visc_manu ≈ ∂J_∂p_visc_auto

  γh_to_rh(γ) = uh_phs_to_rh(uh, μh, γ, fh)
  ∂J_∂p_neum_manu = compute_∂J_∂p(p_x_to_γ, p⃗_neum, γh_to_rh, r⃗, Ph, V0)
  @test ∂J_∂p_neum_manu ≈ ∂J_∂p_neum_auto

  fh_to_rh(f) = uh_phs_to_rh(uh, μh, γh, f)
  ∂J_∂p_force_manu = compute_∂J_∂p(p_x_to_f, p⃗_force, fh_to_rh, r⃗, Ph, V0)
  @test ∂J_∂p_force_manu ≈ ∂J_∂p_force_auto
end
