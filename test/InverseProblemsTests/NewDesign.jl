using Gridap
using Mabla.ReverseDiff
using Test


file= "home/santiago/github/badialab/Mabla.jl/test/ReverseDiffTests/square.msh"
file= "~/github/badialab/Mabla.jl"
order = 2

reffe = ReferenceFE(lagrangian, Float64, order)
model = GmshDiscreteModel(file)
V0 = TestFESpace(model, reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
Ω = Triangulation(model)
dΩ = Measure(Ω, 2 * order)
Γ = BoundaryTriangulation(Ω, tags=["neumann_surface"])
dΓ = Measure(Γ, 2 * order)
n_Γ = get_normal_vector(Γ)
dv = get_fe_basis(V0)


û(x) = p_x_to_u(5 .* rand(3) .+ 0.5, x)

# p in this case a 3-component array

p_x_to_u(p, x) = p[1] * x[1] + p[2] * x[1] * x[2] + p[3] * x[1] * x[1]
p_x_to_μ(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]
p_x_to_γ(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]
p_x_to_f(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]

Ug = TrialFESpace(V0, 0.0)
∂Ug = DirichletFESpace(Ug)
Ph = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1))

a(μh, uh, vh) = ∫(∇(vh) ⋅ (μh * ∇(uh)))dΩ
l(γh, fh, vh) = ∫(γh * vh)dΓ + ∫(fh * vh)dΩ
uh_phs_to_rh(uh, μh, γh, fh) = a(uh, μh, dv) - l(γh, fh, dv)

# The need for two different separated types
# seems to be that we have 2 possibilities

# I propose:
# p_x =  (p_x_to_μ, p_x_to_γ, p_x_to_f)
# Phs = (Ph, Ph, Ph)
# Phs = (∂Ug, Ph, Ph, Ph)
# phs = param_fe_function.(p_x,Phs) # everywhere -> ParamFEFunction
# uh = param_fe_function(p_x_to_u,u_free,Vh) # dirichlet -> ParamFEFunction
#
# r⃗ = param_residual(phs_uh_to_rh, phs, uh) # -> ResidualCalculator
# (always ph first uh second)

# I propose a struct that would deal with all possible cases in ParamFunction.jl

# I propose the following residual expression (see how we deal with Dirichlet)

function ph_to_rh(phs,dv) # phs must be a tuple with ParamFEFunction's

  uh, ∂uh, μh, γh, fh = phs

  a(μh, uh, vh) = ∫(∇(vh) ⋅ (μh * ∇(uh)))dΩ
  l(γh, fh, vh) = ∫(γh * vh)dΓ + ∫(fh * vh)dΩ

  return a(uh + ∂uh, μh, dv) - l(γh, fh, dv)

end


function J(p⃗)
  u⃗_free, p⃗_diri, p⃗_visc, p⃗_neum, p⃗_force = p⃗
  Phs = (Ug, ∂Ug, Ph, Ph, Ph)
  phs = param_function.(p_x,Phs) # everywhere -> ParamFunction
  r⃗ = param_residual(phs__to_rh, V0) # -> ResidualCalculator
  e⃗ = obs_operator(u⃗_free, u⃗_diri) - obs_values
  0.5(r⃗ ⋅ r⃗ + e⃗ ⋅ e⃗)
end

# I would say that this part about observation is already ok
# I haven't modified the code below, I would like to agree with the part above

obs_points = [[Point(x, y) for x in 0:0.2:1.0, y in 0:0.2:1.0]...]
obs_values = [û(x) for x in obs_points]


obs_operator = FEObservationOperator(obs_points, Ug)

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

# Alternative

function ph_un_to_rh(ph, uh, fh)
  μh, γh = ph
  a(uh, μh, dv) - l(γh, fh, dv)
end

residual_cal = ResidualCalculator(uh_phs_to_rh, V0)

function J(u⃗_free, p⃗)
  u_free, p⃗_diri, p⃗_visc, p⃗_neum, p⃗_force = p⃗
  u⃗_diri = diri_interpolator(p⃗_diri)
  uh = uh_instantiator(u⃗_free, u⃗_diri)
  μh = (μh_instantiator ∘ visc_interpolator)(p⃗_visc)
  γh = (γh_instantiator ∘ neum_interpolator)(p⃗_neum)
  fh = (fh_instantiator ∘ force_interpolator)(p⃗_force)
  ph = (μh, γh, fh)
  r⃗ = residual_cal(uh, ph)
  e⃗ = obs_operator(u⃗_free, u⃗_diri) - obs_values
  0.5(r⃗ ⋅ r⃗ + e⃗ ⋅ e⃗)
end

u⃗_free = rand(num_free_dofs(Ug))
p⃗ = rand(3) .+ 0.5, rand(3) .+ 0.5, rand(3) .+ 0.5, rand(3) .+ 0.5
results = Zygote.withgradient(J, u⃗_free, p⃗)
∂J_∂u_free_auto, ∂J_∂p_diri_auto, ∂J_∂p_visc_auto, ∂J_∂p_neum_auto, ∂J_∂p_force_auto = results.grad
