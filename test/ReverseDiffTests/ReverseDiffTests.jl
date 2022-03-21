using Mabla.ReverseDiff
using Gridap
import Gridap.FESpaces: interpolate_everywhere!
import FillArrays: Fill
import Gridap.Arrays: autodiff_array_jacobian

using Test

# ## FE Model Definition
domain = (0, 1, 0, 1)
npar = 10
ncells = (npar, npar)
model = CartesianDiscreteModel(domain, ncells)
f(x) = x[1] + x[2]

# ### FE Space for Parametric Function
order = 1
reffe = ReferenceFE(lagrangian, Float64, order)
P = TestFESpace(model, reffe; conformity=:H1)

# ### FE Space for objective function
order = 3
reffe = ReferenceFE(lagrangian, Float64, order)
V0 = TestFESpace(model, reffe; conformity=:H1, dirichlet_tags="boundary")
dv = get_fe_basis(V0)
Ug = TrialFESpace(V0, 0.0)
du = get_trial_fe_basis(Ug);

# ### Domain and PDE residual
Ω = Triangulation(model)
dΩ = Measure(Ω, order * 2)

a(uh, ph, vh) = ∫(∇(vh) ⋅ (ph * ∇(uh)))dΩ
l(vh) = ∫(f * vh)dΩ
r(uh, ph, vh) = a(uh, ph, vh) - l(vh)
uh_ph_to_rh(uh, ph) = r(uh, ph, dv)

# ## Definition of Parametric Function
# ### Parametric function definition
pf(p, x) = p[1] + p[2] * p[2] * x[1] + p[3] * p[3] * p[3] * x[2]

# ### Parametric function interpolation
function interpolate_param_function(pf, params, Ph)
  free_vals = Vector{eltype(params)}(undef, num_free_dofs(Ph))
  fixed_vals = Vector{eltype(params)}(undef, num_dirichlet_dofs(Ph))
  return interpolate_everywhere!(x -> pf(params, x), free_vals, fixed_vals, Ph)
end

# ## Reference Gradient Functions
# ### Gradient of `J` with respect to `u⃗`
function ∂J_∂u⃗_by_hand(u⃗)
  ph = interpolate_param_function(pf, p⃗, P)
  uh = FEFunction(Ug, u⃗)
  A = assemble_matrix(a(du, ph, dv), Ug, V0)
  r⃗ = assemble_vector(r(uh, ph, dv), V0)
  2 .* A' * r⃗
end

# ### Gradient of `J` with respect to `p⃗`
function ∂J_∂p⃗_by_hand(p⃗)
  cell_params = Fill(p⃗, num_cells(Ω))
  p_to_ph(p⃗) = interpolate_param_function(pf, p⃗, P)
  uh = FEFunction(Ug, u⃗)
  ph = p_to_ph(p⃗)

  function cell_params_to_residual(cell_params)
    get_array(r(uh, p_to_ph(cell_params.value), dv))
  end

  ∂rh_∂p⃗ = autodiff_array_jacobian(cell_params_to_residual, cell_params)
  r⃗ = assemble_vector(r(uh, ph, dv), V0)
  rh = FEFunction(V0, r⃗)
  cell_rh_dofs = get_cell_dof_values(rh)

  ∂J_∂p⃗ = sum(lazy_map(*, lazy_map(transpose, ∂rh_∂p⃗), cell_rh_dofs))
  @. ∂J_∂p⃗ = 2 * ∂J_∂p⃗
  ∂J_∂p⃗
end

# ## Initial Values for Parameters and Free DoFs
u⃗ = 1 / npar .* ones(num_free_dofs(Ug))
p⃗ = [1.0, 5.0, 3.0];

# ## Cost Function
function J(u⃗, p⃗)
  uh = TrialFunctionArgs(Ug)(u⃗)
  ph = ParamFunctionArgs(P, pf)(p⃗)
  rh = ResidualCalculatorArgs(uh_ph_to_rh)(uh, ph)
  r⃗ = ResidualAssemblyArgs(V0)(rh)
  r⃗ ⋅ r⃗
end

# ## Validation and Comparison
ϵ = 1e-10

# ### Validate `Zygote` gradient equals gradient by hand
@testset "take gradient of cost function w.r.t u and p using reverse diff" begin
  ∂J_∂u⃗_hand = ∂J_∂u⃗_by_hand(u⃗)
  ∂J_∂p⃗_hand = ∂J_∂p⃗_by_hand(p⃗)

  import Zygote: gradient as zy_grad
  ∂J_∂u⃗_zyge, ∂J_∂p⃗_zyge = zy_grad(J, u⃗, p⃗)

  @test ∂J_∂u⃗_hand ≈ ∂J_∂u⃗_zyge
  @test ∂J_∂p⃗_hand ≈ ∂J_∂p⃗_zyge

  @test sum(abs.(∂J_∂u⃗_hand - ∂J_∂u⃗_zyge)) < ϵ
  @test sum(abs.(∂J_∂p⃗_hand - ∂J_∂p⃗_zyge)) < ϵ
end
