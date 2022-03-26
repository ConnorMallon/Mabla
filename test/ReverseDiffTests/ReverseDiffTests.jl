using Mabla.ReverseDiff
using Gridap
using Test

import Gridap.CellData: make_inverse_table, _point_to_cell!, _point_to_cell_cache
import Gridap.CellData: KDTreeSearch, get_data
import Gridap.FESpaces: interpolate_everywhere!, get_fe_space
import FillArrays: Fill
import Gridap.Arrays: autodiff_array_jacobian, inverse_map, array_cache, getindex!
import SparseArrays: sparse
import Zygote


# ## FE Model Definition
domain = (0, 1, 0, 1)
npar = 15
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
rh(uh, ph, vh) = a(uh, ph, vh) - l(vh)
uh_ph_to_rh(uh, ph) = rh(uh, ph, dv)

# ## Definition of Parametric Function
# ### Parametric function definition
pf(p, x) = p[1] + p[2] * p[2] * x[1] + p[3] * p[3] * p[3] * x[2]

# ### Parametric function interpolation
function interpolate_param_function(pf, params, Ph)
  free_vals = Vector{eltype(params)}(undef, num_free_dofs(Ph))
  fixed_vals = Vector{eltype(params)}(undef, num_dirichlet_dofs(Ph))
  return interpolate_everywhere!(x -> pf(params, x), free_vals, fixed_vals, Ph)
end

# ## Observation Points and Values
δx, δy = 1.0 / npar * 0.9, 1.0 / npar * 1.1
û(x) = x[1]^3 + x[2]^3
obs_points = [[Point(x, y) for x in 0:δx:1.0, y in 0:δy:1.0]...]
obs_values = [û(x) for x in obs_points];

# ## Reference Gradient Functions
# ### Gradient of `J` w.r.t. `u⃗` contributed by PDE residual
function ∂J_∂u⃗_res_by_hand(u⃗, p⃗)
  ph = interpolate_param_function(pf, p⃗, P)
  uh = FEFunction(Ug, u⃗)
  A = assemble_matrix(a(du, ph, dv), Ug, V0)
  r⃗ = assemble_vector(rh(uh, ph, dv), V0)
  A' * r⃗
end

# ### Gradient of `J` w.r.t. `u⃗` contributed by observation misfit
function get_dofs_weights_matrix(f, points)
  Ω = get_triangulation(f)
  Ug = get_fe_space(f)
  cell_basis = get_data(get_fe_basis(Ug.space))
  cache = _point_to_cell_cache(KDTreeSearch(), Ω)
  x_to_cell(x) = _point_to_cell!(cache, x)
  point_to_cell = map(x_to_cell, obs_points)
  cell_to_points, _ = make_inverse_table(point_to_cell, num_cells(Ω))
  cell_to_xs = lazy_map(Broadcasting(Reindex(points)), cell_to_points)
  cell_map = get_cell_map(Ω)
  inv_map = lazy_map(inverse_map, cell_map)
  cell_xs_at_ref_space = lazy_map(evaluate, inv_map, cell_to_xs)
  cell_to_weights = lazy_map(evaluate, cell_basis, cell_xs_at_ref_space)
  assemble_dof_weights_matrix(length(points), cell_to_weights, cell_to_points, Ug)
end

function assemble_dof_weights_matrix(npoints, cell_to_weights, cell_to_points, Ug)
  cell_to_dof_ids = get_cell_dof_ids(Ug)
  idxdofs, idxdofspoints, dofentries = Int64[], Int64[], Float64[]
  idxdirs, idxdirspoints, direntries = Int64[], Int64[], Float64[]

  function assemble_cell_wisely(weights, ipoints, dof_ids)
    if isempty(weights)
      return
    end

    npts, ndofs = size(weights)
    for ipt in 1:npts
      for idof in 1:ndofs
        if dof_ids[idof] > 0
          append!(idxdofs, dof_ids[idof])
          append!(idxdofspoints, ipoints[ipt])
          append!(dofentries, weights[ipt, idof])
        else
          append!(idxdirs, -dof_ids[idof])
          append!(idxdirspoints, ipoints[ipt])
          append!(direntries, weights[ipt, idof])
        end
      end
    end
  end
  map(assemble_cell_wisely, cell_to_weights, cell_to_points, cell_to_dof_ids)

  ndofs, ndirs = num_free_dofs(Ug), num_dirichlet_dofs(Ug)
  FW = sparse(idxdofspoints, idxdofs, dofentries, npoints, ndofs)
  DW = sparse(idxdirspoints, idxdirs, direntries, npoints, ndirs)
  return FW, DW
end

function ∂J_∂u⃗_obs_by_hand(u⃗)
  uh = FEFunction(Ug, u⃗)
  FW, DW = get_dofs_weights_matrix(uh, obs_points)
  e⃗ = zeros(length(obs_values))
  e⃗ .= FW * uh.free_values .+ DW * uh.dirichlet_values .- obs_values
  FW' * e⃗
end

# ### Gradient of `J` with respect to `p⃗`
function ∂J_∂p⃗_by_hand(u⃗, p⃗)
  cell_params = Fill(p⃗, num_cells(Ω))
  p_to_ph(p⃗) = interpolate_param_function(pf, p⃗, P)
  uh = FEFunction(Ug, u⃗)
  ph = p_to_ph(p⃗)

  function cell_params_to_residual(cell_params)
    get_array(rh(uh, p_to_ph(cell_params.value), dv))
  end

  ∂rh_∂p⃗ = autodiff_array_jacobian(cell_params_to_residual, cell_params)
  r⃗ = assemble_vector(rh(uh, ph, dv), V0)
  cell_rh_dofs = get_cell_dof_values(FEFunction(V0, r⃗))

  sum(lazy_map(*, lazy_map(transpose, ∂rh_∂p⃗), cell_rh_dofs))
end

# ## Initial Values for Parameters and Free DoFs
u⃗ = 1 / npar .* ones(num_free_dofs(Ug))
p⃗ = [1.0, 5.0, 3.0]
uh = FEFunction(Ug, u⃗);

# ## Cost Function
uh_instantiator = FEFunctionInstantiator(Ug)
ph_instantiator = FEFunctionInstantiator(P)
param_args = ParameterizedFunctionArgs(P, pf)
residual_cal = ResidualCalculator(uh_ph_to_rh)
residual_assem = ResidualAssembler(V0)
obs_operator = FEObservationOperator(obs_points, Ug)

function J(u⃗, p⃗)
  uh = uh_instantiator(u⃗)
  ph = (ph_instantiator ∘ param_args)(p⃗)
  rh = residual_cal(uh, ph)
  r⃗ = residual_assem(rh)
  e⃗ = obs_operator(u⃗) - obs_values
  0.5(r⃗ ⋅ r⃗ + e⃗ ⋅ e⃗)
end

# ## Validation
ϵ = 1e-10

@testset "hand-computed observation misfit gradient should be correct" begin
  vals_gridap = uh(obs_points)
  FW, DW = get_dofs_weights_matrix(uh, obs_points)
  @test vals_gridap ≈ FW * uh.free_values + DW * uh.dirichlet_values
  @test vals_gridap ≈ FEObservationOperator(obs_points, Ug)(u⃗)
end

@testset "it should compute correct gradient of cost function using reverse diff" begin
  ∂J_∂u⃗_hand = ∂J_∂u⃗_res_by_hand(u⃗, p⃗) + ∂J_∂u⃗_obs_by_hand(u⃗)
  ∂J_∂p⃗_hand = ∂J_∂p⃗_by_hand(u⃗, p⃗)

  ∂J_∂u⃗_zyge, ∂J_∂p⃗_zyge = Zygote.gradient(J, u⃗, p⃗)

  @test ∂J_∂u⃗_hand ≈ ∂J_∂u⃗_zyge
  @test ∂J_∂p⃗_hand ≈ ∂J_∂p⃗_zyge

  @test sum(abs.(∂J_∂u⃗_hand - ∂J_∂u⃗_zyge)) < ϵ
  @test sum(abs.(∂J_∂p⃗_hand - ∂J_∂p⃗_zyge)) < ϵ
end

@testset "it should evaluate cost function correctly" begin
  ph = interpolate_param_function(pf, p⃗, P)
  r⃗ = assemble_vector(rh(uh, ph, dv), V0)
  e⃗ = uh(obs_points) - obs_values
  J_hand = 0.5(r⃗ ⋅ r⃗ + e⃗ ⋅ e⃗)
  J_zygt = Zygote.withgradient(J, u⃗, p⃗).val
  @test J_hand - J_zygt < ϵ
end

@testset "it should work expectedly with multi-triangulation problems" begin
  function compute_gradients()
    # Exact solution
    û(x) = x[1] * x[1] + x[1]
    h(x) = ∇(û)(x)[1]
    f(x) = -Δ(û)(x)

    # ### FE space
    model = CartesianDiscreteModel((0, 1), (10,))
    order = 2
    labels = get_face_labeling(model)
    add_tag_from_tags!(labels, "dirichlet", [1])
    add_tag_from_tags!(labels, "neumann", [2])
    reffe = ReferenceFE(lagrangian, Float64, order)
    V0 = TestFESpace(model, reffe, dirichlet_tags="dirichlet")
    dv = get_fe_basis(V0)
    Ug = TrialFESpace(V0, û)
    Ω = Triangulation(model)
    dΩ = Measure(Ω, order * 2)
    Γ = BoundaryTriangulation(model, tags=["neumann"])
    dΓ = Measure(Γ, order * 2)

    a(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ
    l(v) = ∫(f * v)dΩ + ∫(h * v)dΓ
    uh_to_rh(u) = a(u, dv) - l(dv)

    uh_instantiator = FEFunctionInstantiator(Ug)
    residual_cal = ResidualCalculator(uh_to_rh)
    residual_assem = ResidualAssembler(V0)

    function J(u⃗)
      r⃗ = (residual_assem ∘ residual_cal ∘ uh_instantiator)(u⃗)
      0.5(r⃗ ⋅ r⃗)
    end

    u⃗ = ones(num_free_dofs(Ug))
    A = assemble_matrix(a, Ug, V0)
    b = assemble_vector(l, V0)
    ∂J_∂u⃗_hand = A' * (A * u⃗ - b)
    ∂J_∂u⃗_zyge = Zygote.gradient(J, u⃗)[1]

    ∂J_∂u⃗_hand, ∂J_∂u⃗_zyge
  end

  ∂J_∂u⃗_hand, ∂J_∂u⃗_zyge = compute_gradients()
  @test ∂J_∂u⃗_hand ≈ ∂J_∂u⃗_zyge
end
