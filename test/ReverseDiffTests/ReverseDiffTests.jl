using Mabla.ReverseDiff
using Gridap
using Test

import Gridap.CellData: make_inverse_table, _point_to_cell!, _point_to_cell_cache
import Gridap.CellData: KDTreeSearch
import Gridap.FESpaces: interpolate_everywhere!
import FillArrays: Fill
import Gridap.Arrays: autodiff_array_jacobian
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
function ∂J_∂u⃗_res_by_hand(u⃗)
  ph = interpolate_param_function(pf, p⃗, P)
  uh = FEFunction(Ug, u⃗)
  A = assemble_matrix(a(du, ph, dv), Ug, V0)
  r⃗ = assemble_vector(rh(uh, ph, dv), V0)
  A' * r⃗
end

# ### Gradient of `J` w.r.t. `u⃗` contributed by observation misfit
function get_dofs_weights_matrix(f, points)
  Ω = get_triangulation(uh)
  cache = _point_to_cell_cache(KDTreeSearch(), Ω)
  x_to_cell(x) = _point_to_cell!(cache, x)
  point_to_cell = map(x_to_cell, obs_points)
  cell_to_points, _ = make_inverse_table(point_to_cell, num_cells(Ω))
  cell_to_xs = lazy_map(Broadcasting(Reindex(points)), cell_to_points)
  cell_to_f = get_array(f)
  cell_to_weights = lazy_map(get_points_weights_in_cell, cell_to_f, cell_to_xs)
  assemble_dof_weights_matrix(cell_to_weights, cell_to_points, f.fe_space)
end

function get_points_weights_in_cell(cell_f, cell_xs)
  cell_weights = Array{Vector{Float64}}(undef, length(cell_xs))
  _, ck, cf = Gridap.Arrays.return_cache(cell_f, cell_xs)
  lxes = map((ci, fi) -> Gridap.Fields.evaluate!(ci, fi, cell_xs), cf, cell_f.fields)
  for j in eachindex(cell_xs)
    lxj = map(ls -> ls[j], lxes)
    fields = cell_f.op.fields
    pweights = Gridap.Fields.evaluate!(ck[1], fields, lxj...)
    cell_weights[j] = zeros(size(pweights))
    cell_weights[j] .= pweights
  end
  return cell_weights
end

function assemble_dof_weights_matrix(cell_to_weights, cell_to_points, Ug)
  cells_dof_ids = get_cell_dof_ids(Ug)
  idxdofs, idxdofspoints, dofentries = Int64[], Int64[], Float64[]
  idxdirs, idxdirspoints, direntries = Int64[], Int64[], Float64[]
  num_points = 0
  for icell in eachindex(cell_to_weights)
    cell_dof_ids = cells_dof_ids[icell]
    cell_weights = cell_to_weights[icell]
    cell_points = cell_to_points[icell]
    for icw in eachindex(cell_weights)
      num_points += 1
      point_weights = cell_weights[icw]
      ipoint = cell_points[icw]
      if isempty(point_weights)
        continue
      end

      for ipw in eachindex(point_weights)
        if cell_dof_ids[ipw] > 0
          append!(idxdofs, cell_dof_ids[ipw])
          append!(idxdofspoints, ipoint)
          append!(dofentries, point_weights[ipw])
        else
          append!(idxdirs, -cell_dof_ids[ipw])
          append!(idxdirspoints, ipoint)
          append!(direntries, point_weights[ipw])
        end
      end
    end
  end

  ndofs, ndirs = num_free_dofs(Ug), num_dirichlet_dofs(Ug)
  FW = sparse(idxdofspoints, idxdofs, dofentries, num_points, ndofs)
  DW = sparse(idxdirspoints, idxdirs, direntries, num_points, ndirs)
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
function ∂J_∂p⃗_by_hand(p⃗)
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
function J(u⃗, p⃗)
  uh = TrialFunctionArgs(Ug)(u⃗)
  ph = ParameterizedFunctionArgs(P, pf)(p⃗)
  rh = ResidualCalculatorArgs(uh_ph_to_rh)(uh, ph)
  r⃗ = ResidualAssemblyArgs(V0)(rh)
  res_err = (r⃗ ⋅ r⃗) * 0.5
  obs_err = ObservationOperatorArgs(obs_points, obs_values, Ug)(u⃗)
  res_err + obs_err
end

# ## Validation
ϵ = 1e-10

@testset "hand-computed observation misfit gradient should be correct" begin
  FW, DW = get_dofs_weights_matrix(uh, obs_points)
  @test uh(obs_points) ≈ FW * uh.free_values + DW * uh.dirichlet_values
end

@testset "it should compute correct gradient of cost function using reverse diff" begin
  ∂J_∂u⃗_hand = ∂J_∂u⃗_res_by_hand(u⃗) + ∂J_∂u⃗_obs_by_hand(u⃗)
  ∂J_∂p⃗_hand = ∂J_∂p⃗_by_hand(p⃗)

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
