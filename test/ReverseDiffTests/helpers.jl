using Gridap
using Gridap.FESpaces
using Gridap.CellData
using Gridap.Arrays
using GridapGmsh
using Test

import Zygote
import Gridap.FESpaces: _compute_cell_ids, _cell_vals
import Gridap.CellData: _point_to_cell!, _point_to_cell_cache
import Gridap.Fields: inverse_map
import Gridap.Geometry: get_cell_map
import SparseArrays: sparse


# Parameterized function interpolation
function interpolate_param_function(pf, params, Ph)
  free_vals = Vector{eltype(params)}(undef, num_free_dofs(Ph))
  fixed_vals = Vector{eltype(params)}(undef, num_dirichlet_dofs(Ph))
  cell_vals = _cell_vals(Ph, x -> pf(params, x))
  gather_free_and_dirichlet_values!(free_vals, fixed_vals, Ph, cell_vals)
  return free_vals
end

# Degree of freedoms weights matrices computation
function get_dofs_weights_matrix(uh, points)
  Ω = get_triangulation(uh)
  Ug = get_fe_space(uh)
  cell_basis = get_data(get_fe_basis(Ug.space))
  cache = _point_to_cell_cache(KDTreeSearch(), Ω)
  x_to_cell(x) = _point_to_cell!(cache, x)
  point_to_cell = map(x_to_cell, points)
  cell_to_points, _ = make_inverse_table(point_to_cell, num_cells(Ω))
  cell_to_xs = lazy_map(Broadcasting(Reindex(points)), cell_to_points)
  cell_map = get_cell_map(Ω)
  inv_map = lazy_map(inverse_map, cell_map)
  cell_xs_at_ref_space = lazy_map(evaluate, inv_map, cell_to_xs)
  cell_to_weights = lazy_map(evaluate, cell_basis, cell_xs_at_ref_space)
  assemble_dof_weights_matrix(length(points), cell_to_weights, cell_to_points, Ug)
end

# Degree of freedoms weights matrices assembly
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

# FE model construction
function init_model(order=2, file=joinpath(@__DIR__, "square.msh"))
  reffe = ReferenceFE(lagrangian, Float64, order)
  model = GmshDiscreteModel(file)
  V0 = TestFESpace(model, reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
  Ω = Triangulation(model)
  dΩ = Measure(Ω, 2 * order)
  Γ = BoundaryTriangulation(Ω, tags=["neumann_surface"])
  dΓ = Measure(Γ, 2 * order)
  n_Γ = get_normal_vector(Γ)
  dv = get_fe_basis(V0)
  return model, V0, Ω, dΩ, Γ, dΓ, n_Γ, dv
end

# Gradients validation
function validate_gradients_for_parametrized_function(uh_ph_to_rh, p_x_func, Ug, V0, Ph, uh, p⃗)
  ph = FEFunction(Ph, interpolate_param_function(p_x_func, p⃗, Ph))
  r⃗ = assemble_vector(uh_ph_to_rh(uh, ph), V0)

  uh_instantiator = FEFunctionInstantiator(Ug)
  ph_instantiator = FEFunctionInstantiator(Ph)
  param_interpolator = ParamFunctionInterpolator(Ph, p_x_func)
  residual_cal = ResidualCalculator(uh_ph_to_rh)
  residual_assem = ResidualAssembler(V0)

  function J(u, p)
    uh = uh_instantiator(u)
    ph = (ph_instantiator ∘ param_interpolator)(p)
    rh = residual_cal(uh, ph)
    r⃗ = residual_assem(rh)
    0.5 * (r⃗ ⋅ r⃗)
  end

  function ∇J_manual(p⃗, r⃗, uh)
    ph = FEFunction(Ph, interpolate_param_function(p_x_func, p⃗, Ph))
    ujac = assemble_matrix(jacobian(u -> uh_ph_to_rh(u, ph), uh), V0, V0)
    ∂J_∂u = ujac' * r⃗

    ∂ph_∂p_raw = gradient(p -> VectorValue(interpolate_param_function(p_x_func, p, Ph)), VectorValue(p⃗))
    ∂ph_∂p = zeros(size(∂ph_∂p_raw))
    for i in eachindex(∂ph_∂p_raw)
      ∂ph_∂p[i] = ∂ph_∂p_raw[i]
    end
    pjac = assemble_matrix(jacobian(p -> uh_ph_to_rh(uh, p), ph), Ph, V0)
    ∂J_∂p = ∂ph_∂p * pjac' * r⃗
    return ∂J_∂u, ∂J_∂p
  end

  results = Zygote.withgradient(J, uh.free_values, p⃗)
  @test results.val ≈ 0.5(r⃗ ⋅ r⃗)
  ∂J_∂u_manu, ∂J_∂p_manu = ∇J_manual(p⃗, r⃗, uh)
  ∂J_∂u_auto, ∂J_∂p_auto = results.grad
  @test ∂J_∂u_manu ≈ ∂J_∂u_auto
  @test ∂J_∂p_manu ≈ ∂J_∂p_auto
end
