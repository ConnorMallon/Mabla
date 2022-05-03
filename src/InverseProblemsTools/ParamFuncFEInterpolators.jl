"""
An operator that given a set of parameter values
of a parameterized mathematical function defined on
the domain returns the free DoF values of the interpolated
FE function.

# Fields
- interpolation_space: The FE space on which to interpolate the parameterized function.
- func_of_p_and_x: The parametrized function with parameters and spatial variable as 1st and 2nd arguments, resp.
"""
struct ParamFuncFEInterpolator{A<:FESpace,B}
  interpolation_space::A
  func_of_p_and_x::B
end

"""
Interpolate the parametrized function, and return the free DoF values.

# Arguments
- p: A vector of parameters.
"""
function (interpolator::ParamFuncFEInterpolator)(p)
  func_of_x(x) = interpolator.func_of_p_and_x(p, x)
  Ph = interpolator.interpolation_space
  free_values = Vector{eltype(p)}(undef, num_free_dofs(Ph))
  diri_values = Vector{eltype(p)}(undef, num_dirichlet_dofs(Ph))
  interpolate_everywhere!(func_of_x, free_values, diri_values, Ph)
  return free_values
end

function ChainRulesCore.rrule(interpolator::ParamFuncFEInterpolator, p)
  ph_free_vals = interpolator(p)

  function p_to_ph_free_vals_pullback(p̄h_free_vals)
    Ph = interpolator.interpolation_space
    weighted_p̄h_free_vals = _compute_weighted_p̄h_free_vals(p̄h_free_vals, Ph)
    p̄h_diri_vals = zero_dirichlet_values(Ph)
    p̄h = scatter_free_and_dirichlet_values(Ph, weighted_p̄h_free_vals, p̄h_diri_vals)
    cell_jacobian = _compute_cellwise_jacobian(p, interpolator.func_of_p_and_x, Ph)
    p̄ = sum(lazy_map(*, lazy_map(transpose, cell_jacobian), p̄h))
    interpolator_tangent = Tangent{ParamFuncFEInterpolator}(;
      interpolation_space=NoTangent(), func_of_p_and_x=NoTangent())
    return interpolator_tangent, p̄
  end

  return ph_free_vals, p_to_ph_free_vals_pullback
end

function _compute_cellwise_jacobian(p, func_of_p_and_x, Ph)
  p_to_ph_free_vals(p) = _cell_vals(Ph, x -> func_of_p_and_x(first(p), x))
  trian = get_triangulation(Ph)
  cell_id, cell_p = collect(1:num_cells(trian)), Fill(p, num_cells(trian))
  cell_jacobian = autodiff_array_jacobian(p_to_ph_free_vals, cell_p, cell_id)
  cell_jacobian
end

function _compute_weighted_p̄h_free_vals(p̄h_free_vals, Ph)
  cell_dof_ids = get_cell_dof_ids(Ph)
  term, trian = DomainContribution(), get_triangulation(Ph)
  cell_dof_id_count = lazy_map(Fill, Fill(1.0, num_cells(trian)), lazy_map(length, cell_dof_ids))
  add_contribution!(term, trian, cell_dof_id_count)
  p̄h_free_vals_weighted = Vector{eltype(p̄h_free_vals)}(undef, length(p̄h_free_vals))
  p̄h_free_vals_weighted .= p̄h_free_vals ./ assemble_vector(term, Ph)
  p̄h_free_vals_weighted
end
