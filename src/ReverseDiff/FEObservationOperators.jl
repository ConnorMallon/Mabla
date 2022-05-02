"""
Store ingredients for computing the observation error vector

# Fields
- obs_points: A vector of observation points.
- test_space: The test FE space.
- cell_to_points: The mapping from cell to the points within it.
- cell_w_points: The list of cells where there is at least one point within it.
- cell_to_weights: The mapping from cell to the dof value weights of the points within it.
"""
struct FEObservationOperator{A<:AbstractVector{<:Gridap.Point},
                             B<:FESpace,
                             C<:Gridap.Arrays.Table,
                             D,
                             E}
  obs_points::A
  test_space::B
  cell_to_points::C
  cells_w_points::D
  cell_to_weights::E

  function FEObservationOperator(points::A, test_space::B) where {A,B}
    @assert !isa(test_space, TrialFESpace) """\n
    It is not allowed to build an FEObservationOperator with a test space of type TrialFESpace!
    """

    Ω = get_triangulation(test_space)
    cell_basis = get_data(get_fe_basis(test_space))
    cache = _point_to_cell_cache(KDTreeSearch(), Ω)
    x_to_cell(x) = _point_to_cell!(cache, x)
    point_to_cell = map(x_to_cell, points)
    cell_to_points, _ = make_inverse_table(point_to_cell, num_cells(Ω))
    cells_w_points=findall( (I)->(cell_to_points.ptrs[I+1]-cell_to_points.ptrs[I])!=0,
                          1:length(cell_to_points.ptrs)-1 )
    cell_to_xs = lazy_map(Broadcasting(Reindex(points)), cell_to_points)
    cell_map = get_cell_map(Ω)
    inv_map = lazy_map(inverse_map, cell_map)
    cell_xs_at_ref_space = lazy_map(evaluate, inv_map, cell_to_xs)
    cell_to_weights = lazy_map(evaluate, cell_basis, cell_xs_at_ref_space)
    C=typeof(cell_to_points)
    D=typeof(cells_w_points)
    E=typeof(cell_to_weights)
    new{A,B,C,D,E}(points, test_space, cell_to_points, cells_w_points, cell_to_weights)
  end
end

"""
Given the free dof values, evaluate the analytic values at observation points.

# Arguments
- ufree: A vector of free dof values.
"""
function (operator::FEObservationOperator)(ufree)
  uh = FEFunction(operator.test_space, ufree)
  val_type = eltype(eltype(operator.cell_to_weights))
  analytic_vals = zeros(val_type, length(operator.obs_points))
  compute_analytic_values!(analytic_vals,
                           operator.cell_to_points,
                           operator.cells_w_points,
                           operator.cell_to_weights,
                           get_cell_dof_values(uh))
  analytic_vals
end

function ChainRulesCore.rrule(operator::FEObservationOperator, ufree)
  analytic_vals = operator(ufree)

  function ufree_to_analytic_vals_pullback(analytic_v̄als)
    cell_to_dof_ids = get_cell_dof_ids(operator.test_space)
    cell_to_weights = operator.cell_to_weights
    cell_to_points = operator.cell_to_points
    ūfree = Vector{eltype(ufree)}(undef, num_free_dofs(operator.test_space))
    compute_pullbacks!(cell_to_weights, cell_to_dof_ids, cell_to_points, analytic_v̄als, ūfree)
    operator_tangent = Tangent{FEObservationOperator}(;
      obs_points=NoTangent(), test_space=NoTangent(),
      cell_to_points=NoTangent(), cell_to_weights=NoTangent())
    return operator_tangent, ūfree
  end

  return analytic_vals, ufree_to_analytic_vals_pullback
end

"""
Given the free and Dirichlet dof values, evaluate the analytic values at observation points.

# Arguments
- ufree: A vector of the free dof values,
- udiri: A vector of the dof values on Dirichlet boundary.
"""
function (operator::FEObservationOperator)(ufree, udiri)
  uh = FEFunction(operator.test_space, ufree, udiri)
  val_type = eltype(eltype(operator.cell_to_weights))
  analytic_vals = zeros(val_type, length(operator.obs_points))
  compute_analytic_values!(analytic_vals,
                           operator.cell_to_points,
                           operator.cells_w_points,
                           operator.cell_to_weights,
                           get_cell_dof_values(uh))
  analytic_vals
end

function ChainRulesCore.rrule(operator::FEObservationOperator, ufree, udiri)
  analytic_vals = operator(ufree, udiri)

  function ufree_udiri_to_analytic_vals_pullback(analytic_v̄als)
    cell_to_dof_ids = get_cell_dof_ids(operator.test_space)
    cell_to_weights = operator.cell_to_weights
    cell_to_points = operator.cell_to_points
    ūfree = Vector{eltype(ufree)}(undef, num_free_dofs(operator.test_space))
    ūdiri = Vector{eltype(udiri)}(undef, num_dirichlet_dofs(operator.test_space))
    compute_pullbacks!(cell_to_weights, cell_to_dof_ids, cell_to_points, analytic_v̄als, ūfree, ūdiri)
    operator_tangent = Tangent{FEObservationOperator}(;
      obs_points=NoTangent(), test_space=NoTangent(),
      cell_to_points=NoTangent(), cell_to_weights=NoTangent())
    return operator_tangent, ūfree, ūdiri
  end

  return analytic_vals, ufree_udiri_to_analytic_vals_pullback
end

function compute_analytic_values!(analytic_vals,
                                  cell_to_points::Gridap.Arrays.Table,
                                  cells_w_points,
                                  cell_to_weights,
                                  cell_to_dof_values)
  cell_evals = lazy_map(*, cell_to_weights, cell_to_dof_values)
  Gridap.FESpaces._free_and_dirichlet_values_fill!(
      analytic_vals,
      nothing, # No Dirichlet values in the present scenario
      array_cache(cell_evals),
      array_cache(cell_to_points),
      cell_evals,
      cell_to_points,
      cells_w_points)
end

function compute_pullbacks!(cell_to_weights, cell_to_dof_ids, cell_to_points, analytic_v̄als, ūfree, ūdiri=nothing)
  compute_ūdiri = ūdiri !== nothing
  ūfree .= zero(eltype(ūfree))
  if compute_ūdiri
    ūdiri .= zero(eltype(ūdiri))
  end

  wcache, dcache = array_cache(cell_to_weights), array_cache(cell_to_dof_ids)
  for icell in eachindex(cell_to_weights)
    weights = getindex!(wcache, cell_to_weights, icell)
    dof_ids = getindex!(dcache, cell_to_dof_ids, icell)
    points = cell_to_points[icell]

    for idof in eachindex(dof_ids)
      dof_id = dof_ids[idof]
      if dof_id > 0
        ūfree[dof_id] += view(analytic_v̄als, points) ⋅ view(weights, :, idof)
      elseif compute_ūdiri
        ūdiri[-dof_id] += view(analytic_v̄als, points) ⋅ view(weights, :, idof)
      end
    end
  end
end
