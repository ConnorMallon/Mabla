"""
An operator that given the DoF values of a FE function returns
a global vector resulting from evaluating the function at a set
of arbitrary observation points within the computational domain.

# Fields
- obs_points: A vector of observation points.
- fe_space: An FE space where points belong to.
- cell_to_points: The mapping from triangulation cells to the points within it.
- cell_w_points: The list of triangulation cells where there is at least one point within it.
- cell_to_weights: FE space shape functions evaluated at observation points, stored cell-wise.
- filtered_indices: The new indices for the points after filtering out invalid points.
- cache: Preallocated vectors for computing the observation values and the adjoints.
"""
struct FEObservationOperator{T}
  obs_points::AbstractVector{<:Gridap.Point}
  fe_space::FESpace
  cell_to_points::Gridap.Arrays.Table
  cells_w_points
  cell_to_weights::AbstractVector{Matrix{T}}
  filtered_indices::Vector{Int32}
  cache

  function FEObservationOperator(points::AbstractVector{<:Gridap.Point}, fe_space::FESpace)
    test_space = fe_space
    if isa(test_space, TrialFESpace)
      test_space = fe_space.space
    end

    Ω = get_triangulation(test_space)
    fidx, point_to_cell = Int32[], Int32[]
    cache = _point_to_cell_cache(KDTreeSearch(), Ω)
    for (i, point) in enumerate(points)
      try
        cid = _point_to_cell!(cache, point)
        push!(fidx, i)
        push!(point_to_cell, cid)
      catch _
        printstyled("WARNING: "; bold=true, color=:yellow)
        println("Point $point is not inside any active cell.")
      end
    end
    cell_to_points, _ = make_inverse_table(point_to_cell, num_cells(Ω))
    cells_w_points = findall(i -> (cell_to_points.ptrs[i+1] - cell_to_points.ptrs[i]) != 0,
      1:length(cell_to_points.ptrs)-1)
    cell_to_xs = lazy_map(Broadcasting(Reindex(points)), cell_to_points)
    cell_map = get_cell_map(Ω)
    inv_map = lazy_map(inverse_map, cell_map)
    cell_xs_at_ref_space = lazy_map(evaluate, inv_map, cell_to_xs)
    cell_basis = get_data(get_fe_basis(test_space))
    cell_to_weights = lazy_map(evaluate, cell_basis, cell_xs_at_ref_space)
    WT = eltype(eltype(cell_to_weights))
    cache = _init_obs_op_cache(WT, fe_space, length(fidx))
    new{WT}(points, fe_space, cell_to_points, cells_w_points, cell_to_weights, fidx, cache)
  end
end

function filter_observation_values(op::FEObservationOperator, obs_values::AbstractVector)
  @assert length(obs_values) == length(op.obs_points) """
  Number of observation points does NOT match number of observation values!
  """

  obs_values[op.filtered_indices]
end

"""
Given the free DoF values, evaluate the corresponding
FE function at the observation points.

# Arguments
- free_vals: A vector of free DoF values.
"""
function (operator::FEObservationOperator)(free_vals)
  obs_vals, uh, _ = operator.cache
  update_free_dof_values!(uh, free_vals)
  evaluate_obs_vals!(
    obs_vals,
    operator.cell_to_points,
    operator.cells_w_points,
    operator.cell_to_weights,
    get_cell_dof_values(uh))
  obs_vals
end

function ChainRulesCore.rrule(operator::FEObservationOperator, free_vals)
  obs_vals = operator(free_vals)

  function free_vals_to_obs_vals_pullback(adjoint_parent)
    free_v̄als = operator.cache[end-1]
    compute_adjoints!(
      operator.cell_to_weights,
      get_cell_dof_ids(operator.fe_space),
      operator.cell_to_points,
      operator.cells_w_points,
      adjoint_parent,
      free_v̄als)
    return _obs_op_tangent(), free_v̄als
  end

  return obs_vals, free_vals_to_obs_vals_pullback
end

"""
Given the free and Dirichlet DoF values, evaluate the
corresponding FE function at the observation points.

# Arguments
- free_vals: A vector of the DoF values.
- diri_vals: A vector of the Dirichlet values.
"""
function (operator::FEObservationOperator)(free_vals, diri_vals)
  obs_vals, uh, _ = operator.cache
  update_free_dof_values!(uh, free_vals)
  uh.dirichlet_values .= diri_vals
  evaluate_obs_vals!(
    obs_vals,
    operator.cell_to_points,
    operator.cells_w_points,
    operator.cell_to_weights,
    get_cell_dof_values(uh))
  obs_vals
end

function ChainRulesCore.rrule(op::FEObservationOperator, free_vals, diri_vals)
  obs_vals = op(free_vals, diri_vals)

  function free_and_diri_vals_to_obs_vals_pullback(adjoint_parent)
    free_v̄als, diri_v̄als = op.cache[end-1], op.cache[end]
    compute_adjoints!(
      op.cell_to_weights,
      get_cell_dof_ids(op.fe_space),
      op.cell_to_points,
      op.cells_w_points,
      adjoint_parent,
      free_v̄als,
      diri_v̄als)
    return _obs_op_tangent(), free_v̄als, diri_v̄als
  end

  return obs_vals, free_and_diri_vals_to_obs_vals_pullback
end

"""
Init the cache for the observation operator.

# Arguments
- WT: the type of the observation values.
- fe_space: the FE space.
- nobs: number of observations.

# returns
- obs_vals: a preallocated vector to store observation values.
- uh: an FE function defined on the FE space.
- free_v̄als: a preallocated vector to store the adjoint of the free dof values.
- diri_v̄als: a preallocated vector to store the adjoint of the Dirichlet dof values.
"""
function _init_obs_op_cache(WT, fe_space, nobs)
  obs_vals = zeros(WT, nobs)
  VT = eltype(get_vector_type(fe_space))
  free_v̄als = Vector{VT}(undef, num_free_dofs(fe_space))
  diri_v̄als = Vector{VT}(undef, num_dirichlet_dofs(fe_space))
  uh = FEFunction(fe_space, similar(free_v̄als), copy(get_dirichlet_dof_values(fe_space)))
  (obs_vals, uh, free_v̄als, diri_v̄als)
end

function evaluate_obs_vals!(
  obs_vals,
  cell_to_points::Gridap.Arrays.Table,
  cells_w_points,
  cell_to_weights,
  cell_to_dof_values)
  cell_evals = lazy_map(*, cell_to_weights, cell_to_dof_values)
  Gridap.FESpaces._free_and_dirichlet_values_fill!(
    obs_vals,
    nothing, # No Dirichlet values in the present scenario
    array_cache(cell_evals),
    array_cache(cell_to_points),
    cell_evals,
    cell_to_points,
    cells_w_points)
end

# NOTE: This function is almost equivalent to
# Gridap.FESpaces._free_and_dirichlet_values_fill!(...)
# I would have liked to use this function, however, I could
# not as here we need to accumulate, not to insert entries.
function _free_and_dirichlet_values_accum!(
  free_vals,
  cache_vals,
  cache_dofs,
  cell_vals,
  cell_dofs,
  cells,
  diri_vals=nothing)

  free_vals .= zero(eltype(free_vals))
  compute_diri_vals = diri_vals !== nothing
  if compute_diri_vals
    diri_vals .= zero(eltype(diri_vals))
  end

  for cell in cells
    vals = getindex!(cache_vals, cell_vals, cell)
    dofs = getindex!(cache_dofs, cell_dofs, cell)
    for (i, dof) in enumerate(dofs)
      val = vals[i]
      if dof > 0
        free_vals[dof] += val
      elseif compute_diri_vals && dof < 0
        diri_vals[-dof] += val
      elseif dof == 0
        Gridap.Helpers.@unreachable "dof ids either positive or negative, not zero"
      end
    end
  end

end

function compute_adjoints!(
  cell_to_weights,
  cell_to_dof_ids,
  cell_to_points,
  cells_w_points,
  adjoint_parent,
  free_v̄als,
  diri_v̄als=nothing)

  cell_vals = lazy_map(transpose, lazy_map(Broadcasting(Reindex(adjoint_parent)), cell_to_points))
  cell_vals_mul_weights = lazy_map(*, cell_vals, cell_to_weights)
  _free_and_dirichlet_values_accum!(
    free_v̄als,
    array_cache(cell_vals_mul_weights),
    array_cache(cell_to_dof_ids),
    cell_vals_mul_weights,
    cell_to_dof_ids,
    cells_w_points,
    diri_v̄als)
end

function _obs_op_tangent()
  Tangent{FEObservationOperator}(;
    obs_points=NoTangent(),
    fe_space=NoTangent(),
    cells_w_points=NoTangent(),
    cell_to_points=NoTangent(),
    cell_to_weights=NoTangent(),
    filtered_indices=NoTangent(),
    cache=NoTangent())
end

Base.:*(a::VectorValue, b::VectorValue) = Gridap.dot(a, b)
