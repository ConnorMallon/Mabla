#= Why do we need this chain rule?

In the case of weak residual based loss function for CellNNField
(ofcourse this can be the case for FEFunction, when optimization
based solution is to be obtained, in weak residual way), the loss
function loss looks like

# let tb be the test basis, which is dv in the context of FE basis
# the analogue of dv in the context of NNs is different and more general

weakres_uh_tb = weakres(uh,tb)
weakres_vec = assemble_vector(weakres_uh_tb,V_tb)
loss = weakres_vec ⋅ weakres_vec # or sum(abs2, weakres_vec)

function weakres(uh)
  weakres(uh,tb) # DomainContribution
end

jac = Gridap.jacobian(weakres,uh)
jac_matrix = assemble_matrix(jac,U,V_tb)

the problem is that, in order to differentiate through the loss
# we would need to use 2*jac_matrix'*weakres_vec
# this would work perfectly well but is inefficient as the global
# jac_matrix is being assembled

# so we do not want to assemble the global jacobian matrix
# we wish to directly work with weakres_uh_tb, weakres_vec and jac

# for that we need we need to disassemble the assembled weakres_vec
# and this can done lazy sense

=#

# this is aimed at the spaces where Dirichlet values are enforced weakly
# the scattering is done lazily
function scatter_free_values(f::SingleFieldPiecewiseNNSpace,free_values)
  Gridap.Helpers.@check f.ndirichlet == 0
  Gridap.FESpaces.scatter_free_and_dirichlet_values(f,free_values,zeros(eltype(free_values), f.ndirichlet))
end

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
"""
struct FEObservationOperator{A<:AbstractVector{<:Gridap.Point},
                             B<:FESpace,
                             C<:Gridap.Arrays.Table,
                             D,
                             E}
  obs_points::A
  fe_space::B
  cell_to_points::C
  cells_w_points::D
  cell_to_weights::E

  function FEObservationOperator(points::A, fe_space::B) where {A,B}
    test_space = fe_space
    if isa(test_space, TrialFESpace)
      test_space = fe_space.space
    end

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
    new{A,B,C,D,E}(points, fe_space, cell_to_points, cells_w_points, cell_to_weights)
  end
end

"""
Given the free DoF values, evaluate the corresponding
FE function at the observation points.
# Arguments
- ufree: A vector of free DoF values.
"""
function (operator::FEObservationOperator)(ufree)
  uh = FEFunction(operator.fe_space, ufree)
  val_type = eltype(eltype(operator.cell_to_weights))
  fe_function_at_points = zeros(val_type, length(operator.obs_points))
  evaluate_fe_function_at_points!(fe_function_at_points,
                                  operator.cell_to_points,
                                  operator.cells_w_points,
                                  operator.cell_to_weights,
                                  get_cell_dof_values(uh))
  fe_function_at_points
end

function ChainRulesCore.rrule(operator::FEObservationOperator, ufree)
  fe_function_at_points = operator(ufree)
  function ufree_to_fe_function_at_points_pullback(adjoint_parent)
    cell_to_dof_ids = get_cell_dof_ids(operator.fe_space)
    cell_to_weights = operator.cell_to_weights
    cell_to_points = operator.cell_to_points
    ūfree = Vector{eltype(ufree)}(undef, num_free_dofs(operator.fe_space))
    compute_adjoints!(cell_to_weights,
                       cell_to_dof_ids,
                       cell_to_points,
                       operator.cells_w_points,
                       adjoint_parent,
                       ūfree)
    operator_tangent = Tangent{FEObservationOperator}(;
      obs_points=NoTangent(), fe_space=NoTangent(),
      cell_to_points=NoTangent(), cell_to_weights=NoTangent())
    return operator_tangent, ūfree
  end
  return fe_function_at_points, ufree_to_fe_function_at_points_pullback
end

"""
Given the free and Dirichlet DoF values, evaluate the
corresponding FE function at the observation points.
# Arguments
- ufree: A vector of the free DoF values,
- udiri: A vector of the DoF values on Dirichlet boundary.
"""
function (operator::FEObservationOperator)(ufree, udiri)
  uh = FEFunction(operator.fe_space, ufree, udiri)
  val_type = eltype(eltype(operator.cell_to_weights))
  fe_function_at_points = zeros(val_type, length(operator.obs_points))
  evaluate_fe_function_at_points!(fe_function_at_points,
                                  operator.cell_to_points,
                                  operator.cells_w_points,
                                  operator.cell_to_weights,
                                  get_cell_dof_values(uh))
  fe_function_at_points
end

function ChainRulesCore.rrule(operator::FEObservationOperator, ufree, udiri)
  fe_function_at_points = operator(ufree, udiri)
  function ufree_udiri_to_fe_function_at_points_pull_back(adjoint_parent)
    cell_to_dof_ids = get_cell_dof_ids(operator.fe_space)
    cell_to_weights = operator.cell_to_weights
    cell_to_points  = operator.cell_to_points
    ūfree = Vector{eltype(ufree)}(undef, num_free_dofs(operator.fe_space))
    ūdiri = Vector{eltype(udiri)}(undef, num_dirichlet_dofs(operator.fe_space))
    compute_adjoints!(cell_to_weights,
                      cell_to_dof_ids,
                      cell_to_points,
                      operator.cells_w_points,
                      adjoint_parent,
                      ūfree,
                      ūdiri)
    operator_tangent = Tangent{FEObservationOperator}(;
      obs_points=NoTangent(), fe_space=NoTangent(),
      cell_to_points=NoTangent(), cell_to_weights=NoTangent())
    return operator_tangent, ūfree, ūdiri
  end

  return fe_function_at_points, ufree_udiri_to_fe_function_at_points_pull_back
end

function evaluate_fe_function_at_points!(fe_function_at_points,
                                         cell_to_points::Gridap.Arrays.Table,
                                         cells_w_points,
                                         cell_to_weights,
                                         cell_to_dof_values)
  cell_evals = lazy_map(*, cell_to_weights, cell_to_dof_values)
  Gridap.FESpaces._free_and_dirichlet_values_fill!(
      fe_function_at_points,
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
function  _free_and_dirichlet_values_accum!(
  free_vals,
  cache_vals,
  cache_dofs,
  cell_vals,
  cell_dofs,
  cells,
  dirichlet_vals=nothing)

  free_vals .= zero(eltype(free_vals))
  compute_dirichlet_vals = dirichlet_vals !== nothing
  if compute_dirichlet_vals
    dirichlet_vals .= zero(eltype(dirichlet_vals))
  end

  for cell in cells
    vals = getindex!(cache_vals,cell_vals,cell)
    dofs = getindex!(cache_dofs,cell_dofs,cell)
    for (i,dof) in enumerate(dofs)
      val = vals[i]
      if dof > 0
        free_vals[dof] += val
      elseif compute_dirichlet_vals && dof < 0
        dirichlet_vals[-dof] += val
      elseif dof == 0
        Gridap.Helpers.@unreachable "dof ids either positive or negative, not zero"
      end
    end
  end

end

function compute_adjoints!(cell_to_weights,
                            cell_to_dof_ids,
                            cell_to_points,
                            cells_w_points,
                            adjoint_parent,
                            ūfree,
                            ūdiri=nothing)

  cell_vals=lazy_map(transpose,lazy_map(Broadcasting(Reindex(adjoint_parent)),cell_to_points))
  cell_vals_mul_weights=lazy_map(*,cell_vals, cell_to_weights)
  _free_and_dirichlet_values_accum!(
      ūfree,
      array_cache(cell_vals_mul_weights),
      array_cache(cell_to_dof_ids),
      cell_vals_mul_weights,
      cell_to_dof_ids,
      cells_w_points,
      ūdiri)
end

Base.:*(a::VectorValue, b::VectorValue) = Gridap.dot(a, b)
