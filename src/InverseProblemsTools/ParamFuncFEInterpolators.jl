@enum DiffMode forward_diff reverse_diff cellwise_diff

"""
An operator that given a set of parameter values
of a parameterized mathematical function defined on
the domain returns the free DoF values of the interpolated
FE function.

# Fields
- interpolation_space: The FE space on which to interpolate the parameterized function.
- func_of_p_and_x: The parametrized function with parameters and spatial variable as 1st and 2nd arguments, resp.
- grad_batch_size: Batch size for taking gradient, 0 or negative integers mean full batch.
- diff_mode: Differentiation mode, supports `reverse_diff`, `forward_diff` and `cellwise_diff`.
- dof_coords: Free nodes coordinates extracted out of interpolation space.
"""
struct ParamFuncFEInterpolator{A<:FESpace,B,C<:Signed,D<:DiffMode,E}
  interpolation_space::A
  func_of_p_and_x::B
  grad_batch_size::C
  diff_mode::D
  dof_coords::E
end

function ParamFuncFEInterpolator(fe_space::A, p_and_x_to_val::B) where {A,B}
  dof_coords = _gather_dof_coords(fe_space)
  C, D, E = Int, DiffMode, typeof(dof_coords)
  ParamFuncFEInterpolator{A,B,C,D,E}(fe_space, p_and_x_to_val, -1, forward_diff, dof_coords)
end

function ParamFuncFEInterpolator(fe_space::A, p_and_x_to_val::B, batch_size::C, diff_mode::DiffMode) where {A,B,C}
  dof_coords = _gather_dof_coords(fe_space)
  D, E = DiffMode, typeof(dof_coords)
  ParamFuncFEInterpolator{A,B,C,D,E}(fe_space, p_and_x_to_val, batch_size, diff_mode, dof_coords)
end

"""
Interpolate the parametrized function, and return the free DoF values.

# Arguments
- p: A vector of parameters.
"""
function (interpolator::ParamFuncFEInterpolator)(p)
  if isa(interpolator.func_of_p_and_x, Restructure)
    return vec(interpolator.func_of_p_and_x(p)(interpolator.dof_coords))
  end
  x_to_val(x) = interpolator.func_of_p_and_x(p, x)
  return map(x_to_val, eachslice(interpolator.dof_coords, dims=2))
end

function ChainRulesCore.rrule(interpolator::ParamFuncFEInterpolator, p)
  ph_free_vals = interpolator(p)

  function p_to_ph_free_vals_pullback(p̄h_free_vals)
    func_of_p_and_x, Ph = interpolator.func_of_p_and_x, interpolator.interpolation_space
    dof_coords, batchsize = interpolator.dof_coords, interpolator.grad_batch_size
    interpolator_tangent = Tangent{ParamFuncFEInterpolator}(;
      interpolation_space=NoTangent(), func_of_p_and_x=NoTangent(),
      grad_batch_size=NoTangent(), diff_mode=NoTangent(), dof_coords=NoTangent())
    if interpolator.diff_mode == cellwise_diff
      p̄ = _cellwise_pullback(p, interpolator, p̄h_free_vals, Ph)
      return interpolator_tangent, p̄
    end

    jac_func! = ForwardDiff.jacobian!
    if interpolator.diff_mode == reverse_diff
      jac_func! = ReverseDiff.jacobian!
    end
    if batchsize <= 0 || batchsize == size(p̄h_free_vals)[1]
      jac_mat = Matrix{eltype(p̄h_free_vals)}(undef, (size(p̄h_free_vals)[1], length(p)))
      jac_func!(jac_mat, interpolator, p)
      p̄ = jac_mat' * p̄h_free_vals
    else
      p̄ = zeros(eltype(p̄h_free_vals), (length(p), [size(p̄h_free_vals)...][2:end]...))
      _batch_pullback!(p̄, jac_func!, func_of_p_and_x, batchsize, p̄h_free_vals, p, dof_coords)
    end
    return interpolator_tangent, p̄
  end

  return ph_free_vals, p_to_ph_free_vals_pullback
end

function _cellwise_pullback(p, interpolator, p̄h_free_vals, Ph)
  weighted_p̄h_free_vals = _compute_weighted_p̄h_free_vals(p̄h_free_vals, Ph)
  p̄h_diri_vals = zero_dirichlet_values(Ph)
  p̄h = scatter_free_and_dirichlet_values(Ph, weighted_p̄h_free_vals, p̄h_diri_vals)
  trian = get_triangulation(Ph)
  cell_id, cell_p = collect(1:num_cells(trian)), Fill(p, num_cells(trian))

  function p_to_ph_free_vals(p)
    x_to_val(x) = begin
      if isa(interpolator.func_of_p_and_x, Restructure)
        interpolator.func_of_p_and_x(first(p))([x...])[1]
      else
        interpolator.func_of_p_and_x(first(p), x)
      end
    end
    _cell_vals(Ph, x_to_val)
  end

  cell_jacobian = autodiff_array_jacobian(p_to_ph_free_vals, cell_p, cell_id)
  sum(lazy_map(*, lazy_map(transpose, cell_jacobian), p̄h))
end

function _batch_pullback!(p̄, jac_func!, func_of_p_and_x, batchsize, p̄h_free_vals, p, x)
  jac_cache = Matrix{eltype(p̄h_free_vals)}(undef, (batchsize, length(p)))
  for idx_range in _divide_x_indices(batchsize, x)
    if size(jac_cache)[1] != length(idx_range)
      jac_cache = Matrix{eltype(p̄h_free_vals)}(undef, (length(idx_range), length(p)))
    end

    function p_to_val(p)
      if isa(func_of_p_and_x, Restructure)
        return func_of_p_and_x(p)(view(x, :, idx_range))
      end
      x_to_val(x) = func_of_p_and_x(p, x)
      return map(x_to_val, eachslice(view(x, :, idx_range), dims=2))
    end

    jac_func!(jac_cache, p_to_val, p)
    p̄ .+= jac_cache' * view(p̄h_free_vals, idx_range, :)
  end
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

function _divide_x_indices(batchsize, x)
  xlen = size(x)[2]
  div, rem = divrem(xlen, batchsize)
  nbatch = div + 1
  if rem == 0
    nbatch = div
  end
  idx_ranges = Vector{UnitRange{Int64}}(undef, nbatch)
  ibeg, iend = 0, 0
  for i in eachindex(idx_ranges)
    ibeg = iend + 1
    iend = ibeg + batchsize - 1
    if iend > xlen
      iend = xlen
    end
    idx_ranges[i] = ibeg:iend
  end
  return idx_ranges
end

function _gather_dof_coords(fe_space)
  cell_coords = get_cell_points(get_fe_dof_basis(fe_space)).cell_phys_point
  cell_dof_ids = get_cell_dof_ids(fe_space)
  coord = first(first(cell_coords))
  dof_coords = Matrix{eltype(coord)}(undef, (length(coord), num_free_dofs(fe_space)))
  cache_cell_dofids, cache_cell_coords = array_cache(cell_dof_ids), array_cache(cell_coords)
  for k = 1:length(cell_dof_ids)
    curr_dofids = getindex!(cache_cell_dofids, cell_dof_ids, k)
    curr_coords = getindex!(cache_cell_coords, cell_coords, k)
    for (i, id) in enumerate(curr_dofids)
      if id > 0
        dof_coords[:, curr_dofids[i]] .= collect(curr_coords[i].data)
      end
    end
  end
  return dof_coords
end
