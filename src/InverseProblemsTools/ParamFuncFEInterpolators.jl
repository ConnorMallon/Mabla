"""
An operator that given a set of parameter values
of a parameterized mathematical function defined on
the domain returns the free DoF values of the interpolated
FE function.

# Fields
- interpolation_space: The FE space on which to interpolate the parameterized function.
- ref_fe_name: Name of the reference finite element.
- p_to_free_values: Function that computes the free dof values given parameters p.
- node_coords: Node coordinates of the interpolation space.
- moments: Moment matrix stored in a sparse matrix (does not apply to Lagrangian elements).
- jac_cache: Preallocated jacobian matrix.
- jac_config: Configuration for computing jacobian matrix using ForwardDiff.
"""
struct ParamFuncFEInterpolator{R<:ReferenceFEName,T<:Real}
  interpolation_space::FESpace
  ref_fe_name::ReferenceFEName
  p_to_values::Function
  node_coords::Matrix{T}
  moments::SparseMatrixCSC{T,Int32}
  jac_cache::Matrix{T}
  jac_config::JacobianConfig
end

function ParamFuncFEInterpolator(fe_space::FESpace, ref_fe_name::Lagrangian, p_x_to_values, p0, jac_chunk_size=0)
  R, T = typeof(ref_fe_name), eltype(p0)
  node_coords, moments = _gather_lagrangian_node_coords(fe_space), spzeros(T, Int32, 0)
  p_to_values = _get_p_to_values(node_coords, p_x_to_values)
  jac_cache, jac_config = _jacobian_utils(p_to_values, jac_chunk_size, p0, size(node_coords, 2))
  ParamFuncFEInterpolator{R,T}(fe_space, ref_fe_name, p_to_values, node_coords, moments, jac_cache, jac_config)
end

function ParamFuncFEInterpolator(fe_space::FESpace, ref_fe_name::RaviartThomas, p_x_to_values, p0, jac_chunk_size=0)
  R, T = typeof(ref_fe_name), eltype(p0)
  node_coords, moments = _gather_non_lagrangian_node_coords_and_moments(fe_space)
  p_to_values = _get_p_to_values(node_coords, p_x_to_values)
  jac_cache, jac_config = _jacobian_utils(p_to_values, jac_chunk_size, p0, length(node_coords))
  ParamFuncFEInterpolator{R,T}(fe_space, ref_fe_name, p_to_values, node_coords, moments, jac_cache, jac_config)
end


"""
Interpolate the parametrized function, and return the free DoF values.

# Arguments
- p: A vector of parameters.
"""
function (interpolator::ParamFuncFEInterpolator{Lagrangian,T})(p::AbstractVector{T}) where {T<:Real}
  interpolator.p_to_values(p)
end

function (interpolator::ParamFuncFEInterpolator{RaviartThomas,T})(p::AbstractVector{T}) where {T<:Real}
  values = interpolator.p_to_values(p)
  interpolator.moments * values
end

function ChainRulesCore.rrule(interpolator::ParamFuncFEInterpolator{Lagrangian,T}, p::AbstractVector{T}) where {T<:Real}
  free_values = interpolator(p)

  function p_to_free_values_pullback(v̄als)
    _compute_jacobian!(interpolator, p)
    p̄ = interpolator.jac_cache' * v̄als
    _interpolator_tangent(), p̄
  end

  free_values, p_to_free_values_pullback
end

function ChainRulesCore.rrule(interpolator::ParamFuncFEInterpolator{RaviartThomas,T}, p::AbstractVector{T}) where {T<:Real}
  free_values = interpolator(p)

  function p_to_free_values_pullback(v̄als)
    _compute_jacobian!(interpolator, p)
    p̄ = interpolator.jac_cache' * interpolator.moments' * v̄als
    _interpolator_tangent(), p̄
  end

  free_values, p_to_free_values_pullback
end

function _gather_lagrangian_node_coords(fe_space)
  cell_coords = get_cell_points(get_fe_dof_basis(fe_space)).cell_phys_point
  cell_dof_ids = get_cell_dof_ids(fe_space)
  coord = first(first(cell_coords))
  node_coords = Matrix{eltype(coord)}(undef, (length(coord), num_free_dofs(fe_space)))
  cache_cell_dofids, cache_cell_coords = array_cache(cell_dof_ids), array_cache(cell_coords)
  for k = 1:length(cell_dof_ids)
    curr_dofids = getindex!(cache_cell_dofids, cell_dof_ids, k)
    curr_coords = getindex!(cache_cell_coords, cell_coords, k)
    for (i, id) in enumerate(curr_dofids)
      if id > 0
        node_coords[:, curr_dofids[i]] .= curr_coords[i].data
      end
    end
  end
  return node_coords
end

function _gather_non_lagrangian_node_coords_and_moments(fe_space)
  trian = get_triangulation(fe_space)
  cell_dofs = get_fe_dof_basis(fe_space).cell_dof
  cell_dof1 = first(cell_dofs)
  cell_coords = lazy_map(evaluate, get_cell_map(trian), Fill(cell_dof1.nodes, num_cells(trian)))
  cell_dof_ids = get_cell_dof_ids(fe_space)

  dof_id_cache = Gridap.Arrays.array_cache(cell_dof_ids)
  basis_cache = Gridap.Arrays.array_cache(cell_dofs)

  tQ, dQ = eltype(eltype(cell_dof1.nodes)), length(eltype(cell_dof1.nodes))
  node_coords = Matrix{tQ}(undef, (dQ, num_cells(trian) * length(cell_dof1.nodes)))
  tM = eltype(eltype(first(cell_dof1.face_moments)))
  idx_dof, idx_node, moment_entries = Int32[], Int32[], tM[]
  visited_dofs = Set{eltype(dof_id_cache)}()
  inode = 0
  for icell in eachindex(cell_dof_ids)
    dof_ids = getindex!(dof_id_cache, cell_dof_ids, icell)
    dof_basis = getindex!(basis_cache, cell_dofs, icell)
    cface_moments, cface_nodes = dof_basis.face_moments, dof_basis.face_nodes
    dof_moments, dof_nodes = _gather_cell_dof_moments_and_nodes(cface_moments, cface_nodes, length(dof_ids))
    cell_node_coords = cell_coords[icell]
    for idof in eachindex(dof_ids)
      dof_id = dof_ids[idof]
      if dof_id <= 0 || dof_id in visited_dofs
        continue
      end

      if idof == 1 || dof_nodes[idof] != dof_nodes[idof-1]
        for i in dof_nodes[idof]
          inode += 1
          node_coords[:, inode] .= cell_node_coords[i].data
        end
      end

      start = (inode - length(dof_nodes[idof])) * 2
      for i in eachindex(dof_moments[idof])
        push!(idx_dof, dof_id)
        push!(idx_node, Int32(i + start))
        push!(moment_entries, dof_moments[idof][i])
      end
      push!(visited_dofs, dof_id)
    end
  end
  moments = sparse(idx_dof, idx_node, moment_entries, num_free_dofs(fe_space), inode * 2)
  node_coords[:, 1:inode], moments
end

function _gather_cell_dof_moments_and_nodes(face_moments, face_nodes, ndof)
  tp = eltype(eltype(face_moments))
  T, D, idof = eltype(tp), length(tp), 1
  dof_moments = Vector{Matrix{T}}(undef, ndof)
  dof_nodes = Vector{UnitRange{Int32}}(undef, ndof)
  for ifm in eachindex(face_moments)
    face_moment = face_moments[ifm]
    if length(face_moment) == 0
      continue
    end
    ni, nj = size(face_moment)
    for id in 1:nj
      dof_moment = Matrix{T}(undef, (D, ni))
      for im in 1:ni
        dof_moment[:, im] .= face_moment[im, id].data
      end
      dof_moments[idof] = dof_moment
      dof_nodes[idof] = Int32(face_nodes[ifm].start):Int32(face_nodes[ifm].stop)
      idof += 1
    end
  end
  dof_moments, dof_nodes
end

function _get_p_to_values(node_coords, p_x_to_values)
  p_to_values(p) = begin
    if isa(p_x_to_values, Restructure)
      vec(p_x_to_values(p)(node_coords))
    else
      x_to_val(x) = p_x_to_values(p, x)
      vec(map(x_to_val, eachslice(node_coords, dims=2)))
    end
  end
  p_to_values
end

function _jacobian_utils(p_to_val, chunksize, p0, jacrow)
  if chunksize <= 0 || chunksize > length(p0)
    jac_config = JacobianConfig(p_to_val, p0)
  else
    jac_config = JacobianConfig(p_to_val, p0, Chunk{chunksize}())
  end
  jac_cache = Matrix{eltype(p0)}(undef, (jacrow, length(p0)))
  jac_cache, jac_config
end

function _compute_jacobian!(interpolator, p)
  jac, func = interpolator.jac_cache, interpolator.p_to_values
  ForwardDiff.jacobian!(jac, func, p, interpolator.jac_config)
  jac
end

function _interpolator_tangent()
  Tangent{ParamFuncFEInterpolator}(;
    interpolation_space=NoTangent(),
    ref_fe_name=NoTangent(),
    p_to_values=NoTangent(),
    node_coords=NoTangent(),
    moments=NoTangent(),
    jac_cache=NoTangent(),
    jac_config=NoTangent())
end
