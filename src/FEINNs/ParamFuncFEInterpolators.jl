abstract type ParamFuncFEInterpolator <: FEINNType end
abstract type SingleFieldParamFuncFEInterpolator <: ParamFuncFEInterpolator end

abstract type FEInterpolationType <: FEINNType end
abstract type LagrangianFEInterpolation <: FEInterpolationType end
abstract type MomentBasedFEInterpolation <: FEInterpolationType end


"""
A cache that stores ingredients for computing the adjoint.

# Fields
- p̄: the gradient of the loss w.r.t. the parameters `p`.
- p: the parameters, for neural networks, `p` is a `Zygote.Params` object.
- ȳ: the adjoint from previous chain, for a neural network, this is a `Matrix`.
- ū: the gradient of the loss w.r.t. the DoF values.
- u: the DoF values.
- f: the function to compute the DoF values.
- d: the indices for own and ghost DoFs.
"""
struct InterpolatorAdjointCache{T}
  p̄::Vector{T}
  p::Union{Zygote.Params,Vector{T}}
  ȳ::Array{T}
  ū::Vector{T}
  u::Vector{T}
  f
  d
end


"""
An operator that given a set of parameter values of a parameterized mathematical
function defined on the domain returns the free DoF values of the interpolated
FE function.

# Fields
- interpolation_space: The FE space on which to interpolate the parameterized function.
- p_x_to_val: The parametrized function is either a Flux Restructure or
              a Function with the first argument being the parameters and
              the second argument being the spatial variable.
- node_coords: Node coordinates of the interpolation space.
- node_coeffs: Quadrature weights (edge elements) or permutation (vector-valued nodal elements)
               matrix stored in a sparse matrix.
- cache: Preallocated cache for computing the adjoint.
"""
struct SequentialSingleFieldParamFuncFEInterpolator{
  R<:FEInterpolationType,
  T<:Real} <: SingleFieldParamFuncFEInterpolator

  interpolation_space::SingleFieldFESpace
  p_x_to_val::Union{Restructure,Function}
  node_coords::Matrix{T}
  node_coeffs::SparseMatrixCSC{<:Union{Int8,T},Int32}
  cache::InterpolatorAdjointCache{T}
end

function ParamFuncFEInterpolator(fe_space::SingleFieldFESpace, p_x_to_val, p0)
  R = _get_interpolation_type(fe_space)

  node_coords, node_coeffs =
    if R == LagrangianFEInterpolation
      _gather_node_coords_and_perm_matrix(fe_space)
    else
      _gather_quad_node_coords_and_coeffs(fe_space)
    end
  T = eltype(node_coords)
  cache = _init_interpolator_cache(fe_space, node_coords, node_coeffs, p_x_to_val, p0)
  SequentialSingleFieldParamFuncFEInterpolator{R,T}(fe_space, p_x_to_val, node_coords, node_coeffs, cache)
end

"""
Interpolate the parametrized function, and return the free DoF values.

# Arguments
- p: A vector of parameters.
"""
function (interpolator::SequentialSingleFieldParamFuncFEInterpolator{LagrangianFEInterpolation,T1})(
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}
  M = interpolator.node_coeffs
  y = _compute_y_vals(interpolator.cache, interpolator.p_x_to_val, p)
  length(M) != 0 && (y = mul!(interpolator.cache.u, M, y))
  _compute_zero_mean_dof_values(interpolator.interpolation_space, y)
end

function (interpolator::SequentialSingleFieldParamFuncFEInterpolator{MomentBasedFEInterpolation,T1})(
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}
  y = _compute_y_vals(interpolator.cache, interpolator.p_x_to_val, p)
  mul!(interpolator.cache.u, interpolator.node_coeffs, y)
end

function ChainRulesCore.rrule(
  interpolator::SequentialSingleFieldParamFuncFEInterpolator{LagrangianFEInterpolation,T1},
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}
  fe_space, M = interpolator.interpolation_space, interpolator.node_coeffs
  y, back = _compute_interpolator_pullback(interpolator, interpolator.p_x_to_val, p)
  length(M) == 0 && (return _compute_zero_mean_pullback(fe_space, y, back))

  function vector_valued_lagrangian_interpolator_pullback(ū)
    back(mul!(vec(interpolator.cache.ȳ), M', ū))
  end

  y = mul!(interpolator.cache.u, M, y)
  _compute_zero_mean_pullback(fe_space, y, vector_valued_lagrangian_interpolator_pullback)
end

function ChainRulesCore.rrule(
  interpolator::SequentialSingleFieldParamFuncFEInterpolator{MomentBasedFEInterpolation,T1},
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}
  y, back = _compute_interpolator_pullback(interpolator, interpolator.p_x_to_val, p)
  M = interpolator.node_coeffs

  function moment_based_interpolator_pullback(ū)
    back(mul!(vec(interpolator.cache.ȳ), M', ū))
  end

  mul!(interpolator.cache.u, M, y), moment_based_interpolator_pullback
end


"""
Interpolator for multi-field FE space.

# Fields
- interpolation_space: The multi-field FE space.
- interpolators: A vector of single-filed interpolators.
- cache: Preallocated vectors for forward and gradient computation.
"""
struct MultiFieldParamFuncFEInterpolator{MT<:MultiFieldStyle} <: ParamFuncFEInterpolator
  interpolation_space::Union{MultiFieldFESpace,DistributedMultiFieldFESpace}
  interpolators::Vector{<:SingleFieldParamFuncFEInterpolator}
  cache
end

function MultiFieldParamFuncFEInterpolator(
  fe_space::Union{MultiFieldFESpace,DistributedMultiFieldFESpace},
  interpolators::Vector{<:SingleFieldParamFuncFEInterpolator})

  T = _get_multi_field_style(fe_space)
  cache = _init_multi_filed_interpolator_cache(fe_space, interpolators)
  MultiFieldParamFuncFEInterpolator{T}(fe_space, interpolators, cache)
end

function (mi::MultiFieldParamFuncFEInterpolator{ConsecutiveMultiFieldStyle})(
  p::AbstractVector{T}) where {T<:Real}
  uall, ustart_idx, ppartitions, pstart_idx, _ = mi.cache
  for (i, interpolator) in enumerate(mi.interpolators)
    _update_subvector_from_vector!(ppartitions[i], p, pstart_idx, i)
    upart = interpolator(ppartitions[i])
    _update_vector_from_subvector!(uall, upart, ustart_idx, i)
  end
  uall
end

function ChainRulesCore.rrule(
  mi::MultiFieldParamFuncFEInterpolator{ConsecutiveMultiFieldStyle},
  p::AbstractVector{T}) where {T<:Real}
  uall, ustart_idx, ppartitions, pstart_idx, ūpartitions, ūstart_idx, p̄all = mi.cache
  backs = Vector{Function}(undef, length(mi.interpolators))
  for (i, interpolator) in enumerate(mi.interpolators)
    _update_subvector_from_vector!(ppartitions[i], p, pstart_idx, i)
    upart, back = ChainRulesCore.rrule(interpolator, ppartitions[i])
    backs[i] = back
    _update_vector_from_subvector!(uall, upart, ustart_idx, i)
  end

  function multi_field_interpolator_pullback(ū)
    for (i, back) in enumerate(backs)
      _update_subvector_from_vector!(ūpartitions[i], ū, ūstart_idx, i)
      p̄part = back(ūpartitions[i])[2]
      p̄part !== nothing && _update_vector_from_subvector!(p̄all, p̄part, pstart_idx, i)
    end
    NoTangent(), p̄all
  end

  uall, multi_field_interpolator_pullback
end

function (interpolator::MultiFieldParamFuncFEInterpolator{StridedMultiFieldStyle})(
  p::AbstractVector{T}) where {T<:Real}

  @notimplemented "Interpolation in StridedMultiFieldStyle FE spaces is not implemented."
end

function ChainRulesCore.rrule(
  interpolator::MultiFieldParamFuncFEInterpolator{StridedMultiFieldStyle},
  p::AbstractVector{T}) where {T<:Real}

  @notimplemented "Reverse rules for interpolation in StridedMultiFieldStyle FE spaces are not implemented."
end


"""
Interpolate the composite function (Φ ∘ f) onto a FE space,
where Φ is a function depends on space only, f is the parameterized function.

# Fields
- interpolator: A SingleFieldParamFuncFEInterpolator that stores the parameterized function, FE space, etc.
- Φ: A function only depends on space.
- DΦ: A diagonal matrix stores the evaluations of Φ at the nodes of FE space.
- cache: Preallocated vectors to compute the result and gradient.
"""
struct CompositeParamFuncFEInterpolator{T<:Real} <: ParamFuncFEInterpolator
  interpolator::SingleFieldParamFuncFEInterpolator
  Φ::Function
  DΦ::AbstractMatrix{T}
  cache
end

function CompositeParamFuncFEInterpolator(
  interpolator::SequentialSingleFieldParamFuncFEInterpolator,
  Φ::Function)
  T = eltype(interpolator.node_coords)
  DΦ = Diagonal(map(Φ, eachslice(interpolator.node_coords; dims=2)))
  v, v̄ = Vector{T}(undef, size(DΦ, 1)), Vector{T}(undef, size(DΦ, 1))
  CompositeParamFuncFEInterpolator{T}(interpolator, Φ, DΦ, (v, v̄))
end

function (ci::CompositeParamFuncFEInterpolator{T1})(
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}
  v = ci.cache[1]
  mul!(v, ci.DΦ, ci.interpolator(p))
  v
end

function ChainRulesCore.rrule(ci::CompositeParamFuncFEInterpolator{T1},
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}
  iy, back = ChainRulesCore.rrule(ci.interpolator, p)
  v, v̄ = ci.cache
  mul!(v, ci.DΦ, iy)

  function composite_interpolator_pullback(ȳ)
    mul!(v̄, ci.DΦ, ȳ)
    ip̄ = back(v̄)[2]
    NoTangent(), ip̄
  end

  v, composite_interpolator_pullback
end

struct DistributedSingleFieldParamFuncFEInterpolator{
  R<:FEInterpolationType,
  T<:Real} <: SingleFieldParamFuncFEInterpolator

  interpolation_space::DistributedFESpace
  p_x_to_val::Union{Restructure,Function}
  node_coords::AbstractVector{Tuple{Vararg{Matrix{T}}}}
  node_coeffs::AbstractVector{Tuple{Vararg{SparseMatrixCSC{<:Union{Int8,T},Int32}}}}
  cache
end

function ParamFuncFEInterpolator(fe_space::DistributedFESpace, p_x_to_val, p0)
  R = _get_interpolation_type(fe_space)
  if R == LagrangianFEInterpolation
    node_coords = _gather_distributed_node_coords(fe_space)
    node_coeffs = map(_ -> (), fe_space.spaces)
  else
    node_coords, node_coeffs = _gather_distributed_quad_node_coords_and_coeffs(fe_space)
  end
  T = eltype(eltype(eltype(node_coords)))
  cache = _init_distributed_interpolator_cache(fe_space, node_coords, p_x_to_val, p0, R)
  DistributedSingleFieldParamFuncFEInterpolator{R,T}(
    fe_space,
    p_x_to_val,
    node_coords,
    node_coeffs,
    cache)
end

function (interpolator::DistributedSingleFieldParamFuncFEInterpolator{LagrangianFEInterpolation,T1})(
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}
  p_x_to_val = interpolator.p_x_to_val
  adj_cache, dof_vals = interpolator.cache
  map(adj_cache, interpolator.node_coords) do cache, Xs
    _compute_distributed_lagrangian_y_vals!(cache, p_x_to_val, Xs, p)
  end
  dof_vals
end

function (interpolator::DistributedSingleFieldParamFuncFEInterpolator{MomentBasedFEInterpolation,T1})(
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}
  p_x_to_val = interpolator.p_x_to_val
  adj_cache, dof_vals = interpolator.cache
  map(adj_cache, interpolator.node_coords, interpolator.node_coeffs) do cache, Xs, Ms
    y = _compute_distributed_moment_based_y_vals(cache, p_x_to_val, Xs, p)
    map(cache.d, Ms) do d, M
      mul!(view(cache.u, d), M, y)
    end
  end
  dof_vals
end

function ChainRulesCore.rrule(
  interpolator::DistributedSingleFieldParamFuncFEInterpolator,
  p::AbstractVector{T}) where {T<:Real}
  return _compute_distributed_interpolator_pullback(interpolator, interpolator.p_x_to_val, p)
end

function _get_interpolation_type(fe_space)
  BT = _get_dof_basis_type(fe_space)
  @assert BT <: LagrangianDofBasis || BT <: MomentBasedDofBasis """
  The interpolator only supports Lagrangian or moment based interpolation!"""

  if BT <: LagrangianDofBasis
    return LagrangianFEInterpolation
  end
  MomentBasedFEInterpolation
end

function _get_dof_basis_type(fe_space::SingleFieldFESpace)
  eltype(get_data(get_fe_dof_basis(fe_space)))
end

function _get_dof_basis_type(fe_space::DistributedSingleFieldFESpace)
  _get_dof_basis_type(_get_current_element(fe_space.spaces))
end

function _gather_node_coords(fe_space::FT) where {FT<:SingleFieldFESpace}
  cell_coords = get_cell_points(get_fe_dof_basis(fe_space)).cell_phys_point
  cell_dof_ids = get_cell_dof_ids(fe_space)
  cache_cell_dofids, cache_cell_coords = array_cache(cell_dof_ids), array_cache(cell_coords)
  T = eltype(eltype(first(cell_coords)))

  node_coords, dof_ids, visited = Vector{T}[], Int32[], Set{Int32}()
  for k = 1:length(cell_dof_ids)
    curr_dofids = getindex!(cache_cell_dofids, cell_dof_ids, k)
    curr_coords = getindex!(cache_cell_coords, cell_coords, k)
    for i in eachindex(curr_coords)
      dof_id = curr_dofids[i]
      if dof_id > 0 && !(dof_id in visited)
        push!(dof_ids, dof_id)
        push!(visited, dof_id)
        push!(node_coords, [curr_coords[i].data...])
      end
    end
  end
  return stack(node_coords[sortperm(dof_ids)]; dims=2)
end

function _gather_node_coords_and_perm_matrix(fe_space::FT) where {FT<:SingleFieldFESpace}
  cell_coords = get_cell_points(get_fe_dof_basis(fe_space)).cell_phys_point
  cell_dof_ids = get_cell_dof_ids(fe_space)
  cache_cell_dofids, cache_cell_coords = array_cache(cell_dof_ids), array_cache(cell_coords)
  T = eltype(eltype(first(cell_coords)))
  ncoord = length(first(cell_coords))  # number of coordinates
  ncompt = length(first(cell_dof_ids)) ÷ ncoord  # number of components

  node_coords, icoord_to_dofids = Vector{T}[], Vector{Int32}[]
  visited = Set{Int32}()
  for k = 1:length(cell_dof_ids)
    curr_dofids = getindex!(cache_cell_dofids, cell_dof_ids, k)
    curr_coords = getindex!(cache_cell_coords, cell_coords, k)
    for i in 1:ncoord
      dof_ids = [curr_dofids[j*ncoord+i] for j in 0:ncompt-1]
      is_free = dof_ids .> 0
      if any(is_free) && !(dof_ids[findfirst(is_free)] in visited)
        push!(node_coords, [curr_coords[i].data...])
        push!(icoord_to_dofids, dof_ids)
        for dof_id in dof_ids
          dof_id > 0 && push!(visited, dof_id)
        end
      end
    end
  end
  dof_ids_perm = Int32.(sortperm(vec(stack(icoord_to_dofids; dims=2))))
  if ncompt == 1
    return stack(node_coords[dof_ids_perm]; dims=2), spzeros(Int8, Int32, 0, 0)
  end

  ndof = num_free_dofs(fe_space)
  Is, Js = Vector{Int32}(1:ndof), dof_ids_perm[(end-ndof+1):end]
  permmat = sparse(Is, Js, ones(Int8, ndof), ndof, length(dof_ids_perm))
  stack(node_coords; dims=2), permmat
end

function _gather_node_coords_and_perm_matrix(trial_space::TrialFESpace)
  test_space = trial_space.space
  return _gather_node_coords_and_perm_matrix(test_space)
end

function _gather_node_coords_and_perm_matrix(fe_space::FESpaceWithLinearConstraints)
  X = _gather_node_coords(fe_space.space)
  d = num_free_dofs(fe_space.space) ÷ size(X, 2)
  mX = zeros(eltype(X), (size(X, 1), fe_space.n_fmdofs ÷ d))
  visited = Set{Int32}()
  for (im, ia) in enumerate(fe_space.mDOF_to_DOF)
    m_idx = _DOF_to_dof(im, fe_space.n_fmdofs) ÷ d
    a_idx = _DOF_to_dof(ia, fe_space.n_fdofs) ÷ d
    (m_idx in visited || m_idx <= 0) && continue
    mX[:, m_idx] .= X[:, a_idx]
    push!(visited, m_idx)
  end
  mX, spzeros(Int8, Int32, 0, 0)
end

function _gather_distributed_node_coords(fe_space::DistributedFESpace)
  Xls = map(space -> _gather_node_coords_and_perm_matrix(space)[1], fe_space.spaces)
  o2l_idx, g2l_idx = own_to_local(fe_space.gids), ghost_to_local(fe_space.gids)
  ds = map((space, X) -> div(num_free_dofs(space), size(X, 2), RoundNearest), fe_space.spaces, Xls)
  node_coords = map(Xls, ds, o2l_idx, g2l_idx) do X, d, o2lid, g2lid
    oidx = _get_coords_indices(d, o2lid)
    gidx = _get_coords_indices(d, g2lid)
    (Matrix(view(X, :, oidx)), Matrix(view(X, :, gidx)))
  end
  node_coords
end

function _gather_quad_node_coords_and_coeffs(fe_space::SingleFieldFESpace)
  trian = get_triangulation(fe_space)
  cell_dofs = get_fe_dof_basis(fe_space).cell_dof
  cell_dof1 = first(cell_dofs)
  cell_coords = lazy_map(evaluate, get_cell_map(trian), Fill(cell_dof1.nodes, num_cells(trian)))
  cell_dof_ids = get_cell_dof_ids(fe_space)

  dof_id_cache = Gridap.Arrays.array_cache(cell_dof_ids)
  basis_cache = Gridap.Arrays.array_cache(cell_dofs)
  coord_type = eltype(first(cell_coords))
  tQ, dQ = eltype(coord_type), length(coord_type)
  node_coords = Matrix{tQ}(undef, (dQ, num_cells(trian) * length(cell_dof1.nodes)))
  tM, dM = eltype(eltype(first(cell_dof1.face_moments))), length(eltype(first(cell_dof1.face_moments)))
  idx_dof, idx_node, all_coeffs = Int32[], Int32[], tM[]
  visited_dofs = Set{eltype(dof_id_cache)}()
  dofid_to_nodeids = Vector{UnitRange{Int32}}(undef, num_free_dofs(fe_space))
  inode = 0
  for icell in eachindex(cell_dof_ids)
    dof_ids = getindex!(dof_id_cache, cell_dof_ids, icell)
    dof_basis = getindex!(basis_cache, cell_dofs, icell)
    cface_coeffs, cface_nodes = dof_basis.face_moments, dof_basis.face_nodes
    dof_nodes, dof_coeffs = _gather_cell_dof_nodes_and_coeffs(cface_coeffs, cface_nodes, length(dof_ids))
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

      start = (inode - length(dof_nodes[idof])) * dM
      for i in eachindex(dof_coeffs[idof])
        push!(idx_dof, dof_id)
        push!(idx_node, Int32(i + start))
        coeff = abs(dof_coeffs[idof][i]) <= eps(tM) ? zero(tM) : dof_coeffs[idof][i]
        push!(all_coeffs, coeff)
      end
      push!(visited_dofs, dof_id)
      dofid_to_nodeids[dof_id] = Int32(inode - length(dof_nodes[idof]) + 1):Int32(inode)
    end
  end
  node_coeffs = sparse(idx_dof, idx_node, all_coeffs, num_free_dofs(fe_space), inode * dM)
  node_coords[:, 1:inode], droptol!(node_coeffs, eps(tM)), dofid_to_nodeids
end

function _gather_quad_node_coords_and_coeffs(fe_space::TrialFESpace)
  _gather_quad_node_coords_and_coeffs(fe_space.space)
end

function _gather_quad_node_coords_and_coeffs(fe_space::FESpaceWithLinearConstraints)
  X, M, dofid_to_nodeids = _gather_quad_node_coords_and_coeffs(fe_space.space)
  xidx = zeros(Bool, size(X, 2))
  didx = zeros(Int32, num_free_dofs(fe_space))
  visited = Set{Int32}()
  for (im, ia) in enumerate(fe_space.mDOF_to_DOF)
    m_idx = _DOF_to_dof(im, fe_space.n_fmdofs)
    a_idx = _DOF_to_dof(ia, fe_space.n_fdofs)
    (m_idx in visited || m_idx <= 0) && continue
    didx[m_idx] = a_idx
    for i in dofid_to_nodeids[a_idx]
      xidx[i] = true
    end
    push!(visited, m_idx)
  end
  X[:, xidx], M[didx, vec(vcat(xidx', xidx'))]
end

function _gather_distributed_quad_node_coords_and_coeffs(fe_space::DistributedFESpace)
  XMs = map(_gather_quad_node_coords_and_coeffs, fe_space.spaces)
  o2l_idx, g2l_idx = own_to_local(fe_space.gids), ghost_to_local(fe_space.gids)
  node_coords = map(XM -> (XM[1],), XMs)
  node_coeffs = map(XMs, o2l_idx, g2l_idx) do XM, o2lid, g2lid
    MO = SparseMatrixCSC(view(XM[2], o2lid, :))
    MG = SparseMatrixCSC(view(XM[2], g2lid, :))
    (MO, MG)
  end
  (node_coords, node_coeffs)
end

function _init_interpolator_cache(fe_space, X, M, p_x_to_val, p0)
  T = eltype(X)
  u = length(M) > 0 ? Vector{T}(undef, num_free_dofs(fe_space)) : T[]
  if isa(p_x_to_val, Restructure)
    nn = p_x_to_val(p0)
    p = Flux.params(nn)
    f() = nn(X)
    return InterpolatorAdjointCache{T}(similar(p0), p, f(), T[], u, f, nothing)
  end
  x = X[:, 1]
  y = p_x_to_val(p0, x)
  fmt(v) = length(y) == 1 ? identity(v) : reduce(hcat, v)
  p_to_y(p) = fmt(map(x -> p_x_to_val(p, x), eachslice(X, dims=2)))
  InterpolatorAdjointCache{T}(similar(p0), similar(p0), T[], T[], u, p_to_y, nothing)
end

function _init_distributed_interpolator_cache(fe_space, Xs, p_x_to_val, p0, inpl_type)
  o2l_idx, g2l_idx = own_to_local(fe_space.gids), ghost_to_local(fe_space.gids)
  adj_cache = map(Xs, o2l_idx, g2l_idx) do X, o2lid, g2lid
    T = eltype(eltype(X))
    u, d = Vector{T}(undef, length(o2lid) + length(g2lid)), (o2lid, g2lid)
    ū = inpl_type <: MomentBasedFEInterpolation ? Vector{T}(undef, length(o2lid)) : T[]
    if isa(p_x_to_val, Restructure)
      nn = p_x_to_val(p0)
      p = Flux.params(nn)
      InterpolatorAdjointCache{T}(similar(p0), p, similar(nn(X[1])), ū, u, nn, d)
    else
      y1 = p_x_to_val(p0, X[1][:, 1])
      fmt(v) = length(y1) == 1 ? identity(v) : reduce(hcat, v)
      pX_to_y(p, X) = fmt(map(x -> p_x_to_val(p, x), eachslice(X, dims=2)))
      ȳ = Vector{T}(undef, length(o2lid))
      InterpolatorAdjointCache{T}(similar(p0), zeros(T, 0), ȳ, ū, u, pX_to_y, d)
    end
  end
  # modify `y` in adjoint cache will also modify dof_vals
  dof_vals = PVector(map(c -> c.u, adj_cache), partition(fe_space.gids))
  (adj_cache, dof_vals)
end

function _compute_y_vals(cache, p_x_to_val::Restructure, p)
  copyto!(cache.p, p)
  vec(cache.f())
end

function _compute_y_vals(cache, p_x_to_val, p)
  vec(cache.f(p))
end

function _compute_distributed_lagrangian_y_vals!(cache, p_x_to_val::Restructure, Xs, p)
  copy!(cache.p, p)
  map(cache.d, Xs) do d, X
    copyto!(view(cache.u, d), cache.f(X))
  end
end

function _compute_distributed_lagrangian_y_vals!(cache, p_x_to_val, Xs, p)
  map(cache.d, Xs) do d, X
    copyto!(view(cache.u, d), cache.f(p, X))
  end
end

function _compute_distributed_moment_based_y_vals(cache, p_x_to_val::Restructure, Xs, p)
  copy!(cache.p, p)
  vec(cache.f(Xs[1]))
end

function _compute_distributed_moment_based_y_vals(cache, p_x_to_val, Xs, p)
  cache.f(p, Xs[1])
end

function _compute_interpolator_pullback(
  interpolator::SequentialSingleFieldParamFuncFEInterpolator,
  p_x_to_val::Restructure,
  p)
  copyto!(interpolator.cache.p, p)
  y, back = Zygote.pullback(interpolator.cache.f, interpolator.cache.p)

  function network_interpolator_pullback(ȳ)
    # For moment-based interpolation, vec(cache.ȳ) === ȳ
    # TO-DO: remove `copyto!`, store ȳ shape, and use reshape
    copyto!(interpolator.cache.ȳ, ȳ)
    copyto!(interpolator.cache.p̄, back(interpolator.cache.ȳ))
    NoTangent(), interpolator.cache.p̄
  end

  vec(y), network_interpolator_pullback
end

function _compute_interpolator_pullback(
  interpolator::SequentialSingleFieldParamFuncFEInterpolator,
  p_x_to_val,
  p)
  y = interpolator(p)

  function param_func_interpolator_pullback(ȳ)
    p_to_j̄(p) = ȳ ⋅ interpolator.cache.f(p)
    NoTangent(), ForwardDiff.gradient(p_to_j̄, p)
  end

  y, param_func_interpolator_pullback
end

function _compute_distributed_interpolator_pullback(
  interpolator::DistributedSingleFieldParamFuncFEInterpolator{LagrangianFEInterpolation,T},
  p_x_to_val::Restructure,
  p) where {T}
  adj_cache, dof_vals = interpolator.cache

  backs = map(adj_cache, interpolator.node_coords) do cache, Xs
    copy!(cache.p, p)
    u1, back = Zygote.pullback(() -> cache.f(Xs[1]), cache.p)
    copyto!(view(cache.u, cache.d[1]), u1)
    copyto!(view(cache.u, cache.d[2]), cache.f(Xs[2]))
    back
  end

  function network_lagrangian_interpolator_pullback(ȳs)
    p̄s = map(backs, own_values(ȳs), adj_cache) do back, ȳ, cache
      copyto!(cache.ȳ, ȳ)
      copy!(cache.p̄, back(cache.ȳ))
    end
    NoTangent(), _reduce_distributed_interpolator_adjoints(p̄s)
  end

  dof_vals, network_lagrangian_interpolator_pullback
end

function _compute_distributed_interpolator_pullback(
  interpolator::DistributedSingleFieldParamFuncFEInterpolator{MomentBasedFEInterpolation,T},
  p_x_to_val::Restructure,
  p) where {T}
  adj_cache, dof_vals = interpolator.cache
  node_coords, node_coeffs = interpolator.node_coords, interpolator.node_coeffs

  backs = map(adj_cache, node_coords, node_coeffs) do cache, Xs, Ms
    copy!(cache.p, p)
    y, back = Zygote.pullback(() -> cache.f(Xs[1]), cache.p)
    map(cache.d, Ms) do d, M
      # mul!(view(cache.u, d), M, vec(y))   !!! very slow !!!
      copy!(view(cache.u, d), M * vec(y))
    end
    back
  end

  function network_moment_based_interpolator_pullback(ūs)
    p̄s = map(backs, own_values(ūs), adj_cache, node_coeffs) do back, ū, cache, Ms
      copy!(cache.ū, ū)
      mul!(vec(cache.ȳ), Ms[1]', cache.ū) # !!! not slow !!!
      copy!(cache.p̄, back(cache.ȳ))
    end
    NoTangent(), _reduce_distributed_interpolator_adjoints(p̄s)
  end

  return dof_vals, network_moment_based_interpolator_pullback
end

function _compute_distributed_interpolator_pullback(
  interpolator::DistributedSingleFieldParamFuncFEInterpolator{LagrangianFEInterpolation,T},
  p_x_to_val,
  p) where {T}
  node_coords, adj_cache = interpolator.node_coords, interpolator.cache[1]
  function param_func_lagrangian_interpolator_pullback(ȳs)
    p̄s = map(node_coords, own_values(ȳs), adj_cache) do Xs, ȳ, cache
      copyto!(cache.ȳ, ȳ)
      p_to_j̄(p) = cache.ȳ ⋅ cache.f(p, Xs[1])
      ForwardDiff.gradient(p_to_j̄, p)
    end
    NoTangent(), _reduce_distributed_interpolator_adjoints(p̄s)
  end
  interpolator(p), param_func_lagrangian_interpolator_pullback
end

function _compute_distributed_interpolator_pullback(
  interpolator::DistributedSingleFieldParamFuncFEInterpolator{MomentBasedFEInterpolation,T},
  p_x_to_val,
  p) where {T}
  node_coords, node_coeffs = interpolator.node_coords, interpolator.node_coeffs
  adj_cache = interpolator.cache[1]

  function param_func_moment_based_interpolator_pullback(ūs)
    p̄s = map(own_values(ūs), adj_cache, node_coords, node_coeffs) do ū, cache, Xs, Ms
      copy!(cache.ū, ū)
      mul!(cache.ȳ, Ms[1]', cache.ū)
      p_to_j̄(p) = cache.ȳ ⋅ cache.f(p, Xs[1])
      ForwardDiff.gradient(p_to_j̄, p)
    end
    NoTangent(), _reduce_distributed_interpolator_adjoints(p̄s)
  end

  return interpolator(p), param_func_moment_based_pullback
end

function _compute_zero_mean_dof_values(fe_space::ZeroMeanFESpace, y)
  # reference: Gridap.FESpaces._compute_new_fixedval
  vi, ndof, v = fe_space.vol_i, length(y), fe_space.vol
  c = y ⋅ view(vi, 1:ndof)
  c = (c + first(get_dirichlet_dof_values(fe_space)) * vi[ndof+1]) / v
  y .- c
end

function _compute_zero_mean_dof_values(fe_space, y)
  y
end

function _compute_zero_mean_pullback(fe_space::ZeroMeanFESpace, y, back)
  y0 = _compute_zero_mean_dof_values(fe_space, y)

  function zero_mean_interpolator_pullback(ȳ0)
    # reference: Gridap.FESpaces._compute_new_fixedval
    vi, ndof, v = fe_space.vol_i, length(ȳ0), fe_space.vol
    c = sum(ȳ0) / v
    ȳ = -c .* view(vi, 1:ndof)
    ȳ .+= ȳ0
    back(ȳ)
  end

  y0, zero_mean_interpolator_pullback
end

function _compute_zero_mean_pullback(fe_space, y, back)
  y, back
end

function _get_multi_field_style(fe_space::MultiFieldFESpace)
  typeof(fe_space.multi_field_style)
end

function _get_multi_field_style(fe_space::DistributedMultiFieldFESpace)
  typeof(_get_current_element(fe_space.part_fe_space).multi_field_style)
end

function _init_multi_filed_interpolator_cache(fe_space::MultiFieldFESpace, interpolators)
  PT, nspaces = eltype(first(interpolators).node_coords), length(interpolators)
  ustart_idx, ūpartitions = [Int32(1)], Vector{Vector{PT}}(undef, nspaces)
  pstart_idx, ppartitions = [Int32(1)], similar(ūpartitions)
  for i in 1:nspaces
    nu, np = num_free_dofs(fe_space.spaces[i]), length(interpolators[i].cache.p̄)
    ūpartitions[i] = Vector{PT}(undef, nu)
    ppartitions[i] = Vector{PT}(undef, np)
    if i < nspaces
      push!(ustart_idx, ustart_idx[end] + nu)
      push!(pstart_idx, pstart_idx[end] + np)
    end
  end
  uall, p̄all = vcat(ūpartitions...), vcat(ppartitions...)
  ūstart_idx = ustart_idx
  (uall, ustart_idx, ppartitions, pstart_idx, ūpartitions, ūstart_idx, p̄all)
end

function _init_multi_filed_interpolator_cache(fe_space::DistributedMultiFieldFESpace, interpolators)
  PT = eltype(get_vector_type(fe_space))
  nspaces = length(fe_space.field_fe_space)
  pstart_idx = [Int32(1)]
  ppartitions = Vector{Vector{PT}}(undef, nspaces)
  ūstart_idx = map(_ -> [Int32(1)], fe_space.part_fe_space)
  ustart_idx = map(_ -> [Int32(1)], fe_space.part_fe_space)
  ūpartitions = Vector{PVector{Vector{PT}}}(undef, nspaces)
  for (i, space) in enumerate(fe_space.field_fe_space)
    np = length(_get_current_element(interpolators[i].cache[1]).p̄)
    i < nspaces && push!(pstart_idx, pstart_idx[end] + np)
    ppartitions[i] = Vector{PT}(undef, np)

    upar_vec = map(partition(space.gids), ūstart_idx, ustart_idx) do gids, ūidx, uidx
      nown, nlocal = length(own_to_local(gids)), length(gids)
      if i < nspaces
        push!(ūidx, ūidx[end] + nown)
        push!(uidx, uidx[end] + nlocal)
      end
      Vector{PT}(undef, nlocal)
    end
    ūpartitions[i] = PVector(upar_vec, partition(space.gids))
  end
  uallvec = map(ps -> Vector{PT}(undef, num_free_dofs(ps)), fe_space.part_fe_space)
  uall = PVector(uallvec, partition(fe_space.gids))
  p̄all = vcat(ppartitions...)
  (uall, ustart_idx, ppartitions, pstart_idx, ūpartitions, ūstart_idx, p̄all)
end

function _update_vector_from_subvector!(
  vall::Vector{T},
  vpart::Vector{T},
  offset_indices,
  idx) where {T}
  copyto!(vall, offset_indices[idx], vpart, 1, length(vpart))
end

function _update_vector_from_subvector!(
  vall::PVector{Vector{T}},
  vpart::PVector{Vector{T}},
  offset_indices,
  idx) where {T}
  map(partition(vall), partition(vpart), offset_indices) do va, vp, vidx
    copyto!(va, vidx[idx], vp, 1, length(vp))
  end
end

function _update_subvector_from_vector!(
  vpart::Vector{T},
  vall::Vector{T},
  offset_indices,
  idx; transform=nothing) where {T}
  copyto!(vpart, 1, vall, offset_indices[idx], length(vpart))
end

function _update_subvector_from_vector!(
  vpart::PVector{Vector{T}},
  vall::PVector{Vector{T}},
  offset_indices,
  idx; transform=own_values) where {T}
  map(transform(vpart), transform(vall), offset_indices) do vp, va, vidx
    copyto!(vp, 1, va, vidx[idx], length(vp))
  end
end

function _gather_cell_dof_nodes_and_coeffs(face_coeffs, face_nodes, ndof)
  tp = eltype(eltype(face_coeffs))
  T, D, idof = eltype(tp), length(tp), 1
  dof_nodes = Vector{UnitRange{Int32}}(undef, ndof)
  dof_coeffs = Vector{Matrix{T}}(undef, ndof)
  for ifm in eachindex(face_coeffs)
    face_moment = face_coeffs[ifm]
    if length(face_moment) == 0
      continue
    end
    ni, nj = size(face_moment)
    for id in 1:nj
      dof_moment = Matrix{T}(undef, (D, ni))
      for im in 1:ni
        dof_moment[:, im] .= face_moment[im, id].data
      end
      dof_coeffs[idof] = dof_moment
      dof_nodes[idof] = Int32(face_nodes[ifm].start):Int32(face_nodes[ifm].stop)
      idof += 1
    end
  end
  dof_nodes, dof_coeffs
end

function _get_coords_indices(d, local_idx)
  idx = Int32[]
  for id in local_idx
    q = div(id, d, RoundUp)
    if length(idx) == 0 || idx[end] != q
      push!(idx, q)
    end
  end
  idx
end

function _reduce_distributed_interpolator_adjoints(p̄s::MPIArray)
  # reduce/reduction is not working: ArgumentError: Type must be isbitstype
  p̄ = i_am_main(p̄s) ? similar(p̄s.item_ref[]) : nothing
  MPI.Reduce!(p̄s.item_ref[], p̄, +, 0, MPI.COMM_WORLD)
  p̄
end

function _reduce_distributed_interpolator_adjoints(p̄s::DebugArray)
  reduce(+, p̄s)
end

function _get_current_element(v::MPIArray)
  v.item_ref[]
end

function _get_current_element(v::DebugArray)
  v.items[1]
end
