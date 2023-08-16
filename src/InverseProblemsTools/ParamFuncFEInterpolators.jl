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
struct AdjointCache{T}
  p̄::Vector{T}
  p::Union{Zygote.Params,Vector{T}}
  ȳ::Array{T}
  ū::Vector{T}
  u::Vector{T}
  f
  d
end


abstract type ParamFuncFEInterpolator end

abstract type FEInterpolationType end
abstract type LagrangianFEInterpolation <: FEInterpolationType end
abstract type MomentBasedFEInterpolation <: FEInterpolationType end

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
- moments: Moment matrix stored in a sparse matrix (does not apply to Lagrangian elements).
- cache: Preallocated cache for computing the adjoint.
"""
struct SingleFieldParamFuncFEInterpolator{R<:FEInterpolationType,T<:Real} <: ParamFuncFEInterpolator
  interpolation_space::SingleFieldFESpace
  p_x_to_val::Union{Restructure,Function}
  node_coords::Matrix{T}
  moments::SparseMatrixCSC{T,Int32}
  cache::AdjointCache{T}
end

function ParamFuncFEInterpolator(fe_space::SingleFieldFESpace, p_x_to_val, p0)
  BT = eltype(get_data(get_fe_dof_basis(fe_space)))
  @assert BT <: LagrangianDofBasis || BT <: MomentBasedDofBasis """
  The interpolator only supports Lagrangian or moment based interpolation!"""

  if BT <: LagrangianDofBasis
    node_coords = _gather_node_coords(fe_space)
    R, T = LagrangianFEInterpolation, eltype(node_coords)
    moments = spzeros(T, Int32, 0, 0)
  else
    node_coords, moments = _gather_quad_node_coords_and_moments(fe_space)
    R, T = MomentBasedFEInterpolation, eltype(node_coords)
  end
  cache = _init_adjoint_cache(node_coords, p_x_to_val, p0, fe_space, BT)
  SingleFieldParamFuncFEInterpolator{R,T}(fe_space, p_x_to_val, node_coords, moments, cache)
end

"""
Interpolate the parametrized function, and return the free DoF values.

# Arguments
- p: A vector of parameters.
"""
function (interpolator::SingleFieldParamFuncFEInterpolator{LagrangianFEInterpolation,T1})(
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}

  y = _compute_y_vals(interpolator.cache, interpolator.p_x_to_val, p)
  _compute_zero_mean_dof_values(interpolator.interpolation_space, y)
end

function (interpolator::SingleFieldParamFuncFEInterpolator{MomentBasedFEInterpolation,T1})(
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}

  y = _compute_y_vals(interpolator.cache, interpolator.p_x_to_val, p)
  mul!(interpolator.cache.u, interpolator.moments, y)
end

function ChainRulesCore.rrule(
  interpolator::SingleFieldParamFuncFEInterpolator{LagrangianFEInterpolation,T1},
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}

  y, back = _compute_interpolator_pullback(interpolator, interpolator.p_x_to_val, p)
  _compute_zero_mean_pullback(interpolator.interpolation_space, y, back)
end

function ChainRulesCore.rrule(
  interpolator::SingleFieldParamFuncFEInterpolator{MomentBasedFEInterpolation,T1},
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}

  y, back = _compute_interpolator_pullback(interpolator, interpolator.p_x_to_val, p)

  function p_to_u_pullback(ū)
    back(mul!(vec(interpolator.cache.ȳ), interpolator.moments', ū))
  end

  mul!(interpolator.cache.u, interpolator.moments, y), p_to_u_pullback
end


"""
Interpolator for multi-field FE space.

# Fields
- interpolation_space: The multi-field FE space.
- interpolators: A vector of single-filed interpolators.
- cache: Preallocated vectors for forward and gradient computation.
"""
struct MultiFieldParamFuncFEInterpolator{MT<:MultiFieldStyle} <: ParamFuncFEInterpolator
  interpolation_space::FESpace
  interpolators::Vector{<:ParamFuncFEInterpolator}
  cache
end

function MultiFieldParamFuncFEInterpolator(
  fe_space::FESpace,
  interpolators::Vector{<:ParamFuncFEInterpolator})

  T = get_multi_field_style(fe_space)
  cache = init_multi_filed_interpolator_cache(fe_space, interpolators)
  MultiFieldParamFuncFEInterpolator{T}(fe_space, interpolators, cache)
end

function (mi::MultiFieldParamFuncFEInterpolator{ConsecutiveMultiFieldStyle})(
  p::AbstractVector{T}) where {T<:Real}
  uall, ustart_idx, ppartitions, pstart_idx, _ = mi.cache
  for (i, interpolator) in enumerate(mi.interpolators)
    update_subvector_from_vector!(ppartitions[i], p, pstart_idx, i)
    upart = interpolator(ppartitions[i])
    update_vector_from_subvector!(uall, upart, ustart_idx, i)
  end
  uall
end

function ChainRulesCore.rrule(
  mi::MultiFieldParamFuncFEInterpolator{ConsecutiveMultiFieldStyle},
  p::AbstractVector{T}) where {T<:Real}

  uall, ustart_idx, ppartitions, pstart_idx, ūpartitions, ūstart_idx, p̄all = mi.cache
  backs = []
  for (i, interpolator) in enumerate(mi.interpolators)
    update_subvector_from_vector!(ppartitions[i], p, pstart_idx, i)
    upart, back = ChainRulesCore.rrule(interpolator, ppartitions[i])
    push!(backs, back)
    update_vector_from_subvector!(uall, upart, ustart_idx, i)
  end

  function p_to_u_pullback(ū)
    for (i, back) in enumerate(backs)
      update_subvector_from_vector!(ūpartitions[i], ū, ūstart_idx, i)
      p̄part = back(ūpartitions[i])[2]
      p̄part !== nothing && update_vector_from_subvector!(p̄all, p̄part, pstart_idx, i)
    end
    _interpolator_tangent(false), p̄all
  end

  uall, p_to_u_pullback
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

function CompositeParamFuncFEInterpolator(interpolator::SingleFieldParamFuncFEInterpolator, Φ::Function)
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

  function p_to_v_pullback(ȳ)
    mul!(v̄, ci.DΦ, ȳ)
    ip̄ = back(v̄)[2]
    tangent = Tangent{CompositeParamFuncFEInterpolator}(;
      interpolator=NoTangent(), Φ=NoTangent(), DΦ=NoTangent(), cache=NoTangent())
    tangent, ip̄
  end

  v, p_to_v_pullback
end

function _gather_node_coords(fe_space)
  cell_coords = get_cell_points(get_fe_dof_basis(fe_space)).cell_phys_point
  cell_dof_ids = get_cell_dof_ids(fe_space)
  cache_cell_dofids, cache_cell_coords = array_cache(cell_dof_ids), array_cache(cell_coords)
  ccoords, cdof_ids = first(cell_coords), first(cell_dof_ids)
  dim = length(cdof_ids) ÷ length(ccoords)
  N, T = length(eltype(ccoords)), eltype(eltype(ccoords))
  node_coords = Matrix{T}(undef, (N, num_free_dofs(fe_space) ÷ dim))
  visited = Set{Int32}()

  for k = 1:length(cell_dof_ids)
    curr_dofids = getindex!(cache_cell_dofids, cell_dof_ids, k)
    curr_coords = getindex!(cache_cell_coords, cell_coords, k)
    for i in eachindex(curr_coords)
      dof_id = curr_dofids[i]
      if dof_id > 0 && !(dof_id in visited)
        idx = ceil(Int32, dof_id / dim)
        node_coords[:, idx] .= curr_coords[i].data
        push!(visited, dof_id)
      end
    end
  end
  return node_coords
end

function _gather_quad_node_coords_and_moments(fe_space)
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

      start = (inode - length(dof_nodes[idof])) * dM
      for i in eachindex(dof_moments[idof])
        push!(idx_dof, dof_id)
        push!(idx_node, Int32(i + start))
        push!(moment_entries, dof_moments[idof][i])
      end
      push!(visited_dofs, dof_id)
    end
  end
  moments = sparse(idx_dof, idx_node, moment_entries, num_free_dofs(fe_space), inode * dM)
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

function _compute_y_vals(cache::AdjointCache, p_x_to_val::Restructure, p)
  copyto!(cache.p, p)
  vec(cache.f())
end

function _compute_y_vals(cache::AdjointCache, p_x_to_val, p)
  vec(cache.f(p))
end

function _init_adjoint_cache(X, p_x_to_val, p0, fe_space, basis_type)
  T = eltype(X)
  u = basis_type <: MomentBasedDofBasis ? Vector{T}(undef, num_free_dofs(fe_space)) : T[]
  if isa(p_x_to_val, Restructure)
    nn = p_x_to_val(p0)
    p = Flux.params(nn)
    f() = nn(X)
    return AdjointCache{T}(similar(p0), p, f(), T[], u, f, nothing)
  end
  x = X[:, 1]
  y = p_x_to_val(p0, x)
  fmt(v) = length(y) == 1 ? identity(v) : reduce(hcat, v)
  p_to_y(p) = fmt(map(x -> p_x_to_val(p, x), eachslice(X, dims=2)))
  AdjointCache{T}(similar(p0), similar(p0), T[], T[], u, p_to_y, nothing)
end

function _compute_interpolator_pullback(
  interpolator::SingleFieldParamFuncFEInterpolator,
  p_x_to_val::Restructure,
  p)
  copyto!(interpolator.cache.p, p)
  y, back = Zygote.pullback(interpolator.cache.f, interpolator.cache.p)

  function p_to_y_pullback(ȳ)
    # For moment-based interpolation, vec(cache.ȳ) === ȳ
    # TO-DO: remove `copyto!`, store ȳ shape, and use reshape
    copyto!(interpolator.cache.ȳ, ȳ)
    copyto!(interpolator.cache.p̄, back(interpolator.cache.ȳ))
    _interpolator_tangent(), interpolator.cache.p̄
  end

  vec(y), p_to_y_pullback
end

function _compute_interpolator_pullback(
  interpolator::SingleFieldParamFuncFEInterpolator,
  p_x_to_val,
  p)
  y = interpolator(p)

  function p_to_y_pullback(ȳ)
    p_to_j̄(p) = ȳ ⋅ interpolator.cache.f(p)
    _interpolator_tangent(), ForwardDiff.gradient(p_to_j̄, p)
  end

  y, p_to_y_pullback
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

  function p_to_y0_pullback(ȳ0)
    # reference: Gridap.FESpaces._compute_new_fixedval
    vi, ndof, v = fe_space.vol_i, length(ȳ0), fe_space.vol
    c = sum(ȳ0) / v
    ȳ = -c .* view(vi, 1:ndof)
    ȳ .+= ȳ0
    back(ȳ)
  end

  y0, p_to_y0_pullback
end

function _compute_zero_mean_pullback(fe_space, y, back)
  y, back
end

function get_multi_field_style(fe_space::MultiFieldFESpace)
  typeof(fe_space.multi_field_style)
end

function init_multi_filed_interpolator_cache(fe_space::MultiFieldFESpace, interpolators)
  PT, nspaces = eltype(first(interpolators).node_coords), length(interpolators)
  ustart_idx, ūpartitions = Vector{Int32}(undef, nspaces), Vector{Vector{PT}}(undef, nspaces)
  pstart_idx, ppartitions = similar(ustart_idx), similar(ūpartitions)
  uidx, pidx = 1, 1
  for i in 1:nspaces
    ustart_idx[i], pstart_idx[i] = uidx, pidx
    nu = num_free_dofs(interpolators[i].interpolation_space)
    np = length(interpolators[i].cache.p̄)
    ūpartitions[i] = Vector{PT}(undef, nu)
    ppartitions[i] = Vector{PT}(undef, np)
    uidx += nu
    pidx += np
  end
  uall, p̄all = vcat(ūpartitions...), vcat(ppartitions...)
  ūstart_idx = ustart_idx
  (uall, ustart_idx, ppartitions, pstart_idx, ūpartitions, ūstart_idx, p̄all)
end

function update_vector_from_subvector!(vall::Vector{T}, vpart::Vector{T}, offset_indices, idx) where {T}
  copyto!(vall, offset_indices[idx], vpart, 1, length(vpart))
end

function update_subvector_from_vector!(vpart::Vector{T}, vall::Vector{T}, offset_indices, idx) where {T}
  copyto!(vpart, 1, vall, offset_indices[idx], length(vpart))
end

function _interpolator_tangent(single=true)
  if single
    Tangent{SingleFieldParamFuncFEInterpolator}(;
      interpolation_space=NoTangent(),
      p_x_to_val=NoTangent(),
      node_coords=NoTangent(),
      moments=NoTangent(),
      cache=NoTangent())
  else
    Tangent{MultiFieldParamFuncFEInterpolator}(;
      interpolation_space=NoTangent(),
      interpolators=NoTangent(),
      cache=NoTangent())
  end
end


function Base.copyto!(ps::Zygote.Params, x::AbstractVector)
  # @assert length(x) == sum(length, ps)
  i = 1
  for p in ps
    copyto!(p, 1, x, i, length(p))
    i += length(p)
  end
  ps
end

function Base.copyto!(x::AbstractVector, ps::Zygote.Params)
  # @assert length(x) == sum(length, ps)
  i = 1
  for p in ps
    copyto!(x, i, p, 1, length(p))
    i += length(p)
  end
  x
end

function Base.copyto!(gs::Zygote.Grads, x::AbstractVector)
  # @assert length(x) == sum(length, gs.params)
  i = 1
  for p in gs.params
    copyto!(gs[p], 1, x, i, length(p))
    i += length(p)
  end
  gs
end

function Base.copyto!(x::AbstractVector, gs::Zygote.Grads)
  # @assert length(x) == sum(length, gs.params)
  i = 1
  for p in gs.params
    copyto!(x, i, gs[p], 1, length(p))
    i += length(p)
  end
  x
end
