"""
A cache that stores ingredients for computing the adjoint.

# Fields
- p̄: the gradient of the loss `j` with respect to the parameters `p`.
- p: the parameters `p`, for neural networks, `p` is a `Zygote.Params` object.
- f: call `f()` to evaluate the forward computation.
- ȳ: the adjoint from previous chain, for neural network, this is a `Matrix`.
- D: the transformation matrix that converts local DoFs to own DoFs.
"""
struct AdjointCache{T}
  p̄::Vector{T}
  p::Union{Zygote.Params,Vector{T}}
  f::Function
  ȳ::Matrix{T}
  D::AbstractMatrix{Bool}
end


abstract type ParamFuncFEInterpolator end

"""
An operator that given a set of parameter values of a parameterized mathematical
function defined on the domain returns the free DoF values of the interpolated
FE function.

# Fields
- interpolation_space: The FE space on which to interpolate the parameterized function.
- ref_fe_name: Name of the reference finite element.
- p_x_to_val: The parametrized function is either a Flux Restructure or
              a Function with the first argument being the parameters and
              the second argument being the spatial variable.
- node_coords: Node coordinates of the interpolation space.
- moments: Moment matrix stored in a sparse matrix (does not apply to Lagrangian elements).
- adjoint_cache: Preallocated cache for computing the adjoint.
"""
struct SingleFieldParamFuncFEInterpolator{R<:ReferenceFEName,T<:Real} <: ParamFuncFEInterpolator
  interpolation_space::FESpace
  ref_fe_name::R
  p_x_to_val::Union{Restructure,Function}
  node_coords::Matrix{T}
  moments::SparseMatrixCSC{T,Int32}
  adjoint_cache::Union{AdjointCache{T},Nothing}
end

function SingleFieldParamFuncFEInterpolator(
  fe_space::FESpace,
  ref_fe_name::Lagrangian,
  p_x_to_val,
  p0)

  node_coords = _gather_node_coords(fe_space)
  R, T = typeof(ref_fe_name), eltype(node_coords)
  moments = spzeros(T, Int32, 0, 0)
  cache = _init_adjoint_cache(node_coords, p_x_to_val, p0)
  SingleFieldParamFuncFEInterpolator{R,T}(fe_space, ref_fe_name, p_x_to_val, node_coords, moments, cache)
end

function SingleFieldParamFuncFEInterpolator(
  fe_space::FESpace,
  ref_fe_name::Union{RaviartThomas,Nedelec},
  p_x_to_val,
  p0)

  node_coords, moments = _gather_quad_node_coords_and_moments(fe_space)
  R, T = typeof(ref_fe_name), eltype(node_coords)
  cache = _init_adjoint_cache(node_coords, p_x_to_val, p0)
  SingleFieldParamFuncFEInterpolator{R,T}(fe_space, ref_fe_name, p_x_to_val, node_coords, moments, cache)
end


"""
Interpolate the parametrized function, and return the free DoF values.

# Arguments
- p: A vector of parameters.
"""
function (interpolator::SingleFieldParamFuncFEInterpolator{R,T1})(
  p::AbstractVector{T2}) where {R<:Lagrangian,T1<:Real,T2<:Real}

  _whole_mode_eval(interpolator, p)
end

function (interpolator::SingleFieldParamFuncFEInterpolator{R,T1})(
  p::AbstractVector{T2}) where {R<:Union{RaviartThomas,Nedelec},T1<:Real,T2<:Real}

  y = _whole_mode_eval(interpolator, p)
  interpolator.moments * y
end

function ChainRulesCore.rrule(interpolator::SingleFieldParamFuncFEInterpolator{R,T1},
  p::AbstractVector{T2}) where {R<:Lagrangian,T1<:Real,T2<:Real}

  if isa(interpolator.p_x_to_val, Restructure)
    return _compute_neural_network_pullback(interpolator, p)
  end
  _compute_function_pullback(interpolator, p)
end

function ChainRulesCore.rrule(interpolator::SingleFieldParamFuncFEInterpolator{R,T1},
  p::AbstractVector{T2}) where {R<:Union{RaviartThomas,Nedelec},T1<:Real,T2<:Real}

  if isa(interpolator.p_x_to_val, Restructure)
    y, back = _compute_neural_network_pullback(interpolator, p)
  else
    y, back = _compute_function_pullback(interpolator, p)
  end
  p_to_u_pullback(ū) = back(vec(ū' * interpolator.moments))
  interpolator.moments * y, p_to_u_pullback
end


"""
Interpolator for multi-field FE space.

# Fields
- interpolation_space: The multi-field FE space.
- interpolators: A vector of single-filed interpolators.
- dofidx_ranges: A vector of indices range for DoF values.
- paramidx_ranges: A vector of indices range for parameters of the parameterized functions.
"""
struct MultiFieldParamFuncFEInterpolator{MT<:MultiFieldStyle,PT<:Real} <: ParamFuncFEInterpolator
  interpolation_space::MultiFieldFESpace
  interpolators::Vector{<:SingleFieldParamFuncFEInterpolator}
  dofidx_ranges::Vector{UnitRange{Int32}}
  dofs_cache::Vector{Vector{PT}}
  paramidx_ranges::Vector{UnitRange{Int32}}
  params_cache::Vector{Vector{PT}}
end

function MultiFieldParamFuncFEInterpolator(fe_space::MultiFieldFESpace,
  interpolators::Vector{<:ParamFuncFEInterpolator})
  @assert fe_space.spaces == map(x -> x.interpolation_space, interpolators) """\n
  The FE spaces and the order of them in the argument `fe_space` must
  be the same as in the argument `interpolators`!"
  """

  PT, nspaces = eltype(first(interpolators).node_coords), length(fe_space.spaces)
  dofidx_ranges = Vector{UnitRange{Int32}}(undef, nspaces)
  dofs_cache = Vector{Vector{PT}}(undef, nspaces)
  paramidx_ranges = Vector{UnitRange{Int32}}(undef, nspaces)
  params_cache = Vector{Vector{PT}}(undef, nspaces)

  dofidx, paramidx = 1, 1
  for i in eachindex(dofidx_ranges)
    ndof = num_free_dofs(fe_space.spaces[i])
    dofidx_ranges[i] = Int32(dofidx):Int32(dofidx + ndof - 1)
    dofidx += ndof
    dofs_cache[i] = Vector{PT}(undef, ndof)

    nparam = length(interpolators[i].adjoint_cache.p̄)
    paramidx_ranges[i] = Int32(paramidx):Int32(paramidx + nparam - 1)
    paramidx += nparam
    params_cache[i] = Vector{PT}(undef, nparam)
  end
  MT = typeof(fe_space.multi_field_style)
  MultiFieldParamFuncFEInterpolator{MT,PT}(fe_space, interpolators,
    dofidx_ranges, dofs_cache, paramidx_ranges, params_cache)
end

function (interpolator::MultiFieldParamFuncFEInterpolator{ConsecutiveMultiFieldStyle,PT})(
  p::AbstractVector{T}) where {PT<:Real,T<:Real}

  dofidx_ranges, paramidx_ranges = interpolator.dofidx_ranges, interpolator.paramidx_ranges
  interpolators, params_cache = interpolator.interpolators, interpolator.params_cache
  v = Vector{T}(undef, num_free_dofs(interpolator.interpolation_space))
  for i in eachindex(interpolators)
    params_cache[i] .= p[paramidx_ranges[i]]
    v[dofidx_ranges[i]] .= interpolators[i](params_cache[i])
  end
  v
end

function (interpolator::MultiFieldParamFuncFEInterpolator{StridedMultiFieldStyle,PT})(
  p::AbstractVector{T}) where {PT<:Real,T<:Real}

  @notimplemented "Interpolation in StridedMultiFieldStyle FE spaces is not implemented."
end

function ChainRulesCore.rrule(interpolator::MultiFieldParamFuncFEInterpolator,
  p::AbstractVector{T}) where {T<:Real}
  free_values = interpolator(p)

  function p_to_free_values_pullback(v̄als)
    interpolators = interpolator.interpolators
    dofidx_ranges, paramidx_ranges = interpolator.dofidx_ranges, interpolator.paramidx_ranges
    dofs_cache, params_cache = interpolator.dofs_cache, interpolator.params_cache
    p̄ = Vector{T}(undef, length(p))
    for i in eachindex(interpolators)
      dofs_cache[i] .= v̄als[dofidx_ranges[i]]
      params_cache[i] .= p[paramidx_ranges[i]]
      _, back = ChainRulesCore.rrule(interpolators[i], params_cache[i])
      p̄[paramidx_ranges[i]] .= back(dofs_cache[i])[2]
    end
    _interpolator_tangent(false), p̄
  end

  free_values, p_to_free_values_pullback
end


"""
Interpolate the composite function (Φ ∘ f) onto a FE space,
where Φ is a function depends on space only, f is the parameterized function.

# Fields
- interpolator: A SingleFieldParamFuncFEInterpolator that stores the parameterized function, FE space, etc.
- Φ: A function only depends on space.
- DΦ: A diagonal matrix stores the evaluations of Φ at the nodes of FE space.
- v: A cache vector stores the output.
- v̄: A cache vector stores the adjoint.
"""
struct CompositeParamFuncFEInterpolator{T<:Real} <: ParamFuncFEInterpolator
  interpolator::SingleFieldParamFuncFEInterpolator
  Φ::Function
  DΦ::AbstractMatrix{T}
  v::AbstractVector{T}
  v̄::AbstractVector{T}
end

function CompositeParamFuncFEInterpolator(interpolator::SingleFieldParamFuncFEInterpolator, Φ::Function)
  T = eltype(interpolator.node_coords)
  DΦ = Diagonal(map(Φ, eachslice(interpolator.node_coords; dims=2)))
  v, v̄ = Vector{T}(undef, size(DΦ, 1)), Vector{T}(undef, size(DΦ, 1))
  CompositeParamFuncFEInterpolator{T}(interpolator, Φ, DΦ, v, v̄)
end

function (ci::CompositeParamFuncFEInterpolator{T1})(
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}

  mul!(ci.v, ci.DΦ, ci.interpolator(p))
  ci.v
end

function ChainRulesCore.rrule(ci::CompositeParamFuncFEInterpolator{T1},
  p::AbstractVector{T2}) where {T1<:Real,T2<:Real}

  iy, back = ChainRulesCore.rrule(ci.interpolator, p)
  mul!(ci.v, ci.DΦ, iy)

  function p_to_v_pullback(ȳ)
    mul!(ci.v̄, ci.DΦ, ȳ)
    ip̄ = back(ci.v̄)[2]
    tangent = Tangent{CompositeParamFuncFEInterpolator}(;
      interpolator=NoTangent(),
      Φ=NoTangent(), DΦ=NoTangent(),
      v=NoTangent(), v̄=NoTangent())
    tangent, ip̄
  end

  ci.v, p_to_v_pullback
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

function _whole_mode_eval(interpolator, p)
  p_x_to_val = interpolator.p_x_to_val
  if isa(p_x_to_val, Restructure)
    copy!(interpolator.adjoint_cache.p, p)
    y = interpolator.adjoint_cache.f()
  else
    X = interpolator.node_coords
    x_to_val(x) = interpolator.p_x_to_val(p, x)
    y = interpolator.adjoint_cache.f(map(x_to_val, eachslice(X, dims=2)))
  end
  vec(y)
end

function _init_adjoint_cache(X, p_x_to_val, p0)
  T = eltype(p0)
  if isa(p_x_to_val, Restructure)
    nn = p_x_to_val(p0)
    p = Flux.params(nn)
    f() = nn(X)
    return AdjointCache{T}(similar(p0), p, f, f(), zeros(Bool, (0, 0)))
  end
  x = X[:, 1]
  y = p_x_to_val(p0, x)
  change(v) = length(y) == 1 ? adjoint(v) : reduce(hcat, v)
  AdjointCache{T}(similar(p0), T[], change, zeros(T, (0, 0)), zeros(Bool, (0, 0)))
end

function _compute_neural_network_pullback(interpolator, p)
  copy!(interpolator.adjoint_cache.p, p)
  y, back = Zygote.pullback(interpolator.adjoint_cache.f, interpolator.adjoint_cache.p)

  function p_to_y_pullback(ȳ)
    copyto!(interpolator.adjoint_cache.ȳ, ȳ)
    copy!(interpolator.adjoint_cache.p̄, back(interpolator.adjoint_cache.ȳ))
    _interpolator_tangent(), interpolator.adjoint_cache.p̄
  end

  vec(y), p_to_y_pullback
end

function _compute_function_pullback(interpolator, p)
  cache, X = interpolator.adjoint_cache, interpolator.node_coords

  function p_to_y_pullback(ȳ)
    function p_to_j(p)
      x_to_val(x) = interpolator.p_x_to_val(p, x)
      y = cache.f(map(x_to_val, eachslice(X, dims=2)))
      y ⋅ ȳ
    end

    _interpolator_tangent(), ForwardDiff.gradient(p_to_j, p)
  end
  interpolator(p), p_to_y_pullback
end

function _interpolator_tangent(single=true)
  if single
    Tangent{SingleFieldParamFuncFEInterpolator}(;
      interpolation_space=NoTangent(),
      ref_fe_name=NoTangent(),
      p_x_to_val=NoTangent(),
      node_coords=NoTangent(),
      moments=NoTangent(),
      adjoint_cache=NoTangent())
  else
    Tangent{MultiFieldParamFuncFEInterpolator}(;
      interpolation_space=NoTangent(),
      interpolators=NoTangent(),
      dofidx_ranges=NoTangent(),
      paramidx_ranges=NoTangent()
    )
  end
end


# Override some copy functions in Zygote, for performance reasons.
function Base.copy!(ps::Zygote.Params, x::AbstractVector)
  # @assert length(x) == sum(length, ps)
  i = 1
  for p in ps
    copyto!(p, 1, x, i, length(p))
    i += length(p)
  end
  ps
end

function Base.copy!(x::AbstractVector, ps::Zygote.Params)
  # @assert length(x) == sum(length, ps)
  i = 1
  for p in ps
    copyto!(x, i, p, 1, length(p))
    i += length(p)
  end
  x
end

function Base.copy!(gs::Zygote.Grads, x::AbstractVector)
  # @assert length(x) == sum(length, gs.params)
  i = 1
  for p in gs.params
    copyto!(gs[p], 1, x, i, length(p))
    i += length(p)
  end
  gs
end

function Base.copy!(x::AbstractVector, gs::Zygote.Grads)
  # @assert length(x) == sum(length, gs.params)
  i = 1
  for p in gs.params
    copyto!(x, i, gs[p], 1, length(p))
    i += length(p)
  end
  x
end
