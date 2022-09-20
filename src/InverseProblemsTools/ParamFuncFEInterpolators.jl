struct ChunkJacobianCache{T}
  σ_ys::Vector{Array{T}}
  ∂σ_ys::Vector{Matrix{T}}
  ∂Ws::Vector{BlockMatrix{T}}
  ∂y_∂θs::Vector{BlockMatrix{T}}
  ∂σs::Vector{Function}
  chunkjac::PseudoBlockMatrix{T}
  chunksize::Signed
  chunkrange::UnitRange{Signed}
  mulcaches::Vector{Vector{T}}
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
- jac_caches: Preallocated cache for computing jacobian.
"""
struct SingleFieldParamFuncFEInterpolator{R<:ReferenceFEName,T<:Real} <: ParamFuncFEInterpolator
  interpolation_space::FESpace
  ref_fe_name::ReferenceFEName
  p_x_to_val::Union{Restructure,Function}
  node_coords::PseudoBlockMatrix{T}
  moments::BlockMatrix{T}
  jac_caches::Vector{ChunkJacobianCache{T}}
end

function SingleFieldParamFuncFEInterpolator(fe_space::FESpace, ref_fe_name::Lagrangian,
  p_x_to_val, p0, chunksize=20)
  R, T = typeof(ref_fe_name), eltype(p0)
  node_coords = _gather_node_coords(fe_space)
  chunksize = size(node_coords, 2) < chunksize ? size(node_coords, 2) : chunksize
  moments = BlockMatrix(spzeros(T, Int32, 0, 0), [0], [0])
  jac_caches, chunks = _init_jac_caches_and_chunks(node_coords, p_x_to_val, p0, chunksize)
  node_coords = PseudoBlockMatrix(node_coords, [size(node_coords, 1)], chunks)
  SingleFieldParamFuncFEInterpolator{R,T}(fe_space, ref_fe_name, p_x_to_val, node_coords, moments, jac_caches)
end

function SingleFieldParamFuncFEInterpolator(fe_space::FESpace, ref_fe_name::Union{RaviartThomas,Nedelec},
  p_x_to_val, p0, chunksize=20)
  R, T = typeof(ref_fe_name), eltype(p0)
  node_coords, moments = _gather_quad_node_coords_and_moments(fe_space)
  chunksize = size(node_coords, 2) < chunksize ? size(node_coords, 2) : chunksize
  jac_caches, chunks = _init_jac_caches_and_chunks(node_coords, p_x_to_val, p0, chunksize)
  nin, nout = size(node_coords, 1), size(jac_caches[1].σ_ys[end], 1)
  node_coords = PseudoBlockMatrix(node_coords, [nin], chunks)
  moments = BlockMatrix(moments, [size(moments, 1)], [nout * ck for ck in chunks])
  SingleFieldParamFuncFEInterpolator{R,T}(fe_space, ref_fe_name, p_x_to_val, node_coords, moments, jac_caches)
end


"""
Interpolate the parametrized function, and return the free DoF values.

# Arguments
- p: A vector of parameters.
"""
function (interpolator::SingleFieldParamFuncFEInterpolator{R,T1})(p::AbstractVector{T2}) where {
  R<:Lagrangian,T1<:Real,T2<:Real}
  _whole_mode_eval(interpolator, p)
end

function (interpolator::SingleFieldParamFuncFEInterpolator{R,T1})(p::AbstractVector{T2}) where {
  R<:Union{RaviartThomas,Nedelec},T1<:Real,T2<:Real}
  y = _whole_mode_eval(interpolator, p)
  _chunk_mode_mul_moments(interpolator.moments, y)
end

function ChainRulesCore.rrule(interpolator::SingleFieldParamFuncFEInterpolator{R,T1},
  p::AbstractVector{T2}) where {R<:Lagrangian,T1<:Real,T2<:Real}

  function compute_adjoint(icache, J, M, midx, v̄, vrange)
    vv = interpolator.jac_caches[icache].mulcaches[1]
    pv = interpolator.jac_caches[icache].mulcaches[2]
    vv .= view(v̄, vrange)
    mul!(pv, J', vv)
  end

  p_to_v_pullback(v̄) = _compute_pullback(interpolator, p, v̄, compute_adjoint)

  interpolator(p), p_to_v_pullback
end

function ChainRulesCore.rrule(interpolator::SingleFieldParamFuncFEInterpolator{R,T1},
  p::AbstractVector{T2}) where {R<:Union{RaviartThomas,Nedelec},T1<:Real,T2<:Real}

  function compute_adjoint(icache, J, M, midx, v̄, vrange)
    vv = interpolator.jac_caches[icache].mulcaches[1]
    pv = interpolator.jac_caches[icache].mulcaches[2]
    mul!(vv, view(M, Block(midx))', v̄)
    mul!(pv, J', vv)
  end

  p_to_v_pullback(v̄) = _compute_pullback(interpolator, p, v̄, compute_adjoint)

  interpolator(p), p_to_v_pullback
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

    nparam = size(first(interpolators[i].jac_caches).chunkjac, 2)
    paramidx_ranges[i] = Int32(paramidx):Int32(paramidx + nparam - 1)
    paramidx += nparam
    params_cache[i] = Vector{PT}(undef, nparam)
  end
  MT = typeof(fe_space.multi_field_style)
  MultiFieldParamFuncFEInterpolator{MT,PT}(fe_space, interpolators,
    dofidx_ranges, dofs_cache, paramidx_ranges, params_cache)
end

function (interpolator::MultiFieldParamFuncFEInterpolator{ConsecutiveMultiFieldStyle,PT})(p::AbstractVector{T}) where {PT<:Real,T<:Real}
  dofidx_ranges, paramidx_ranges = interpolator.dofidx_ranges, interpolator.paramidx_ranges
  interpolators, params_cache = interpolator.interpolators, interpolator.params_cache
  v = Vector{T}(undef, num_free_dofs(interpolator.interpolation_space))
  for i in eachindex(interpolators)
    params_cache[i] .= p[paramidx_ranges[i]]
    v[dofidx_ranges[i]] .= interpolators[i](params_cache[i])
  end
  v
end

function (interpolator::MultiFieldParamFuncFEInterpolator{StridedMultiFieldStyle,PT})(p::AbstractVector{T}) where {PT<:Real,T<:Real}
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
      _, pullback = ChainRulesCore.rrule(interpolators[i], params_cache[i])
      p̄[paramidx_ranges[i]] .= pullback(dofs_cache[i])[2]
    end
    _interpolator_tangent(false), p̄
  end

  free_values, p_to_free_values_pullback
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
  X = interpolator.node_coords.blocks
  if isa(p_x_to_val, Restructure)
    y = p_x_to_val(p)(X)
  else
    change = first(interpolator.jac_caches).∂σs[1]
    x_to_val(x) = interpolator.p_x_to_val(p, x)
    y = change(map(x_to_val, eachslice(interpolator.node_coords.blocks, dims=2)))
  end
  vec(y)
end

function _chunk_mode_mul_moments(moments, y)
  z = zeros(eltype(moments), size(moments, 1))
  ztmp = similar(z)
  idx = 1
  for BM in eachblock(moments)
    sz = size(BM, 2)
    mul!(ztmp, BM, view(y, idx:idx+sz-1))
    z .+= ztmp
    idx += sz
  end
  z
end

function _init_network_chunk_jacobian(∂σ_y, W, b)
  bn = isa(b, AbstractArray) ? length(b) : 0
  wm, wn = size(W)
  sm, sn = length(∂σ_y), wm * wn + bn
  nel_per_row = wn + bn ÷ wm
  row_idx, col_idx = Int32[], Int32[]
  for i in 1:sm
    push!(row_idx, Int32.([i for _ in 1:nel_per_row])...)
    ic_start = (i - 1) % wm + 1
    push!(col_idx, Int32.([ic_start + (j - 1) * wm for j in 1:nel_per_row])...)
  end
  values = ones(eltype(W), sm * nel_per_row)
  pars = [size(W, 1) for _ in 1:size(∂σ_y, 2)]
  BlockArray(sparse(row_idx, col_idx, values, sm, sn), pars, [sn])
end

function _init_jac_caches_and_chunks(X, p_x_to_val, p0, chunksize)
  nin, npoints = size(X)
  nchunk, remain = divrem(npoints, chunksize)
  caches = Vector{ChunkJacobianCache}(undef, 2)
  chunks = fill(chunksize, nchunk)

  function init_func(p_x_to_val, p0, nin, chunksize, chunkrange)
    if isa(p_x_to_val, Restructure)
      return _init_network_jac_cache(p_x_to_val, p0, nin, chunksize, chunkrange)
    end
    _init_func_jac_cache(p_x_to_val, p0, nin, chunksize, chunkrange)
  end
  if nchunk != 0
    caches[1] = init_func(p_x_to_val, p0, nin, chunksize, 1:nchunk)
  end
  if remain != 0
    caches[2] = init_func(p_x_to_val, p0, nin, remain, nchunk+1:nchunk+1)
    push!(chunks, remain)
  end
  caches = [caches[i] for i in eachindex(caches) if isassigned(caches, i)]
  caches, chunks
end

function _init_network_jac_cache(p_x_to_val, p, nin, chunksize, chunkrange)
  network = p_x_to_val(p)
  T, nlayer = eltype(first(network.layers).weight), length(network.layers)
  nout = size(last(network.layers).weight, 1)
  σ_ys = Vector{Matrix{T}}(undef, nlayer + 1)
  σ_ys[1] = Matrix{T}(undef, (nin, chunksize))  # first entry is X
  ∂σ_ys = Vector{Matrix{T}}(undef, nlayer)
  ∂Ws = Vector{BlockMatrix{T}}(undef, nlayer)
  ∂y_∂θs = Vector{BlockMatrix{T}}(undef, nlayer)
  ∂σs = Vector{Function}(undef, nlayer)

  nparams = Vector{Int64}(undef, nlayer)
  for i in 1:nlayer
    W, b, act = network.layers[i].weight, network.layers[i].bias, network.layers[i].σ
    wm, wn = size(W)
    σ_ys[i+1] = Matrix{T}(undef, (wm, chunksize))
    ∂σ_ys[i] = Matrix{T}(undef, (wm, chunksize))
    if i > 1
      ∂Ws[i] = BlockArray(Matrix{T}(undef, (nout * chunksize, wn)), fill(nout, chunksize), [wn])
    end
    ∂y_∂θs[i] = _init_network_chunk_jacobian(∂σ_ys[i], W, b)
    ∂σs[i] = x -> ForwardDiff.derivative(act, x)
    nparams[i] = size(∂y_∂θs[i], 2)
  end
  jac = Matrix{T}(undef, nout * chunksize, sum(nparams))
  chunkjac = PseudoBlockMatrix(jac, [nout for _ in 1:chunksize], nparams)
  mulcaches = [Vector{T}(undef, nout * chunksize), Vector{T}(undef, sum(nparams))]
  ChunkJacobianCache{T}(σ_ys, ∂σ_ys, ∂Ws, ∂y_∂θs, ∂σs, chunkjac, chunksize, chunkrange, mulcaches)
end

function _init_func_jac_cache(p_x_to_val, p, nin, chunksize, chunkrange)
  T = eltype(p)
  σ_ys = Vector{Matrix{T}}(undef, 2)
  σ_ys[1] = rand(T, (nin, chunksize))
  y = p_x_to_val(p, view(σ_ys[1], :, 1))
  nout = isa(y, Vector) ? length(y) : 1
  σ_ys[2] = rand(T, (nout, chunksize))
  ∂σ_ys = Vector{Matrix{T}}(undef, 0)
  ∂Ws = Vector{BlockMatrix{T}}(undef, 0)
  ∂y_∂θs = Vector{BlockMatrix{T}}(undef, 0)
  ∂σs = Vector{Function}(undef, 1)
  ∂σs[1] = nout == 1 ? adjoint : v -> reduce(hcat, v)
  jac = Matrix{T}(undef, nout * chunksize, length(p))
  chunkjac = PseudoBlockMatrix(jac, [nout * chunksize], [length(p)])
  mulcaches = [Vector{T}(undef, nout * chunksize), Vector{T}(undef, length(p))]
  ChunkJacobianCache{T}(σ_ys, ∂σ_ys, ∂Ws, ∂y_∂θs, ∂σs, chunkjac, chunksize, chunkrange, mulcaches)
end

function _compute_pullback(interpolator, p, v̄, compute_adjoint)
  if isa(interpolator.p_x_to_val, Restructure)
    p̄ = _chunk_mode_compute_network_pullback(interpolator, p, v̄, compute_adjoint)
  else
    p̄ = _chunk_mode_compute_func_pullback(interpolator, p, v̄, compute_adjoint)
  end
  _interpolator_tangent(), p̄
end

function _chunk_mode_compute_network_pullback(interpolator, p, v̄, compute_adjoint)
  p̄ = zeros(eltype(p), length(p))
  network = interpolator.p_x_to_val(p)
  X = interpolator.node_coords
  vidx = 1
  for (icache, cache) in enumerate(interpolator.jac_caches)
    vsize = size(cache.chunkjac, 1)
    for chunkidx in cache.chunkrange
      vrange = vidx:vidx-1+vsize
      J = _compute_network_chunk_jacobian!(cache, view(X, Block(chunkidx)), network)
      p̄ .+= compute_adjoint(icache, J, interpolator.moments, chunkidx, v̄, vrange)
      vidx += vsize
    end
  end
  p̄
end

function _chunk_mode_compute_func_pullback(interpolator, p, v̄, compute_adjoint)
  p̄ = zeros(eltype(p), length(p))
  change = first(interpolator.jac_caches).∂σs[1]
  vidx = 1
  for (icache, cache) in enumerate(interpolator.jac_caches)
    X = cache.σ_ys[1]
    function p_to_val(p)
      x_to_val(x) = interpolator.p_x_to_val(p, x)
      change(map(x_to_val, eachslice(X, dims=2)))
    end
    vsize = size(cache.chunkjac, 1)
    for chunkidx in cache.chunkrange
      vrange = vidx:vidx-1+vsize
      X .= view(interpolator.node_coords, Block(chunkidx))
      J = ForwardDiff.jacobian!(cache.chunkjac.blocks, p_to_val, p)
      p̄ .+= compute_adjoint(icache, J, interpolator.moments, chunkidx, v̄, vrange)
      vidx += vsize
    end
  end
  p̄
end

function _fill_network_chunk_jacobian!(∂y_∂θ, W, σ_x)
  wm, wn = size(W)
  pn = size(σ_x, 2)
  for i in 1:pn
    idx = 1
    for j in 1:wn
      ∂y_∂θ.blocks[i].nzval[idx:idx+wm-1] .= σ_x[j, i]
      idx += wm
    end
  end
end

function _compute_network_chunk_jacobian!(cache, Xchunk, network)
  σ_ys, ∂σ_ys, ∂Ws, ∂y_∂θs = cache.σ_ys, cache.∂σ_ys, cache.∂Ws, cache.∂y_∂θs
  jac, ∂σs = cache.chunkjac, cache.∂σs
  σ_ys[1] .= Xchunk
  nlayers, npoints = length(network.layers), cache.chunksize
  for i in 1:nlayers
    mul!(σ_ys[i+1], network.layers[i].weight, σ_ys[i])
    σ_ys[i+1] .+= network.layers[i].bias
    ∂σ_ys[i] .= ∂σs[i].(σ_ys[i+1])
    σ_ys[i+1] .= network.layers[i].σ.(σ_ys[i+1])
  end
  for ip in 1:npoints
    view(∂Ws[nlayers], Block(ip)) .= view(∂σ_ys[nlayers], :, ip) .* network.layers[nlayers].weight
  end
  _fill_network_chunk_jacobian!(∂y_∂θs[nlayers], network.layers[nlayers].weight, σ_ys[nlayers])
  mul!(view(jac, :, Block(nlayers)), Diagonal(vec(∂σ_ys[end])), ∂y_∂θs[end])

  for il in nlayers-1:-1:1
    W = network.layers[il].weight
    _fill_network_chunk_jacobian!(∂y_∂θs[il], W, σ_ys[il])
    for ip in 1:npoints
      tmp = ((view(∂σ_ys[il], :, ip) .* view(∂y_∂θs[il], Block(ip))))
      mul!(view(jac, Block(ip), Block(il)), view(∂Ws[il+1], Block(ip)), tmp)
      if il > 1
        view(∂Ws[il], Block(ip)) .= view(∂Ws[il+1], Block(ip)) * (view(∂σ_ys[il], :, ip) .* W)
      end
    end
  end
  jac.blocks
end

function _interpolator_tangent(single=true)
  if single
    Tangent{SingleFieldParamFuncFEInterpolator}(;
      interpolation_space=NoTangent(),
      ref_fe_name=NoTangent(),
      p_x_to_val=NoTangent(),
      node_coords=NoTangent(),
      moments=NoTangent(),
      jac_caches=NoTangent())
  else
    Tangent{MultiFieldParamFuncFEInterpolator}(;
      interpolation_space=NoTangent(),
      interpolators=NoTangent(),
      dofidx_ranges=NoTangent(),
      paramidx_ranges=NoTangent()
    )
  end
end

## ========================================================================== ##
## Lazy version ParamFuncFEInterpolator for Raviart-Thomas FE spaces
struct ParamFuncFEInterpolatorLazy
  p_x_to_val
  interpolation_space
  node_coords
  moment_indices
end

function ParamFuncFEInterpolatorLazy(neural_network::Restructure, interpolation_space::FESpace)
  trian = get_triangulation(interpolation_space)
  cell_dofs = get_fe_dof_basis(interpolation_space).cell_dof
  cell_dof1 = first(cell_dofs)
  cell_nodes = Fill(cell_dof1.nodes, num_cells(trian))
  cell_coords = lazy_map(evaluate, get_cell_map(trian), cell_nodes)
  cell_dof_ids = get_cell_dof_ids(interpolation_space)

  tQ = eltype(eltype(cell_dof1.nodes))
  node_coords = Vector{Matrix{tQ}}(undef, num_cells(trian))
  moment_indices = Vector{Vector{Tuple{Int64,Int64,Int64,UnitRange{Int64}}}}(undef, num_cells(trian))
  dof_id_seen = Set{Int64}()
  dof_id_cache = Gridap.Arrays.array_cache(cell_dof_ids)
  coord_cache = Gridap.Arrays.array_cache(cell_coords)
  basis_cache = Gridap.Arrays.array_cache(cell_dofs)
  cell_dof_id_visiting = Vector{Bool}(undef, length(dof_id_cache))
  for icell in eachindex(cell_dof_ids)
    dof_ids = Gridap.Arrays.getindex!(dof_id_cache, cell_dof_ids, icell)
    node_coords = Gridap.Arrays.getindex!(coord_cache, cell_coords, icell)
    dof_basis = Gridap.Arrays.getindex!(basis_cache, cell_dofs, icell)

    num_moments = 0
    for idof in eachindex(dof_ids)
      if dof_ids[idof] <= 0 || dof_ids[idof] in dof_id_seen
        cell_dof_id_visiting[idof] = false
      else
        cell_dof_id_visiting[idof] = true
        push!(dof_id_seen, dof_ids[idof])
        num_moments += 1
      end
    end
    cell_moment_idx = Vector{Tuple{Int64,Int64,Int64,UnitRange{Int64}}}(undef, num_moments)
    cell_face_nodes = Matrix{tQ}(undef, (length(eltype(node_coords)), dof_basis.face_nodes[end].stop))
    num_nodes, ivisit, mome_idx = 0, 0, 1
    for ifm in eachindex(dof_basis.face_moments)
      face_moment = dof_basis.face_moments[ifm]
      if length(face_moment) == 0
        continue
      end
      ni, nj = size(face_moment)
      is_new = false
      for id in 1:nj
        ivisit += 1
        if !cell_dof_id_visiting[ivisit]
          continue
        end
        nnode = dof_basis.face_nodes[ifm].stop + 1 - dof_basis.face_nodes[ifm].start
        nidx_range = num_nodes+1:num_nodes+nnode
        cell_moment_idx[mome_idx] = (dof_ids[ivisit], ifm, id, nidx_range)
        is_new = true
        mome_idx += 1
      end
      if is_new
        start = dof_basis.face_nodes[ifm].start
        nnode = dof_basis.face_nodes[ifm].stop + 1 - start
        for i in 1:nnode
          cell_face_nodes[:, num_nodes+i] .= node_coords[start-1+i].data
        end
        num_nodes += nnode
      end
    end
    node_coords[icell] = cell_face_nodes[:, 1:num_nodes]
    moment_indices[icell] = cell_moment_idx
  end

  ParamFuncFEInterpolatorLazy(neural_network, interpolation_space, node_coords, moment_indices)
end

function (interpolator::ParamFuncFEInterpolatorLazy)(p)
  free_dof_vals = Vector{eltype(p)}(undef, num_free_dofs(interpolator.interpolation_space))
  cell_dofs = get_fe_dof_basis(interpolator.interpolation_space).cell_dof
  basis_cache = Gridap.Arrays.array_cache(cell_dofs)
  for icell in eachindex(interpolator.moment_indices)
    node_vals = interpolator.p_x_to_val(p)(interpolator.node_coords[icell])
    dof_basis = Gridap.Arrays.getindex!(basis_cache, cell_dofs, icell)
    for indices in interpolator.moment_indices[icell]
      dof, ifm, idof, xrange = indices
      free_dof_vals[dof] = range_dot(dof_basis.face_moments[ifm][:, idof], view(node_vals, :, xrange))
    end
  end
  free_dof_vals
end

function range_dot(xs::AbstractVector{VectorValue{N,T1}}, ys::AbstractArray{T2}) where {N,T1,T2}
  s = zero(T1)
  for ix in eachindex(xs)
    for id in 1:N
      s += xs[ix][id] * ys[id, ix]
    end
  end
  s
end
