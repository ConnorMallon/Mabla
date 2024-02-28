Base.:*(a::VectorValue, b::VectorValue) = Gridap.dot(a, b)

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

function LinearAlgebra.norm1(pv::PVector)
  pvs = map(p -> norm1(p), own_values(pv))
  reduce(+, pvs; init=zero(eltype(pvs)))
end

function ChainRulesCore.rrule(::typeof(LinearAlgebra.norm1), pv::PVector)
  function norm1_pullback(j̄)
    p̄v = map(partition(pv)) do p
      g = Zygote.gradient(norm1, p)[1]
      _mul_vec_by_const!(g, j̄)
    end
    NoTangent(), PVector(p̄v, pv.index_partition, pv.cache)
  end

  norm1(pv), norm1_pullback
end

function LinearAlgebra.norm2(pv::PVector)
  pvs = map(p -> p ⋅ p, own_values(pv))
  sqrt(reduce(+, pvs; init=zero(eltype(pvs))))
end

function ChainRulesCore.rrule(::typeof(LinearAlgebra.norm2), pv::PVector)
  j = norm2(pv)

  function norm2_pullback(j̄)
    c = j̄ / j
    p̄v = map(p -> _mul_vec_by_const!(p, c), partition(pv))
    NoTangent(), PVector(p̄v, pv.index_partition, pv.cache)
  end

  j, norm2_pullback
end

function LinearAlgebra.norm2(v::AbstractVector{<:VectorValue})
  sqrt(v ⋅ v)
end

function ChainRulesCore.rrule(::typeof(LinearAlgebra.norm2), v::AbstractVector{<:VectorValue})
  j = norm2(v)

  function norm2_pullback(j̄)
    c = j̄ / j
    NoTangent(), _mul_vec_by_const!(v, c)
  end

  j, norm2_pullback
end

function LinearAlgebra.norm_sqr(pv::PVector)
  pvs = map(p -> p ⋅ p, own_values(pv))
  reduce(+, pvs; init=zero(eltype(pvs)))
end

function ChainRulesCore.rrule(::typeof(LinearAlgebra.norm_sqr), pv::PVector)
  function norm_sqr_pullback(j̄::T) where {T}
    c = j̄ * (one(T) + one(T))
    p̄v = map(p -> _mul_vec_by_const!(p, c), partition(pv))
    NoTangent(), PVector(p̄v, pv.index_partition, pv.cache)
  end

  norm_sqr(pv), norm_sqr_pullback
end

function LinearAlgebra.norm_sqr(v::AbstractVector{<:VectorValue})
  v ⋅ v
end

function ChainRulesCore.rrule(::typeof(LinearAlgebra.norm_sqr), v::AbstractVector{<:VectorValue})
  function norm_sqr_pullback(j̄::T) where {T}
    c = j̄ * (one(T) + one(T))
    NoTangent(), _mul_vec_by_const!(v, c)
  end

  norm_sqr(v), norm_sqr_pullback
end


@enum ComputeFlag begin
  lossonly = 0
  gradonly = 1
  both = 2
  stop = -1
end

function mpi_optimise!(
  θ0::AbstractVector,
  loss::Function,
  optimiser::Optim.AbstractOptimizer,
  options::Optim.Options; root=0)
  comm, rank = MPI.COMM_WORLD, MPI.Comm_rank(MPI.COMM_WORLD)
  θ1 = Vector{eltype(θ0)}(undef, length(θ0) + 1)
  if rank == root
    function fg!(F, G, θ)
      copyto!(θ1, 1, θ, 1, length(θ))
      θ1[end] = _determine_compute_flag(F, G)
      MPI.Bcast!(θ1, comm; root=root)
      j, g = _compute_loss_or_grad_or_both(θ1[end], loss, θ)
      if G !== nothing
        copy!(G, g)
      end
      if F !== nothing
        return j
      end
    end

    results = Optim.optimize(Optim.only_fg!(fg!), θ0, optimiser, options)
    θ1[end] = Int(stop)
    copyto!(θ1, 1, results.minimizer, 1, length(results.minimizer))
    MPI.Bcast!(θ1, comm; root=root)
  else
    results = nothing
    while true
      MPI.Bcast!(θ1, comm; root=root)
      if θ1[end] == Int(stop)
        break
      end
      _compute_loss_or_grad_or_both(θ1[end], loss, θ1[1:length(θ0)])
    end
  end
  copyto!(θ0, 1, θ1, 1, length(θ0))
  results
end

function _construct_cellfield(u, dΩ::Measure)
  isa(u, CellField) && (return u)
  CellField(u, dΩ.quad.trian)
end

function _construct_cellfield(u, dΩ::DistributedMeasure)
  isa(u, DistributedCellField) && (return u)
  DistributedCellField(map(m -> CellField(u, m.quad.trian), dΩ.measures))
end

function compute_l2_norm(u, dΩ)
  uh = _construct_cellfield(u, dΩ)
  sqrt(∑(∫(uh ⋅ uh)dΩ))
end

function compute_l2_h1_norms(u, dΩ)
  uh = _construct_cellfield(u, dΩ)
  ∇uh = ∇(uh)
  l2normsq, h1seminormsq = ∑(∫(uh ⋅ uh)dΩ), ∑(∫(∇uh ⊙ ∇uh)dΩ)
  sqrt(l2normsq), sqrt(l2normsq + h1seminormsq)
end

function compute_l2_hdiv_norms(u, dΩ)
  uh = _construct_cellfield(u, dΩ)
  ∇uh = ∇ ⋅ uh
  l2normsq, hdivseminormsq = ∑(∫(uh ⋅ uh)dΩ), ∑(∫(∇uh ⊙ ∇uh)dΩ)
  sqrt(l2normsq), sqrt(l2normsq + hdivseminormsq)
end

function compute_l2_hcurl_norms(u, dΩ)
  uh = _construct_cellfield(u, dΩ)
  ∇xuh = ∇ × uh
  l2normsq, hcurlseminormsq = ∑(∫(uh ⋅ uh)dΩ), ∑(∫(∇xuh ⊙ ∇xuh)dΩ)
  sqrt(l2normsq), sqrt(l2normsq + hcurlseminormsq)
end

function compute_relative_l2_error(e, dΩ, ul2norm)
  compute_l2_norm(e, dΩ) / ul2norm
end

function compute_relative_l2_h1_errors(e, dΩ, ul2norm, uh1norm)
  compute_l2_h1_norms(e, dΩ) ./ (ul2norm, uh1norm)
end

function compute_relative_l2_hdiv_errors(e, dΩ, ul2norm, uhdivnorm)
  compute_l2_hdiv_norms(e, dΩ) ./ (ul2norm, uhdivnorm)
end

function compute_relative_l2_hcurl_errors(e, dΩ, ul2norm, uhcurlnorm)
  compute_l2_hcurl_norms(e, dΩ) ./ (ul2norm, uhcurlnorm)
end

function cdf_gradient(f, x, h=1e-4)
  manu_grad = zeros(length(x))
  x⁺, x⁻ = x[:], x[:]
  for i in eachindex(manu_grad)
    x⁺[i] += h
    x⁻[i] -= h

    manu_grad[i] = (f(x⁺) - f(x⁻)) / (2 * h)

    x⁺[i] -= h
    x⁻[i] += h
  end
  manu_grad
end

function _mul_vec_by_const!(v::AbstractVector{T1}, c::T2) where {T1<:Number,T2<:Real}
  if c == zero(T2)
    v .= zero(T1)
    return v
  end
  if c == one(T2)
    return v
  end
  v .*= c
end

function _determine_compute_flag(F, G)
  if G === nothing
    return Int(lossonly)
  end
  if F === nothing
    return Int(gradonly)
  end
  return Int(both)
end

function _compute_loss_or_grad_or_both(flag, loss, θ)
  if flag == Int(lossonly)
    j, g = loss(θ), nothing
  elseif flag == Int(gradonly)
    j, (g,) = nothing, Zygote.gradient(loss, θ)
  else
    j, (g,) = Zygote.withgradient(loss, θ)
  end
  j, g
end
